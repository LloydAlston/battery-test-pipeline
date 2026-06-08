"""
analysis.py
-----------
Battery characterisation and aging analysis engine.

Rationale:
Metric calculation in battery engineering is sensitive to sensor noise and 
data frequency. This module implements robust integration and pulse-detection 
logic that accounts for real-world hardware artifacts.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.exceptions import AnalysisError

logger = logging.getLogger(__name__)


@dataclass
class BatteryMetrics:
    cycle_summary: pd.DataFrame          = field(default_factory=pd.DataFrame)
    dcir_mohm: pd.DataFrame              = field(default_factory=pd.DataFrame)
    dqdv: pd.DataFrame                   = field(default_factory=pd.DataFrame)
    anomalies: list[dict]                = field(default_factory=list)
    summary_stats: dict                  = field(default_factory=dict)


# ── Internal Calculus ─────────────────────────────────────────────────────────

def _integrate_trapeze(time_s: pd.Series, values: pd.Series, divisor: float = 3600.0) -> float:
    """Rationale: Trapezoidal integration is standard for capacity (Ah) and 
    energy (Wh) as it handles non-uniform sampling frequencies better than 
    simple rectangular summation."""
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(_trapz(np.abs(values), time_s) / divisor)


# ── Cycle Summary ─────────────────────────────────────────────────────────────

def compute_cycle_summary(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Extract per-cycle statistics. Handles edge cases like incomplete 
    cycles and spurious step transitions."""
    records = []
    
    # We group by cycle_index and explicitly filter out non-positive indices 
    # which often contain setup/garbage data in some cycler exports.
    for cycle, grp in df.groupby("cycle_index", sort=True):
        if cycle <= 0: continue

        dch = grp[grp["step_type"] == "discharge"]
        chg = grp[grp["step_type"] == "charge"]

        def _get_cap(sub):
            return _integrate_trapeze(sub["time_s"], sub["current_a"]) if len(sub) > 2 else 0.0

        dch_cap = _get_cap(dch)
        chg_cap = _get_cap(chg)
        
        # Coulombic Efficiency (%) - Rationale: Low CE is a primary indicator 
        # of side reactions or lithium plating.
        ce = (dch_cap / chg_cap * 100) if chg_cap > 1e-5 else np.nan

        records.append({
            "cycle_index": int(cycle),
            "discharge_capacity_ah": round(dch_cap, 4),
            "charge_capacity_ah": round(chg_cap, 4),
            "coulombic_efficiency_pct": round(ce, 2) if not np.isnan(ce) else np.nan,
            "discharge_energy_wh": round(_integrate_trapeze(dch["time_s"], dch["current_a"] * dch["voltage_v"]), 4),
            "avg_discharge_voltage_v": round(dch["voltage_v"].mean(), 4) if not dch.empty else np.nan,
            "max_temperature_c": round(grp["temperature_c"].max(), 2) if not grp["temperature_c"].isna().all() else np.nan,
        })

    if not records:
        logger.warning("No valid cycles found during summary computation.")
        return pd.DataFrame()

    summary = pd.DataFrame(records).set_index("cycle_index")

    # Retention Logic: We normalize against the first cycle that has non-trivial capacity.
    valid_starts = summary["discharge_capacity_ah"][summary["discharge_capacity_ah"] > 0.01]
    if not valid_starts.empty:
        ref = valid_starts.iloc[0]
        summary["capacity_retention_pct"] = (summary["discharge_capacity_ah"] / ref * 100).round(2)
    
    return summary


# ── DCIR Analysis ─────────────────────────────────────────────────────────────

def compute_dcir(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Rationale: DC Internal Resistance (DCIR) calculation is highly sensitive 
    to voltage relaxation and sensor noise. 
    
    This implementation uses a Window-Averaged approach:
    1. Detect significant current pulses (|di/dt| > 0.5A).
    2. Sample V_initial just before the pulse.
    3. Sample V_final by averaging over a 10s window (defined in config) 
       after the pulse to ensure the IR-drop is fully captured.
    """
    pulse_dur = cfg.get("analysis", {}).get("dcir_pulse_duration_s", 10)
    
    # We use numpy arrays for performance as raw test files can exceed 1M rows
    curr = df["current_a"].values
    volt = df["voltage_v"].values
    time = df["time_s"].values
    cycs = df["cycle_index"].values

    records = []
    delta_i = np.diff(curr)
    
    # Identify pulse indices
    pulses = np.where(np.abs(delta_i) > 0.5)[0]

    for idx in pulses:
        # Initial state (pre-pulse)
        i_0, v_0 = curr[idx], volt[idx]
        t_pulse = time[idx]

        # Final state (post-pulse window)
        # Rationale: Averaging minimizes the impact of 'ringing' or ADC noise
        mask = (time >= t_pulse + 1) & (time <= t_pulse + pulse_dur)
        if mask.sum() < 2: continue
        
        v_f = volt[mask].mean()
        i_f = curr[idx + 1] # Target pulse current

        di, dv = (i_f - i_0), (v_f - v_0)
        
        if abs(di) < 1e-4: continue # Divide by zero guard

        r_mohm = abs(dv / di) * 1000.0
        
        # Sanity Filter: DCIR > 5 Ohms in Li-ion usually indicates lead disconnect or hardware error
        if 0.1 < r_mohm < 5000:
            records.append({
                "time_s": t_pulse,
                "dcir_mohm": round(r_mohm, 2),
                "cycle_index": int(cycs[idx])
            })

    return pd.DataFrame(records)


# ── dQ/dV (Differential Capacity) ─────────────────────────────────────────────

def compute_dqdv(df: pd.DataFrame, cfg: dict, cycle: int, step: str = "discharge") -> pd.DataFrame:
    """
    Rationale: dQ/dV transforms Voltage-Capacity plateaus into peaks 
    representing phase transitions. It is EXTREMELY sensitive to noise.
    
    We apply a Savitzky-Golay filter which preserves peak height better 
    than simple moving averages.
    """
    window = cfg.get("analysis", {}).get("dqdv_smoothing_window", 51)
    grp = df[(df["cycle_index"] == cycle) & (df["step_type"] == step)].copy()

    if len(grp) < window:
        return pd.DataFrame()

    grp = grp.sort_values("time_s")
    v = grp["voltage_v"].values
    i = np.abs(grp["current_a"].values)
    t = grp["time_s"].values

    # Incremental capacity dq = I * dt
    dq = i[:-1] * np.diff(t) / 3600.0
    dv = np.diff(v)

    # Filter out zero-dv points to avoid infinity
    valid = np.abs(dv) > 1e-5
    dqdv_raw = np.full_like(dq, np.nan)
    dqdv_raw[valid] = dq[valid] / dv[valid]

    # Clean and Smooth
    s = pd.Series(dqdv_raw).interpolate(limit_direction='both').values
    # Ensure window is odd
    w = window if window % 2 != 0 else window + 1
    if len(s) <= w: return pd.DataFrame()
    
    dqdv_smooth = savgol_filter(s, window_length=w, polyorder=3)

    return pd.DataFrame({"voltage_v": v[:-1], "dqdv": dqdv_smooth})


# ── Anomaly Engine ────────────────────────────────────────────────────────────

def detect_anomalies(df: pd.DataFrame, summary: pd.DataFrame, cfg: dict) -> list[dict]:
    """Rationale: Safety monitoring should be tiered. Critical events 
    (Thermal runaway risk) trigger different severities than performance 
    degradation (Capacity fade)."""
    anomalies = []
    bat = cfg.get("battery", {})
    
    # 1. Thermal Safety
    if "temperature_c" in df.columns:
        mx_t = df["temperature_c"].max()
        if mx_t > bat.get("critical_temperature_c", 80):
            anomalies.append({
                "type": "CRITICAL_THERMAL",
                "severity": "critical",
                "message": f"Extreme temperature detected: {mx_t}°C. Physical inspection required.",
                "cycle": int(df.loc[df["temperature_c"].idxmax(), "cycle_index"])
            })
        elif mx_t > bat.get("max_temperature_c", 60):
            anomalies.append({
                "type": "THERMAL_WARN",
                "severity": "warning",
                "message": f"Temperature exceeded safety limit ({mx_t}°C).",
                "cycle": int(df.loc[df["temperature_c"].idxmax(), "cycle_index"])
            })

    # 2. Voltage Safety (Rational: Cells operated outside voltage windows 
    # suffer from irreversible electrolyte decomposition.)
    over_v = df[df["voltage_v"] > bat.get("max_voltage_v", 4.2) + 0.05]
    if not over_v.empty:
        anomalies.append({
            "type": "OVERVOLTAGE",
            "severity": "critical",
            "message": f"Voltage spike detected: {over_v['voltage_v'].max():.2f}V.",
            "cycle": int(over_v["cycle_index"].iloc[0])
        })

    # 3. Performance Degradation (EOS - End of Life check)
    if not summary.empty and "capacity_retention_pct" in summary.columns:
        final_ret = summary["capacity_retention_pct"].iloc[-1]
        threshold = cfg.get("analysis", {}).get("capacity_fade_threshold", 0.8) * 100
        if final_ret < threshold:
            anomalies.append({
                "type": "CAPACITY_FADE",
                "severity": "warning",
                "message": f"End-of-life reached: Retention at {final_ret}% (below {threshold}%).",
                "cycle": int(summary.index[-1])
            })

    return anomalies


def compute_summary_stats(df: pd.DataFrame, summary: pd.DataFrame, cfg: dict) -> dict:
    """Rationale: Providing high-level summary metrics is essential for quick 
    triage of large batches of test metadata."""
    if summary.empty: return {}
    return {
        "total_cycles": int(df["cycle_index"].max()),
        "max_temp": df["temperature_c"].max() if "temperature_c" in df.columns else None,
        "first_cycle_capacity_ah": round(float(summary["discharge_capacity_ah"].iloc[0]), 4) if not summary.empty else None,
        "final_retention": summary["capacity_retention_pct"].iloc[-1] if "capacity_retention_pct" in summary.columns else None
    }


# ── Execution ─────────────────────────────────────────────────────────────────

def run(df: pd.DataFrame, cfg: dict) -> BatteryMetrics:
    if df.empty:
        raise AnalysisError("Cannot run analysis on an empty DataFrame.")
        
    logger.info("Executing battery characterisation pipeline...")
    
    summary = compute_cycle_summary(df, cfg)
    dcir    = compute_dcir(df, cfg)
    
    # dQ/dV Comparison (BOL vs EOL)
    bol_cyc = summary.index[0] if not summary.empty else 1
    eol_cyc = summary.index[-1] if not summary.empty else 1
    
    dq_bol = compute_dqdv(df, cfg, bol_cyc)
    dq_eol = compute_dqdv(df, cfg, eol_cyc)
    
    if not dq_bol.empty: dq_bol["label"] = f"Cycle {bol_cyc} (BOL)"
    if not dq_eol.empty: dq_eol["label"] = f"Cycle {eol_cyc} (EOL)"
    
    dq_concat = []
    if not dq_bol.empty: dq_concat.append(dq_bol)
    if not dq_eol.empty: dq_concat.append(dq_eol)
    
    dqdv = pd.concat(dq_concat) if dq_concat else pd.DataFrame()
    
    metrics = BatteryMetrics(
        cycle_summary=summary,
        dcir_mohm=dcir,
        dqdv=dqdv,
        anomalies=detect_anomalies(df, summary, cfg),
        summary_stats=compute_summary_stats(df, summary, cfg)
    )
    
    logger.info("Analysis complete. Found %d anomalies.", len(metrics.anomalies))
    return metrics
