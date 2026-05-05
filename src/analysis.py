"""
analysis.py
-----------
Compute standard battery characterisation metrics from normalised test data.

Metrics
-------
- Discharge / Charge capacity per cycle (Ah)
- Capacity retention (% of cycle 1)
- Coulombic efficiency per cycle (%)
- DC Internal Resistance – DCIR (mΩ) from current-pulse steps
- Energy throughput (Wh)
- dQ/dV  differential capacity analysis
- Anomaly flags  (thermal, capacity fade, CE drop, voltage limits)

All public functions accept a normalised DataFrame (output of parser.load)
and a config dict (loaded from config.yaml).
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)


# ── Data class for results ─────────────────────────────────────────────────

@dataclass
class BatteryMetrics:
    cycle_summary: pd.DataFrame          = field(default_factory=pd.DataFrame)
    dcir_mohm: pd.DataFrame              = field(default_factory=pd.DataFrame)
    dqdv: pd.DataFrame                   = field(default_factory=pd.DataFrame)
    anomalies: list[dict]                = field(default_factory=list)
    summary_stats: dict                  = field(default_factory=dict)


# ── Helpers ────────────────────────────────────────────────────────────────

def _trapz_capacity(time_s: pd.Series, current_a: pd.Series) -> float:
    """Coulomb-count capacity via trapezoidal integration (Ah)."""
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(_trapz(np.abs(current_a), time_s) / 3600.0)


def _trapz_energy(time_s: pd.Series, current_a: pd.Series,
                  voltage_v: pd.Series) -> float:
    """Energy via trapezoidal integration (Wh)."""
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    power_w = np.abs(current_a) * voltage_v
    return float(_trapz(power_w, time_s) / 3600.0)


# ── Cycle summary ──────────────────────────────────────────────────────────

def compute_cycle_summary(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Return a DataFrame indexed by cycle_index with per-cycle statistics.

    Columns
    -------
    discharge_capacity_ah, charge_capacity_ah,
    coulombic_efficiency_pct,
    discharge_energy_wh, charge_energy_wh,
    avg_discharge_voltage_v, avg_charge_voltage_v,
    capacity_retention_pct, max_temperature_c
    """
    records = []
    nom_cap = cfg.get("battery", {}).get("nominal_capacity_ah", None)

    for cycle, grp in df.groupby("cycle_index", sort=True):
        if cycle < 0:
            continue

        dch = grp[grp["step_type"] == "discharge"]
        chg = grp[grp["step_type"] == "charge"]

        def _cap(sub):
            if len(sub) < 2:
                return 0.0
            return _trapz_capacity(sub["time_s"], sub["current_a"])

        def _eng(sub):
            if len(sub) < 2:
                return 0.0
            return _trapz_energy(sub["time_s"], sub["current_a"], sub["voltage_v"])

        dch_cap = _cap(dch)
        chg_cap = _cap(chg)
        ce = (dch_cap / chg_cap * 100) if chg_cap > 1e-6 else np.nan

        records.append({
            "cycle_index": int(cycle),
            "discharge_capacity_ah": round(dch_cap, 4),
            "charge_capacity_ah": round(chg_cap, 4),
            "coulombic_efficiency_pct": round(ce, 2) if not np.isnan(ce) else np.nan,
            "discharge_energy_wh": round(_eng(dch), 4),
            "charge_energy_wh": round(_eng(chg), 4),
            "avg_discharge_voltage_v": round(dch["voltage_v"].mean(), 4) if len(dch) else np.nan,
            "avg_charge_voltage_v": round(chg["voltage_v"].mean(), 4) if len(chg) else np.nan,
            "max_temperature_c": round(grp["temperature_c"].max(), 2) if not grp["temperature_c"].isna().all() else np.nan,
        })

    if not records:
        return pd.DataFrame()

    summary = pd.DataFrame(records).set_index("cycle_index")

    # Capacity retention relative to first valid cycle
    first_cap = summary["discharge_capacity_ah"].dropna()
    if len(first_cap):
        ref = first_cap.iloc[0] if first_cap.iloc[0] > 1e-6 else None
        if ref:
            summary["capacity_retention_pct"] = (
                summary["discharge_capacity_ah"] / ref * 100
            ).round(2)
        else:
            summary["capacity_retention_pct"] = np.nan
    else:
        summary["capacity_retention_pct"] = np.nan

    logger.info("Cycle summary: %d cycles computed", len(summary))
    return summary


# ── DCIR ───────────────────────────────────────────────────────────────────

def compute_dcir(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Estimate DC Internal Resistance from current-pulse steps.

    Looks for transitions where |ΔI| > 0.5 A within a short window
    and computes R = ΔV / ΔI (converted to mΩ).

    Returns a DataFrame with columns: time_s, dcir_mohm, cycle_index
    """
    pulse_dur = cfg.get("analysis", {}).get("dcir_pulse_duration_s", 10)

    current = df["current_a"].values
    voltage = df["voltage_v"].values
    time    = df["time_s"].values
    cycles  = df["cycle_index"].values

    records = []
    delta_i = np.diff(current)
    pulse_mask = np.abs(delta_i) > 0.5  # significant current step

    for idx in np.where(pulse_mask)[0]:
        i_before = current[idx]
        i_after  = current[idx + 1]
        v_before = voltage[idx]
        # Average voltage over the next `pulse_dur` seconds
        window = (time >= time[idx + 1]) & (time <= time[idx + 1] + pulse_dur)
        if window.sum() < 2:
            continue
        v_after = voltage[window].mean()

        delta_v = v_after - v_before
        delta_i_val = i_after - i_before

        if abs(delta_i_val) < 1e-6:
            continue

        dcir_ohm = abs(delta_v / delta_i_val)
        dcir_mohm = dcir_ohm * 1000

        if dcir_mohm > 5000:  # sanity filter (> 5 Ω → spurious)
            continue

        records.append({
            "time_s": time[idx],
            "dcir_mohm": round(dcir_mohm, 2),
            "cycle_index": int(cycles[idx]),
        })

    result = pd.DataFrame(records)
    logger.info("DCIR: %d pulse events detected", len(result))
    return result


# ── dQ/dV ──────────────────────────────────────────────────────────────────

def compute_dqdv(df: pd.DataFrame, cfg: dict,
                 cycle: int = 1,
                 step: str = "discharge") -> pd.DataFrame:
    """
    Differential capacity analysis (dQ/dV) for a specific cycle and step.

    Returns DataFrame with columns: voltage_v, dqdv  (Ah/V)
    """
    window = cfg.get("analysis", {}).get("dqdv_smoothing_window", 21)
    grp = df[(df["cycle_index"] == cycle) & (df["step_type"] == step)].copy()

    if len(grp) < window + 2:
        logger.warning("Not enough data for dQ/dV (cycle=%d, step=%s)", cycle, step)
        return pd.DataFrame(columns=["voltage_v", "dqdv"])

    grp = grp.sort_values("time_s")
    time_s = grp["time_s"].values
    voltage = grp["voltage_v"].values
    current = np.abs(grp["current_a"].values)

    dt = np.diff(time_s)
    dq = current[:-1] * dt / 3600.0     # incremental capacity Ah
    dv = np.diff(voltage)

    mask = np.abs(dv) > 1e-5
    dqdv_raw = np.full_like(dq, np.nan)
    dqdv_raw[mask] = dq[mask] / dv[mask]

    # Fill NaN with linear interpolation before smoothing
    finite = np.isfinite(dqdv_raw)
    if finite.sum() < window:
        return pd.DataFrame(columns=["voltage_v", "dqdv"])

    dqdv_interp = pd.Series(dqdv_raw).interpolate().values

    # Ensure window ≤ length and is odd
    win = min(window, len(dqdv_interp) - 1)
    if win % 2 == 0:
        win -= 1
    if win < 5:
        return pd.DataFrame(columns=["voltage_v", "dqdv"])

    dqdv_smooth = savgol_filter(dqdv_interp, window_length=win, polyorder=3)

    return pd.DataFrame({
        "voltage_v": voltage[:-1],
        "dqdv": dqdv_smooth,
    })


# ── Anomaly detection ──────────────────────────────────────────────────────

def detect_anomalies(df: pd.DataFrame,
                     cycle_summary: pd.DataFrame,
                     cfg: dict) -> list[dict]:
    """
    Scan test data and cycle summary for anomalies.

    Returns a list of dicts: {type, severity, message, cycle, time_s}
    severity: "warning" | "critical"
    """
    anomalies = []
    bat_cfg = cfg.get("battery", {})
    ana_cfg = cfg.get("analysis", {})

    max_temp   = bat_cfg.get("max_temperature_c", 60.0)
    crit_temp  = bat_cfg.get("critical_temperature_c", 80.0)
    min_v      = bat_cfg.get("min_voltage_v", 2.5)
    max_v      = bat_cfg.get("max_voltage_v", 4.2)
    cap_thresh = ana_cfg.get("capacity_fade_threshold", 0.80)
    ce_min     = ana_cfg.get("coulombic_efficiency_min", 0.98)

    # ── Temperature ──
    if "temperature_c" in df.columns:
        temp = df["temperature_c"].dropna()
        warn_rows = df[temp > max_temp]
        crit_rows = df[temp > crit_temp]

        if not crit_rows.empty:
            anomalies.append({
                "type": "thermal_runaway_risk",
                "severity": "critical",
                "message": f"Temperature exceeded {crit_temp}°C - thermal runaway risk",
                "cycle": int(crit_rows["cycle_index"].iloc[0]),
                "time_s": float(crit_rows["time_s"].iloc[0]),
            })
        elif not warn_rows.empty:
            anomalies.append({
                "type": "high_temperature",
                "severity": "warning",
                "message": f"Temperature exceeded {max_temp}°C",
                "cycle": int(warn_rows["cycle_index"].iloc[0]),
                "time_s": float(warn_rows["time_s"].iloc[0]),
            })

    # ── Voltage limits ──
    ov_rows = df[df["voltage_v"] > max_v + 0.05]
    uv_rows = df[df["voltage_v"] < min_v - 0.05]

    if not ov_rows.empty:
        anomalies.append({
            "type": "overvoltage",
            "severity": "critical",
            "message": f"Voltage exceeded {max_v + 0.05:.2f} V (overvoltage)",
            "cycle": int(ov_rows["cycle_index"].iloc[0]),
            "time_s": float(ov_rows["time_s"].iloc[0]),
        })
    if not uv_rows.empty:
        anomalies.append({
            "type": "undervoltage",
            "severity": "warning",
            "message": f"Voltage dropped below {min_v - 0.05:.2f} V (deep discharge)",
            "cycle": int(uv_rows["cycle_index"].iloc[0]),
            "time_s": float(uv_rows["time_s"].iloc[0]),
        })

    # ── Capacity fade ──
    if not cycle_summary.empty and "capacity_retention_pct" in cycle_summary.columns:
        faded = cycle_summary[
            cycle_summary["capacity_retention_pct"] < cap_thresh * 100
        ]
        if not faded.empty:
            first_fade_cycle = faded.index[0]
            ret = faded["capacity_retention_pct"].iloc[0]
            anomalies.append({
                "type": "capacity_fade",
                "severity": "warning",
                "message": f"Capacity retention dropped to {ret:.1f}% at cycle {first_fade_cycle}",
                "cycle": int(first_fade_cycle),
                "time_s": np.nan,
            })

    # ── Coulombic efficiency ──
    if not cycle_summary.empty and "coulombic_efficiency_pct" in cycle_summary.columns:
        low_ce = cycle_summary[
            cycle_summary["coulombic_efficiency_pct"] < ce_min * 100
        ]
        # Ignore first cycle (often low CE) and NaN
        low_ce = low_ce[low_ce.index > 1].dropna(
            subset=["coulombic_efficiency_pct"]
        )
        if not low_ce.empty:
            worst_cycle = low_ce["coulombic_efficiency_pct"].idxmin()
            worst_ce    = low_ce.loc[worst_cycle, "coulombic_efficiency_pct"]
            anomalies.append({
                "type": "low_coulombic_efficiency",
                "severity": "warning",
                "message": f"CE dropped to {worst_ce:.2f}% at cycle {worst_cycle}",
                "cycle": int(worst_cycle),
                "time_s": np.nan,
            })

    logger.info("Anomaly detection: %d issues found", len(anomalies))
    return anomalies


# ── Summary stats ──────────────────────────────────────────────────────────

def compute_summary_stats(df: pd.DataFrame,
                          cycle_summary: pd.DataFrame,
                          cfg: dict) -> dict:
    """Return a flat dict of key statistics for the report."""
    stats: dict = {}

    stats["total_cycles"] = int(df["cycle_index"].max()) if not df.empty else 0
    stats["test_duration_h"] = round(df["time_s"].max() / 3600, 2) if not df.empty else 0

    if not cycle_summary.empty:
        dch = cycle_summary["discharge_capacity_ah"].dropna()
        if not dch.empty:
            stats["first_cycle_capacity_ah"] = round(float(dch.iloc[0]), 4)
            stats["last_cycle_capacity_ah"]  = round(float(dch.iloc[-1]), 4)
            stats["final_retention_pct"]     = round(
                float(cycle_summary["capacity_retention_pct"].iloc[-1]), 2
            ) if "capacity_retention_pct" in cycle_summary.columns else None

        ce = cycle_summary["coulombic_efficiency_pct"].dropna()
        if not ce.empty:
            stats["avg_coulombic_efficiency_pct"] = round(float(ce.mean()), 3)

        stats["total_energy_discharged_wh"] = round(
            float(cycle_summary["discharge_energy_wh"].sum()), 3
        ) if "discharge_energy_wh" in cycle_summary.columns else None

    if "temperature_c" in df.columns:
        stats["max_temperature_c"] = round(float(df["temperature_c"].max()), 2)

    return stats


# ── Main entry point ───────────────────────────────────────────────────────

def run(df: pd.DataFrame, cfg: dict) -> BatteryMetrics:
    """
    Run all analyses on a normalised DataFrame.

    Returns a BatteryMetrics object with all results.
    """
    logger.info("Starting analysis…")

    cycle_summary = compute_cycle_summary(df, cfg)
    dcir          = compute_dcir(df, cfg)

    # dQ/dV for first and last cycle
    max_cycle = int(df["cycle_index"].max()) if not df.empty else 1
    dqdv_first = compute_dqdv(df, cfg, cycle=1, step="discharge")
    dqdv_last  = compute_dqdv(df, cfg, cycle=max_cycle, step="discharge")
    dqdv_first["label"] = "Cycle 1"
    dqdv_last["label"]  = f"Cycle {max_cycle}"
    dqdv = pd.concat([dqdv_first, dqdv_last], ignore_index=True)

    anomalies    = detect_anomalies(df, cycle_summary, cfg)
    summary_stats = compute_summary_stats(df, cycle_summary, cfg)

    logger.info("Analysis complete. Summary: %s", summary_stats)

    return BatteryMetrics(
        cycle_summary=cycle_summary,
        dcir_mohm=dcir,
        dqdv=dqdv,
        anomalies=anomalies,
        summary_stats=summary_stats,
    )
