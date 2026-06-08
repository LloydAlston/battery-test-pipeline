"""
visualization.py
----------------
Generate interactive Plotly figures and static PNGs for engineering reports.

Rationale:
Visualization is the primary interface for interpreting battery health. We use 
Plotly for deep-dive interactive analysis and Matplotlib equivalents for 
high-resolution static embedding in PDF dossiers.
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # Rationale: Prevent GUI overhead on headless servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analysis import BatteryMetrics

logger = logging.getLogger(__name__)

# ── Styling ────────────────────────────────────────────────────────────────
# Rationale: Use a cohesive 'Dark' theme inspired by modern IDEs to reduce 
# eye strain during long telemetry reviews and map well to dark-themed reports.
_PLOTLY_TEMPLATE = "plotly_dark"
_CYCLE_COLORS    = ["#00d4ff", "#ff6b35", "#7fff6e", "#ffd700", "#ff69b4", "#c8a4ff"]


def _cycle_color(i: int) -> str:
    return _CYCLE_COLORS[i % len(_CYCLE_COLORS)]


# ── Plotly Core ────────────────────────────────────────────────────────────

def _fig_base(title: str, rows: int = 1, cols: int = 1, **subplot_kw) -> go.Figure:
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes=True, **subplot_kw)
    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        title=dict(text=title, font=dict(size=16)),
        paper_bgcolor="rgba(0,0,0,0)", # Transparent for report embedding
        plot_bgcolor="#0d1117",
        font=dict(color="#e6edf3"),
        margin=dict(l=60, r=30, t=70, b=50),
    )
    return fig


# ── 1. Voltage / Current / Temperature profile ─────────────────────────────

def plot_voltage_current_profile(df: pd.DataFrame, cfg: dict) -> go.Figure:
    """Rationale: This is the raw 'health check'. We separate V, I, and T to 
    allow for time-correlated event analysis (e.g., current spike -> temp rise)."""
    has_temp = "temperature_c" in df.columns and not df["temperature_c"].isna().all()
    rows = 3 if has_temp else 2
    
    fig = _fig_base("Battery Test — Raw Telemetry", rows=rows, cols=1, 
                    subplot_titles=["Voltage (V)", "Current (A)", "Temperature (°C)"])

    th = df["time_s"] / 3600.0

    # Voltage panel
    fig.add_trace(go.Scatter(x=th, y=df["voltage_v"], name="Voltage", line=dict(color="#00d4ff")), row=1, col=1)

    # Current panel - Rationale: Colouring by sign helps visually distinguish 
    # charge vs discharge regimes instantly.
    c = df["current_a"]
    fig.add_trace(go.Scatter(x=th[c >= 0], y=c[c >= 0], name="Charge", line=dict(color="#7fff6e")), row=2, col=1)
    fig.add_trace(go.Scatter(x=th[c < 0],  y=c[c < 0],  name="Discharge", line=dict(color="#ff6b35")), row=2, col=1)

    if has_temp:
        fig.add_trace(go.Scatter(x=th, y=df["temperature_c"], name="Temp", line=dict(color="#ffd700")), row=3, col=1)
        # Safety line
        mx_t = cfg.get("battery", {}).get("max_temperature_c", 60)
        fig.add_hline(y=mx_t, line_dash="dash", line_color="red", annotation_text=f"Limit {mx_t}°C", row=3, col=1)

    fig.update_xaxes(title_text="Time (h)", row=rows, col=1)
    return fig


# ── 2. Charge / Discharge curves ──────────────────────────────────────────

def plot_charge_discharge_curves(df: pd.DataFrame, max_cycles: int = 10) -> go.Figure:
    """Rationale: Overlaying V-Q curves allows engineers to visualize 'capacity 
    slippage' and structural degradation over the lifetime of the cell."""
    fig = _fig_base("Voltage vs. Capacity (V-Q)")
    
    all_cyc = sorted(df["cycle_index"].unique())
    selected = all_cyc[:5] + all_cyc[-5:] if len(all_cyc) > 10 else all_cyc

    for i, cyc in enumerate(selected):
        for mode in ["charge", "discharge"]:
            grp = df[(df["cycle_index"] == cyc) & (df["step_type"] == mode)].copy()
            if len(grp) < 2: continue
            
            grp = grp.sort_values("time_s")
            dt = grp["time_s"].diff().fillna(0)
            cap = (np.abs(grp["current_a"]) * dt / 3600.0).cumsum()

            fig.add_trace(go.Scatter(
                x=cap, y=grp["voltage_v"],
                name=f"Cyc {cyc} {mode.upper()}",
                line=dict(color=_cycle_color(i), dash="solid" if mode == "discharge" else "dot", width=1.3)
            ))

    fig.update_xaxes(title_text="Capacity (Ah)")
    fig.update_yaxes(title_text="Voltage (V)")
    return fig


# ── 3. Capacity Fade ───────────────────────────────────────────────────────

def plot_capacity_fade(summary: pd.DataFrame, cfg: dict) -> go.Figure:
    """Rationale: Standard degradation plot. Shows the trend towards the 
    End-of-Life (EOL) threshold (typically 80% retention)."""
    fig = _fig_base("Degradation & Efficiency Metrics", rows=2, cols=1, 
                    subplot_titles=["Capacity (Ah)", "Coulombic Efficiency (%)"])

    idx = summary.index
    fig.add_trace(go.Scatter(x=idx, y=summary["discharge_capacity_ah"], name="Disch. Cap", mode="lines+markers"), row=1, col=1)
    
    # 80% Line
    nom = cfg.get("battery", {}).get("nominal_capacity_ah")
    if nom:
        fig.add_hline(y=nom * 0.8, line_dash="dash", line_color="#ffd700", annotation_text="80% SOH", row=1, col=1)

    if "coulombic_efficiency_pct" in summary.columns:
        fig.add_trace(go.Scatter(x=idx, y=summary["coulombic_efficiency_pct"], name="CE (%)", marker=dict(color="#00d4ff")), row=2, col=1)

    fig.update_xaxes(title_text="Cycle", row=2, col=1)
    return fig


# ── 4. DCIR ────────────────────────────────────────────────────────────────

def plot_dcir(dcir_df: pd.DataFrame) -> go.Figure:
    """Rationale: Increasing internal resistance is a key marker of cell aging. 
    A sudden jump often indicates a mechanical or interconnection failure."""
    if dcir_df.empty: return _fig_base("DCIR (No Data)")

    fig = _fig_base("Internal Resistance Evolution (DCIR)")
    fig.add_trace(go.Scatter(x=dcir_df["cycle_index"], y=dcir_df["dcir_mohm"], mode="markers", name="DCIR (mΩ)"))
    
    # Rolling trend
    if len(dcir_df) > 5:
        rolled = dcir_df.groupby("cycle_index")["dcir_mohm"].mean()
        fig.add_trace(go.Scatter(x=rolled.index, y=rolled.values, name="Per-Cycle Mean", line=dict(color="#ffd700", width=2)))

    fig.update_yaxes(title_text="Resistance (mΩ)")
    return fig


# ── 5. dQ/dV ───────────────────────────────────────────────────────────────

def plot_dqdv(dqdv_df: pd.DataFrame) -> go.Figure:
    """Rationale: dQ/dV peaks show phase transition shifts. Changes in peak 
    location/height indicate specific degradation modes (e.g. LAM, LLI)."""
    if dqdv_df.empty: return _fig_base("dQ/dV Analysis (Insufficient Data)")

    fig = _fig_base("Differential Capacity Analysis (dQ/dV)")
    for i, (lbl, grp) in enumerate(dqdv_df.groupby("label")):
        fig.add_trace(go.Scatter(x=grp["voltage_v"], y=grp["dqdv"], name=lbl, line=dict(width=1.5)))

    fig.update_xaxes(title_text="Voltage (V)")
    fig.update_yaxes(title_text="dQ/dV (Ah/V)")
    return fig


# ── IO ─────────────────────────────────────────────────────────────────────

def save_all(df: pd.DataFrame, metrics: BatteryMetrics, cfg: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = {}

    plots = {
        "01_raw_profile":   plot_voltage_current_profile(df, cfg),
        "02_vq_curves":     plot_charge_discharge_curves(df),
        "03_capacity_fade": plot_capacity_fade(metrics.cycle_summary, cfg),
        "04_dcir":          plot_dcir(metrics.dcir_mohm),
        "05_dqdv":          plot_dqdv(metrics.dqdv),
    }

    for name, fig in plots.items():
        # Export HTML
        html = out / f"{name}.html"
        fig.write_html(str(html))
        
        # Export PNG (Rationale: Cleanly embeddable in PDF without flickering issues)
        png = out / f"{name}.png"
        try:
            fig.update_layout(title=None, margin=dict(t=20))
            fig.write_image(str(png), width=1200, height=600, scale=2) # High DPI for reports
            saved[name] = png
        except Exception:
            logger.warning("Matplotlib/Kaleido PNG export failed. Ensure 'kaleido' is installed.")

    return saved
