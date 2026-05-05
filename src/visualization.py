"""
visualization.py
----------------
Generate all standard battery test plots using Plotly (interactive)
and Matplotlib (static PNG export for reports).

Public functions
----------------
plot_voltage_current_profile  : Raw V/I/T vs time (time-series)
plot_charge_discharge_curves  : Voltage vs capacity per cycle
plot_capacity_fade            : Capacity & CE vs cycle number
plot_dcir                     : DCIR vs cycle
plot_dqdv                     : Differential capacity curves
save_all                      : Save every figure to disk
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analysis import BatteryMetrics

logger = logging.getLogger(__name__)

# ── Styling ────────────────────────────────────────────────────────────────

_PLOTLY_TEMPLATE = "plotly_dark"
_MPL_STYLE       = "dark_background"
_CYCLE_COLORS    = [
    "#00d4ff", "#ff6b35", "#7fff6e", "#ffd700",
    "#ff69b4", "#c8a4ff", "#ff4444", "#00ffcc",
]


def _cycle_color(i: int) -> str:
    return _CYCLE_COLORS[i % len(_CYCLE_COLORS)]


# ── Plotly helpers ─────────────────────────────────────────────────────────

def _fig_base(title: str, rows: int = 1, cols: int = 1,
              shared_xaxes: bool = True, **subplot_kw) -> go.Figure:
    fig = make_subplots(
        rows=rows, cols=cols,
        shared_xaxes=shared_xaxes,
        **subplot_kw,
    )
    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        title=dict(text=title, font=dict(size=16)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0d1117",
        font=dict(color="#e6edf3"),
        legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor="#30363d"),
        margin=dict(l=60, r=30, t=70, b=50),
    )
    return fig


# ── 1. Voltage / Current / Temperature profile ─────────────────────────────

def plot_voltage_current_profile(df: pd.DataFrame,
                                  cfg: dict) -> go.Figure:
    """Multi-panel time-series: voltage, current, temperature."""
    has_temp = "temperature_c" in df.columns and not df["temperature_c"].isna().all()
    rows = 3 if has_temp else 2
    row_titles = ["Voltage (V)", "Current (A)"]
    if has_temp:
        row_titles.append("Temperature (°C)")

    fig = _fig_base(
        "Battery Test — Raw Profile",
        rows=rows, cols=1,
        shared_xaxes=True,
        subplot_titles=row_titles,
    )

    time_h = df["time_s"] / 3600

    fig.add_trace(
        go.Scatter(x=time_h, y=df["voltage_v"],
                   mode="lines", name="Voltage",
                   line=dict(color="#00d4ff", width=1)),
        row=1, col=1,
    )

    # Colour current by sign
    pos_mask = df["current_a"] >= 0
    fig.add_trace(
        go.Scatter(x=time_h[pos_mask], y=df["current_a"][pos_mask],
                   mode="lines", name="Charge",
                   line=dict(color="#7fff6e", width=1)),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=time_h[~pos_mask], y=df["current_a"][~pos_mask],
                   mode="lines", name="Discharge",
                   line=dict(color="#ff6b35", width=1)),
        row=2, col=1,
    )

    if has_temp:
        max_t = cfg.get("battery", {}).get("max_temperature_c", 60)
        fig.add_trace(
            go.Scatter(x=time_h, y=df["temperature_c"],
                       mode="lines", name="Temperature",
                       line=dict(color="#ffd700", width=1)),
            row=3, col=1,
        )
        fig.add_hline(
            y=max_t, line_dash="dash",
            line_color="red", annotation_text=f"Warn {max_t}°C",
            row=3, col=1,
        )

    fig.update_xaxes(title_text="Time (h)", row=rows, col=1)
    return fig


# ── 2. Charge / Discharge curves per cycle ─────────────────────────────────

def plot_charge_discharge_curves(df: pd.DataFrame,
                                  max_cycles: int = 10) -> go.Figure:
    """Voltage vs. cumulative capacity for first N and last N cycles."""
    fig = _fig_base("Charge / Discharge Curves", rows=1, cols=1,
                    shared_xaxes=False)

    all_cycles = sorted(df["cycle_index"].unique())
    # Pick up to max_cycles/2 from start and end
    half = max_cycles // 2
    selected = list(dict.fromkeys(
        all_cycles[:half] + all_cycles[-half:]
    ))

    for i, cycle in enumerate(selected):
        for step in ["charge", "discharge"]:
            grp = df[(df["cycle_index"] == cycle) & (df["step_type"] == step)]
            if len(grp) < 2:
                continue
            grp = grp.sort_values("time_s")
            dt  = grp["time_s"].diff().fillna(0)
            cap = (np.abs(grp["current_a"]) * dt / 3600).cumsum()

            dash = "solid" if step == "discharge" else "dot"
            fig.add_trace(go.Scatter(
                x=cap, y=grp["voltage_v"],
                mode="lines",
                name=f"Cycle {cycle} {step[:3].upper()}",
                line=dict(color=_cycle_color(i), dash=dash, width=1.5),
                showlegend=True,
            ))

    fig.update_xaxes(title_text="Capacity (Ah)")
    fig.update_yaxes(title_text="Voltage (V)")
    return fig


# ── 3. Capacity fade & Coulombic efficiency ────────────────────────────────

def plot_capacity_fade(cycle_summary: pd.DataFrame,
                       cfg: dict) -> go.Figure:
    """Capacity and Coulombic efficiency vs cycle number."""
    fig = _fig_base("Capacity Fade & Coulombic Efficiency",
                    rows=2, cols=1, shared_xaxes=True,
                    subplot_titles=["Capacity (Ah)", "Coulombic Efficiency (%)"])

    idx = cycle_summary.index

    # Discharge
    if "discharge_capacity_ah" in cycle_summary.columns:
        fig.add_trace(go.Scatter(
            x=idx, y=cycle_summary["discharge_capacity_ah"],
            mode="lines+markers", name="Discharge",
            line=dict(color="#ff6b35"), marker=dict(size=4),
        ), row=1, col=1)

    # Charge
    if "charge_capacity_ah" in cycle_summary.columns:
        fig.add_trace(go.Scatter(
            x=idx, y=cycle_summary["charge_capacity_ah"],
            mode="lines+markers", name="Charge",
            line=dict(color="#7fff6e"), marker=dict(size=4),
        ), row=1, col=1)

    # 80 % retention line
    nom = cfg.get("battery", {}).get("nominal_capacity_ah")
    if nom:
        fig.add_hline(y=nom * 0.8, line_dash="dash", line_color="#ffd700",
                      annotation_text="80 % retention", row=1, col=1)

    # Coulombic efficiency
    if "coulombic_efficiency_pct" in cycle_summary.columns:
        fig.add_trace(go.Scatter(
            x=idx, y=cycle_summary["coulombic_efficiency_pct"],
            mode="lines+markers", name="CE (%)",
            line=dict(color="#00d4ff"), marker=dict(size=4),
        ), row=2, col=1)
        fig.add_hline(y=98, line_dash="dash", line_color="#ff4444",
                      annotation_text="98% threshold", row=2, col=1)

    fig.update_xaxes(title_text="Cycle Number", row=2, col=1)
    return fig


# ── 4. DCIR ────────────────────────────────────────────────────────────────

def plot_dcir(dcir_df: pd.DataFrame) -> go.Figure:
    """DCIR (mΩ) scatter vs time and per cycle."""
    if dcir_df.empty:
        fig = _fig_base("DCIR — No Data Available")
        fig.add_annotation(text="No DCIR pulse events detected",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=14))
        return fig

    fig = _fig_base("DC Internal Resistance (DCIR)", rows=1, cols=1,
                    shared_xaxes=False)

    fig.add_trace(go.Scatter(
        x=dcir_df["cycle_index"], y=dcir_df["dcir_mohm"],
        mode="markers", name="DCIR",
        marker=dict(color="#c8a4ff", size=6, opacity=0.8),
    ))

    # Rolling mean
    if len(dcir_df) > 5:
        rolled = dcir_df.groupby("cycle_index")["dcir_mohm"].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=rolled["cycle_index"], y=rolled["dcir_mohm"],
            mode="lines", name="Mean per cycle",
            line=dict(color="#ffd700", width=2),
        ))

    fig.update_xaxes(title_text="Cycle Number")
    fig.update_yaxes(title_text="DCIR (mΩ)")
    return fig


# ── 5. dQ/dV ───────────────────────────────────────────────────────────────

def plot_dqdv(dqdv_df: pd.DataFrame) -> go.Figure:
    """Differential capacity (dQ/dV) curves."""
    if dqdv_df.empty:
        fig = _fig_base("dQ/dV — No Data Available")
        fig.add_annotation(text="Insufficient data for dQ/dV",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(size=14))
        return fig

    fig = _fig_base("Differential Capacity Analysis (dQ/dV)", rows=1, cols=1,
                    shared_xaxes=False)

    for i, (label, grp) in enumerate(dqdv_df.groupby("label")):
        fig.add_trace(go.Scatter(
            x=grp["voltage_v"], y=grp["dqdv"],
            mode="lines", name=str(label),
            line=dict(color=_cycle_color(i), width=1.5),
        ))

    fig.update_xaxes(title_text="Voltage (V)")
    fig.update_yaxes(title_text="dQ/dV (Ah/V)")
    return fig


# ── Static PNG via Matplotlib ──────────────────────────────────────────────

def _plotly_to_png(fig: go.Figure, path: Path, dpi: int = 150) -> None:
    """Export a Plotly figure to a static PNG via kaleido, hiding title."""
    try:
        # Create a copy and strip title to avoid overlap with report header
        fig_clean = go.Figure(fig)
        fig_clean.update_layout(title=None, margin=dict(t=30))
        fig_clean.write_image(str(path), width=1200, height=600, scale=dpi / 72)
        logger.info("PNG saved → %s", path)
    except Exception as e:
        logger.warning("PNG export failed (%s). Install kaleido.", e)


# ── Save all figures ───────────────────────────────────────────────────────

def save_all(df: pd.DataFrame,
             metrics: BatteryMetrics,
             cfg: dict,
             output_dir: str | Path) -> dict[str, Path]:
    """
    Generate and save all figures.

    Returns a dict mapping figure name → saved PNG path.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dpi = cfg.get("visualization", {}).get("dpi", 150)
    saved: dict[str, Path] = {}

    figures = {
        "01_raw_profile":   plot_voltage_current_profile(df, cfg),
        "02_vq_curves":     plot_charge_discharge_curves(df),
        "03_capacity_fade": plot_capacity_fade(metrics.cycle_summary, cfg),
        "04_dcir":          plot_dcir(metrics.dcir_mohm),
        "05_dqdv":          plot_dqdv(metrics.dqdv),
    }

    for name, fig in figures.items():
        # Interactive HTML
        if cfg.get("visualization", {}).get("export_html", True):
            html_path = out / f"{name}.html"
            fig.write_html(str(html_path))
            logger.info("HTML saved → %s", html_path)

        # Static PNG
        if cfg.get("visualization", {}).get("export_png", True):
            png_path = out / f"{name}.png"
            _plotly_to_png(fig, png_path, dpi=dpi)
            saved[name] = png_path

    return saved
