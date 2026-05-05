"""
generate_sample.py
------------------
Generate a realistic synthetic battery cycling dataset for testing the pipeline.

Simulates a Li-ion cell (NMC-style) undergoing:
  - N charge / discharge cycles at 1C
  - Realistic capacity fade (~0.05% per cycle)
  - Temperature rise during discharge
  - DCIR pulses at start of each half-cycle
  - Occasional noise / anomaly injection (optional)

Run
---
    python tests/sample_data/generate_sample.py
    python tests/sample_data/generate_sample.py --cycles 50 --output data/raw/test_50c.csv
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Physics helpers ────────────────────────────────────────────────────────

def _ocv_from_soc(soc: np.ndarray) -> np.ndarray:
    """Simplified NMC OCV vs SoC curve (polynomial fit)."""
    # Coefficients tuned to give ~2.5 V at SoC=0, ~4.2 V at SoC=1
    return (
        -1.031 * np.exp(-35.0 * soc)
        + 3.685
        + 0.2156 * soc
        - 0.1178 * soc ** 2
        + 0.3201 * soc ** 3
    )


def _temperature_profile(n_points: int, t_ambient: float = 25.0,
                          t_rise: float = 8.0) -> np.ndarray:
    """Simulate temperature rise during a half-cycle and cool-down at rest."""
    t = np.linspace(0, np.pi, n_points)
    return t_ambient + t_rise * np.sin(t) + np.random.normal(0, 0.3, n_points)


# ── Generator ─────────────────────────────────────────────────────────────

def generate(
    n_cycles: int       = 30,
    capacity_ah: float  = 5.0,
    c_rate: float       = 1.0,
    dt_s: float         = 5.0,         # time resolution (s)
    capacity_fade_pct_per_cycle: float = 0.05,
    inject_anomaly: bool = False,
    anomaly_cycle: int   = 20,
    seed: int            = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic battery cycling DataFrame.

    Parameters
    ----------
    n_cycles    : number of charge / discharge cycles
    capacity_ah : nominal capacity (Ah)
    c_rate      : C-rate for charge and discharge
    dt_s        : timestep (seconds)
    capacity_fade_pct_per_cycle : linear fade per cycle (%)
    inject_anomaly  : if True, inject a thermal event at anomaly_cycle
    seed        : random seed for reproducibility

    Returns
    -------
    pd.DataFrame with columns matching the pipeline standard
    """
    np.random.seed(seed)

    records = []
    t_abs   = 0.0    # absolute time (s)

    for cycle in range(1, n_cycles + 1):
        # Capacity fades each cycle
        fade  = 1.0 - (capacity_fade_pct_per_cycle / 100) * (cycle - 1)
        cap   = capacity_ah * max(fade, 0.6)
        i_mag = cap * c_rate                     # current magnitude (A)
        n_pts = int(cap / i_mag * 3600 / dt_s)  # points per half-cycle

        # ── CHARGE ──────────────────────────────────────────────────────
        soc = np.linspace(0.05, 1.0, n_pts)
        ocv = _ocv_from_soc(soc)
        dcir_ohm = 0.020 + 0.005 * (1 - fade)   # resistance grows with aging
        v_chg = ocv + i_mag * dcir_ohm + np.random.normal(0, 0.005, n_pts)
        v_chg = np.clip(v_chg, 3.0, 4.25)
        temp  = _temperature_profile(n_pts, t_rise=5.0 + (1 - fade) * 3)

        for k in range(n_pts):
            records.append({
                "time_s":        round(t_abs, 2),
                "voltage_v":     round(float(v_chg[k]), 4),
                "current_a":     round(i_mag, 4),
                "temperature_c": round(float(temp[k]), 2),
                "cycle_index":   cycle,
                "step_index":    1,
                "step_type":     "charge",
            })
            t_abs += dt_s

        # ── REST (post-charge) ───────────────────────────────────────────
        rest_pts = 60   # 5-min rest
        for k in range(rest_pts):
            records.append({
                "time_s":        round(t_abs, 2),
                "voltage_v":     round(float(_ocv_from_soc(np.array([1.0]))[0]), 4),
                "current_a":     0.0,
                "temperature_c": round(float(temp[-1]) - k * 0.05, 2),
                "cycle_index":   cycle,
                "step_index":    2,
                "step_type":     "rest",
            })
            t_abs += dt_s

        # ── DISCHARGE ────────────────────────────────────────────────────
        soc_d = np.linspace(1.0, 0.05, n_pts)
        ocv_d = _ocv_from_soc(soc_d)
        t_rise = 8.0 + (1 - fade) * 5
        if inject_anomaly and cycle == anomaly_cycle:
            t_rise = 55.0   # thermal event
        temp_d = _temperature_profile(n_pts, t_rise=t_rise)
        v_dch  = ocv_d - i_mag * dcir_ohm + np.random.normal(0, 0.005, n_pts)
        v_dch  = np.clip(v_dch, 2.48, 4.2)

        for k in range(n_pts):
            records.append({
                "time_s":        round(t_abs, 2),
                "voltage_v":     round(float(v_dch[k]), 4),
                "current_a":     round(-i_mag, 4),
                "temperature_c": round(float(temp_d[k]), 2),
                "cycle_index":   cycle,
                "step_index":    3,
                "step_type":     "discharge",
            })
            t_abs += dt_s

        # ── REST (post-discharge) ────────────────────────────────────────
        for k in range(rest_pts):
            records.append({
                "time_s":        round(t_abs, 2),
                "voltage_v":     round(float(_ocv_from_soc(np.array([0.05]))[0]), 4),
                "current_a":     0.0,
                "temperature_c": round(float(temp_d[-1]) - k * 0.05, 2),
                "cycle_index":   cycle,
                "step_index":    4,
                "step_type":     "rest",
            })
            t_abs += dt_s

        logger.debug("Cycle %d  cap=%.4f Ah  t=%.1f h", cycle, cap, t_abs / 3600)

    df = pd.DataFrame(records)
    logger.info(
        "Generated %d rows | %d cycles | %.1f h",
        len(df), n_cycles, df["time_s"].max() / 3600,
    )
    return df


def save(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Sample data saved → %s", path)
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    ap = argparse.ArgumentParser(description="Generate synthetic battery test data")
    ap.add_argument("--cycles",  type=int,   default=30,
                    help="Number of cycles (default: 30)")
    ap.add_argument("--cap",     type=float, default=5.0,
                    help="Nominal capacity Ah (default: 5.0)")
    ap.add_argument("--crate",   type=float, default=1.0,
                    help="C-rate (default: 1.0)")
    ap.add_argument("--anomaly", action="store_true",
                    help="Inject thermal anomaly at cycle 20")
    ap.add_argument("--output",  type=str,
                    default="data/raw/sample_test.csv",
                    help="Output CSV path")
    args = ap.parse_args()

    df = generate(
        n_cycles=args.cycles,
        capacity_ah=args.cap,
        c_rate=args.crate,
        inject_anomaly=args.anomaly,
    )
    save(df, args.output)
