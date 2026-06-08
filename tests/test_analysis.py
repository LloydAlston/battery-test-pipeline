"""
test_analysis.py
----------------
Unit tests for the refactored analysis module.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[2]))

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    compute_cycle_summary,
    compute_dcir,
    compute_dqdv,
    detect_anomalies,
    run,
    BatteryMetrics
)

DEFAULT_CFG = {
    "battery": {
        "nominal_capacity_ah": 5.0,
        "nominal_voltage_v": 3.6,
        "min_voltage_v": 2.5,
        "max_voltage_v": 4.2,
        "max_temperature_c": 60.0,
        "critical_temperature_c": 80.0,
    },
    "analysis": {
        "dcir_pulse_duration_s": 10,
        "capacity_fade_threshold": 0.80,
        "coulombic_efficiency_min": 0.98,
        "dqdv_smoothing_window": 11,
    },
}

# ── Helpers ────────────────────────────────────────────────────────────────

def _make_cycle_df(n_cycles: int = 3) -> pd.DataFrame:
    records = []
    t = 0.0
    for cyc in range(1, n_cycles + 1):
        # Charge
        for _ in range(100):
            records.append({
                "time_s": t, "voltage_v": 4.0, "current_a": 5.0, 
                "temperature_c": 25.0, "cycle_index": cyc, "step_type": "charge"
            })
            t += 10
        # Discharge
        for _ in range(100):
            records.append({
                "time_s": t, "voltage_v": 3.5, "current_a": -5.0, 
                "temperature_c": 25.0, "cycle_index": cyc, "step_type": "discharge"
            })
            t += 10
    return pd.DataFrame(records)

@pytest.fixture()
def cycling_df():
    return _make_cycle_df(n_cycles=2)

# ── Tests ──────────────────────────────────────────────────────────────────

class TestAnalysisIntegrity:
    def test_run_returns_metrics(self, cycling_df):
        metrics = run(cycling_df, DEFAULT_CFG)
        assert isinstance(metrics, BatteryMetrics)
        assert not metrics.cycle_summary.empty

    def test_anomaly_detection_thermal(self):
        df = _make_cycle_df(n_cycles=1)
        df.loc[0, "temperature_c"] = 90.0
        summary = compute_cycle_summary(df, DEFAULT_CFG)
        anomalies = detect_anomalies(df, summary, DEFAULT_CFG)
        assert any(a["type"] == "CRITICAL_THERMAL" for a in anomalies)

    def test_dqdv_output(self, cycling_df):
        # dQ/dV needs a voltage sweep, our helper is flat, so it might be empty
        # but the function should handle it gracefully.
        res = compute_dqdv(cycling_df, DEFAULT_CFG, cycle=1)
        assert isinstance(res, pd.DataFrame)
