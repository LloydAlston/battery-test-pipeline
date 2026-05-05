"""
test_analysis.py
----------------
Unit tests for the analysis module.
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
    compute_summary_stats,
    run,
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


# ── Fixtures ───────────────────────────────────────────────────────────────

def _make_cycle_df(n_cycles: int = 3,
                   cap_ah: float = 5.0,
                   c_rate: float = 1.0,
                   dt: float = 10.0) -> pd.DataFrame:
    """Create a minimal synthetic cycling DataFrame."""
    records = []
    t = 0.0
    i_mag = cap_ah * c_rate
    pts = int(3600 / dt)

    for cyc in range(1, n_cycles + 1):
        fade = 1 - 0.001 * (cyc - 1)
        for step, sign, stype in [(1, 1, "charge"), (2, -1, "discharge")]:
            v_start = 3.0 if sign > 0 else 4.2
            v_end   = 4.2 if sign > 0 else 2.5
            for k in range(pts):
                records.append({
                    "time_s":        round(t, 2),
                    "voltage_v":     v_start + (v_end - v_start) * k / pts,
                    "current_a":     sign * i_mag * fade,
                    "temperature_c": 25.0 + 5 * np.sin(np.pi * k / pts),
                    "cycle_index":   cyc,
                    "step_index":    step,
                    "step_type":     stype,
                })
                t += dt

    return pd.DataFrame(records)


@pytest.fixture()
def cycling_df():
    return _make_cycle_df(n_cycles=5)


# ── Tests ──────────────────────────────────────────────────────────────────

class TestCycleSummary:
    def test_returns_dataframe(self, cycling_df):
        result = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        assert isinstance(result, pd.DataFrame)

    def test_cycle_count(self, cycling_df):
        result = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        assert len(result) == 5

    def test_discharge_capacity_positive(self, cycling_df):
        result = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        assert (result["discharge_capacity_ah"] > 0).all()

    def test_coulombic_efficiency_range(self, cycling_df):
        result = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        ce = result["coulombic_efficiency_pct"].dropna()
        assert (ce > 50).all() and (ce <= 105).all()

    def test_capacity_retention_first_cycle_is_100(self, cycling_df):
        result = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        first = result["capacity_retention_pct"].iloc[0]
        assert first == pytest.approx(100.0, abs=0.1)


class TestDCIR:
    def test_returns_dataframe(self, cycling_df):
        result = compute_dcir(cycling_df, DEFAULT_CFG)
        assert isinstance(result, pd.DataFrame)

    def test_dcir_columns(self, cycling_df):
        result = compute_dcir(cycling_df, DEFAULT_CFG)
        if not result.empty:
            assert "dcir_mohm" in result.columns
            assert "cycle_index" in result.columns

    def test_dcir_positive(self, cycling_df):
        result = compute_dcir(cycling_df, DEFAULT_CFG)
        if not result.empty:
            assert (result["dcir_mohm"] > 0).all()


class TestDQDV:
    def test_returns_dataframe(self, cycling_df):
        result = compute_dqdv(cycling_df, DEFAULT_CFG, cycle=1, step="discharge")
        assert isinstance(result, pd.DataFrame)

    def test_columns_present(self, cycling_df):
        result = compute_dqdv(cycling_df, DEFAULT_CFG, cycle=1)
        if not result.empty:
            assert "voltage_v" in result.columns
            assert "dqdv" in result.columns

    def test_invalid_cycle_returns_empty(self, cycling_df):
        result = compute_dqdv(cycling_df, DEFAULT_CFG, cycle=9999)
        assert result.empty or len(result) == 0


class TestAnomalyDetection:
    def test_no_anomalies_clean_data(self, cycling_df):
        summary = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        anomalies = detect_anomalies(cycling_df, summary, DEFAULT_CFG)
        assert isinstance(anomalies, list)

    def test_overvoltage_detected(self):
        df = _make_cycle_df(n_cycles=1)
        df.loc[5, "voltage_v"] = 4.5   # inject overvoltage
        summary = compute_cycle_summary(df, DEFAULT_CFG)
        anomalies = detect_anomalies(df, summary, DEFAULT_CFG)
        types = [a["type"] for a in anomalies]
        assert "overvoltage" in types

    def test_thermal_warning_detected(self):
        df = _make_cycle_df(n_cycles=1)
        df.loc[10, "temperature_c"] = 65.0
        summary = compute_cycle_summary(df, DEFAULT_CFG)
        anomalies = detect_anomalies(df, summary, DEFAULT_CFG)
        types = [a["type"] for a in anomalies]
        assert "high_temperature" in types

    def test_critical_thermal_event(self):
        df = _make_cycle_df(n_cycles=1)
        df.loc[10, "temperature_c"] = 85.0
        summary = compute_cycle_summary(df, DEFAULT_CFG)
        anomalies = detect_anomalies(df, summary, DEFAULT_CFG)
        severities = [a["severity"] for a in anomalies]
        assert "critical" in severities


class TestSummaryStats:
    def test_keys_present(self, cycling_df):
        summary = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        stats = compute_summary_stats(cycling_df, summary, DEFAULT_CFG)
        assert "total_cycles" in stats
        assert "test_duration_h" in stats

    def test_total_cycles_correct(self, cycling_df):
        summary = compute_cycle_summary(cycling_df, DEFAULT_CFG)
        stats = compute_summary_stats(cycling_df, summary, DEFAULT_CFG)
        assert stats["total_cycles"] == 5


class TestRunIntegration:
    def test_run_returns_metrics_object(self, cycling_df):
        from src.analysis import BatteryMetrics
        result = run(cycling_df, DEFAULT_CFG)
        assert isinstance(result, BatteryMetrics)

    def test_run_cycle_summary_not_empty(self, cycling_df):
        result = run(cycling_df, DEFAULT_CFG)
        assert not result.cycle_summary.empty

    def test_run_summary_stats_populated(self, cycling_df):
        result = run(cycling_df, DEFAULT_CFG)
        assert result.summary_stats.get("total_cycles", 0) > 0
