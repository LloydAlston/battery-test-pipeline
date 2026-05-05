"""
test_parser.py
--------------
Unit tests for the parser module.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.parser import _normalise_columns, _infer_step_type, _infer_cycle_index, load


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    """Write a minimal generic CSV test file."""
    df = pd.DataFrame({
        "time_s":        np.linspace(0, 3600, 100),
        "voltage_v":     np.linspace(3.0, 4.2, 100),
        "current_a":     np.ones(100) * 5.0,
        "temperature_c": np.ones(100) * 25.0,
        "cycle_index":   np.ones(100, dtype=int),
        "step_index":    np.ones(100, dtype=int),
        "step_type":     ["charge"] * 100,
    })
    path = tmp_path / "test_data.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "time_s":        np.linspace(0, 7200, 200),
        "voltage_v":     np.concatenate([np.linspace(3.0, 4.2, 100),
                                          np.linspace(4.2, 2.5, 100)]),
        "current_a":     np.concatenate([np.ones(100) * 5.0,
                                          np.ones(100) * -5.0]),
        "temperature_c": np.ones(200) * 28.0,
        "cycle_index":   np.concatenate([np.ones(100), np.ones(100)]),
        "step_index":    np.ones(200),
        "step_type":     ["charge"] * 100 + ["discharge"] * 100,
    })


# ── Tests ──────────────────────────────────────────────────────────────────

class TestNormaliseColumns:
    def test_standard_column_names_unchanged(self):
        df = pd.DataFrame(columns=["time_s", "voltage_v", "current_a",
                                   "temperature_c"])
        result = _normalise_columns(df)
        for col in ["time_s", "voltage_v", "current_a", "temperature_c"]:
            assert col in result.columns

    def test_alias_mapping(self):
        df = pd.DataFrame({
            "Voltage(V)": [3.5],
            "Current(A)": [1.0],
            "Time(s)":    [0.0],
        })
        result = _normalise_columns(df)
        assert "voltage_v" in result.columns
        assert "current_a" in result.columns
        assert "time_s" in result.columns

    def test_missing_columns_filled_with_nan(self):
        df = pd.DataFrame({"time_s": [0.0], "voltage_v": [3.5]})
        result = _normalise_columns(df)
        assert "temperature_c" in result.columns
        assert pd.isna(result["temperature_c"].iloc[0])

    def test_ma_to_a_conversion(self):
        df = pd.DataFrame({"i/mA": [1000.0]})
        result = _normalise_columns(df)
        assert result["current_a"].iloc[0] == pytest.approx(1.0)


class TestInferStepType:
    def test_positive_current_is_charge(self):
        df = pd.DataFrame({
            "current_a": [1.0, 2.0],
            "step_type": [np.nan, np.nan],
        })
        result = _infer_step_type(df)
        assert all(result["step_type"] == "charge")

    def test_negative_current_is_discharge(self):
        df = pd.DataFrame({
            "current_a": [-1.0, -2.0],
            "step_type": [np.nan, np.nan],
        })
        result = _infer_step_type(df)
        assert all(result["step_type"] == "discharge")

    def test_near_zero_is_rest(self):
        df = pd.DataFrame({
            "current_a": [0.0, 0.005],
            "step_type": [np.nan, np.nan],
        })
        result = _infer_step_type(df)
        assert all(result["step_type"] == "rest")


class TestLoadCSV:
    def test_load_returns_dataframe(self, sample_csv: Path):
        df = load(sample_csv)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_load_has_required_columns(self, sample_csv: Path):
        df = load(sample_csv)
        required = ["time_s", "voltage_v", "current_a"]
        for col in required:
            assert col in df.columns

    def test_load_sorted_by_time(self, sample_csv: Path):
        df = load(sample_csv)
        assert df["time_s"].is_monotonic_increasing

    def test_load_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load(tmp_path / "does_not_exist.csv")

    def test_numeric_columns(self, sample_csv: Path):
        df = load(sample_csv)
        for col in ["time_s", "voltage_v", "current_a"]:
            assert pd.api.types.is_numeric_dtype(df[col])
