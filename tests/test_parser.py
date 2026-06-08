"""
test_parser.py
--------------
Unit tests for the registry-based parser module.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.parser import _REGISTRY, load

# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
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


# ── Tests ──────────────────────────────────────────────────────────────────

class TestParserRegistry:
    def test_registry_contains_parsers(self):
        assert len(_REGISTRY._parsers) > 0

    def test_get_parser_returns_base_parser(self, sample_csv):
        parser = _REGISTRY.get_parser(sample_csv)
        from src.parser import BaseParser
        assert isinstance(parser, BaseParser)


class TestLoadIntegration:
    def test_load_returns_dataframe(self, sample_csv: Path):
        df = load(sample_csv)
        assert isinstance(df, pd.DataFrame)
        assert not df.empty

    def test_load_has_required_columns(self, sample_csv: Path):
        df = load(sample_csv)
        for col in ["time_s", "voltage_v", "current_a", "cycle_index", "step_type"]:
            assert col in df.columns

    def test_load_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load(tmp_path / "ghost.csv")
