"""
parser.py
---------
Ingest raw test data from common battery cycler formats:
  - Generic CSV  (voltage, current, temperature, time columns)
  - Neware  CSV  (auto-detected by header keywords)
  - BioLogic MPT (tab-separated, header skip)
  - Arbin  CSV   (auto-detected)
  - HDF5 / H5    (channel datasets)

All loaders return a normalised DataFrame with columns:
  time_s, voltage_v, current_a, temperature_c,
  cycle_index, step_index, step_type
"""

import re
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Column aliases ────────────────────────────────────────────────────────────
_ALIASES = {
    "time_s": [
        "time", "time_s", "test_time(s)", "test time(s)", "timestamp",
        "time(s)", "time [s]", "t(s)",
    ],
    "voltage_v": [
        "voltage", "voltage_v", "voltage(v)", "voltage [v]", "v(v)",
        "ecell/v", "volt", "u(v)",
    ],
    "current_a": [
        "current", "current_a", "current(a)", "current [a]", "i(a)",
        "<i>/ma", "cur(a)", "i/ma",
    ],
    "temperature_c": [
        "temperature", "temperature_c", "temp", "temp(c)", "temp [c]",
        "temperature(°c)", "aux_temperature_1(c)", "t(°c)",
    ],
    "cycle_index": [
        "cycle_index", "cycle", "cycle number", "cyc", "cycle_number",
    ],
    "step_index": [
        "step_index", "step", "step number", "step_number",
    ],
    "step_type": [
        "step_type", "status", "state", "mode", "step mode",
    ],
}

_CURRENT_MA_KEYWORDS = {"<i>/ma", "i/ma", "cur(ma)"}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw columns to the pipeline standard names."""
    col_map: dict[str, str] = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    for standard, aliases in _ALIASES.items():
        for alias in aliases:
            if alias.lower() in lower_cols:
                original = lower_cols[alias.lower()]
                col_map[original] = standard
                # Convert mA → A if needed
                if standard == "current_a" and alias.lower() in _CURRENT_MA_KEYWORDS:
                    df[original] = df[original] / 1000.0
                break

    df = df.rename(columns=col_map)

    # Ensure all expected columns exist
    for col in ["time_s", "voltage_v", "current_a", "temperature_c",
                "cycle_index", "step_index", "step_type"]:
        if col not in df.columns:
            df[col] = np.nan

    return df


def _infer_step_type(df: pd.DataFrame) -> pd.DataFrame:
    """If step_type is missing, infer from current sign."""
    if df["step_type"].isna().all():
        conditions = [
            df["current_a"] > 0.01,
            df["current_a"] < -0.01,
        ]
        choices = ["charge", "discharge"]
        df["step_type"] = np.select(conditions, choices, default="rest")
    return df


def _infer_cycle_index(df: pd.DataFrame) -> pd.DataFrame:
    """If cycle_index is missing, detect cycles from step_type transitions."""
    if df["cycle_index"].isna().all():
        step = df["step_type"].fillna("rest")
        # A new cycle starts each time we transition into 'charge'
        charge_start = (step == "charge") & (step.shift(1) != "charge")
        df["cycle_index"] = charge_start.cumsum()
    return df


# ── Format detectors ──────────────────────────────────────────────────────────

def _is_neware(header: str) -> bool:
    return any(k in header.lower() for k in ["neware", "barcode", "channel id"])


def _is_biologic(header: str) -> bool:
    return any(k in header.lower() for k in ["ec-lab", "biologic", "ecell/v"])


def _is_arbin(header: str) -> bool:
    return any(k in header.lower() for k in ["arbin", "test_time(s)", "aux_temperature"])


# ── Loaders ───────────────────────────────────────────────────────────────────

def _load_neware_csv(path: Path) -> pd.DataFrame:
    logger.info("Detected Neware CSV format")
    # Neware files have a multi-line header; data starts after the line
    # containing 'Record ID' or similar
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        lines = f.readlines()

    skip = 0
    for i, line in enumerate(lines):
        if re.search(r"record\s*id|step\s*index|cycle\s*index", line, re.I):
            skip = i
            break

    df = pd.read_csv(path, skiprows=skip, encoding="utf-8-sig", low_memory=False)
    return df


def _load_biologic_mpt(path: Path) -> pd.DataFrame:
    logger.info("Detected BioLogic MPT/CSV format")
    with open(path, encoding="latin-1", errors="replace") as f:
        lines = f.readlines()

    # BioLogic header ends at line starting with "Nb header lines :"
    skip = 0
    for line in lines:
        if line.startswith("Nb header lines"):
            try:
                skip = int(line.split(":")[1].strip()) - 1
            except (ValueError, IndexError):
                skip = 0
            break

    df = pd.read_csv(
        path, skiprows=skip, sep="\t", encoding="latin-1",
        low_memory=False, decimal=","
    )
    return df


def _load_arbin_csv(path: Path) -> pd.DataFrame:
    logger.info("Detected Arbin CSV format")
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    return df


def _load_generic_csv(path: Path) -> pd.DataFrame:
    logger.info("Loading as generic CSV")
    # Try comma first, then semicolon
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)
            if len(df.columns) > 2:
                return df
        except Exception:
            continue
    raise ValueError(f"Cannot parse CSV: {path}")


def _load_hdf5(path: Path) -> pd.DataFrame:
    logger.info("Loading HDF5 file")
    records = []
    with h5py.File(path, "r") as f:
        # Walk all datasets and collect arrays
        def _collect(name, obj):
            if isinstance(obj, h5py.Dataset):
                records.append((name, obj[:]))

        f.visititems(_collect)

    if not records:
        raise ValueError(f"No datasets found in {path}")

    # Attempt to build DataFrame from top-level arrays of equal length
    data = {}
    ref_len = None
    for name, arr in records:
        key = name.split("/")[-1]
        if arr.ndim == 1:
            if ref_len is None:
                ref_len = len(arr)
            if len(arr) == ref_len:
                data[key] = arr

    return pd.DataFrame(data)


# ── Public API ────────────────────────────────────────────────────────────────

def load(path: str | Path) -> pd.DataFrame:
    """
    Load a battery test file and return a normalised DataFrame.

    Parameters
    ----------
    path : str or Path
        Path to the test file (.csv, .txt, .mpt, .hdf5, .h5, .xlsx)

    Returns
    -------
    pd.DataFrame
        Columns: time_s, voltage_v, current_a, temperature_c,
                 cycle_index, step_index, step_type
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if not path.exists():
        raise FileNotFoundError(f"Test file not found: {path}")

    logger.info("Loading: %s", path.name)

    # ── HDF5 ──
    if suffix in {".hdf5", ".h5"}:
        df = _load_hdf5(path)

    # ── Excel ──
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)

    # ── Text / CSV ──
    else:
        # Peek at header to identify format
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                header = "".join(f.readline() for _ in range(10))
        except Exception:
            header = ""

        if _is_neware(header):
            df = _load_neware_csv(path)
        elif _is_biologic(header):
            df = _load_biologic_mpt(path)
        elif _is_arbin(header):
            df = _load_arbin_csv(path)
        else:
            df = _load_generic_csv(path)

    # ── Normalise ──
    df = _normalise_columns(df)
    df = df.dropna(subset=["time_s", "voltage_v"]).copy()
    df = df.sort_values("time_s").reset_index(drop=True)

    # Numeric coercion
    for col in ["time_s", "voltage_v", "current_a", "temperature_c"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = _infer_step_type(df)
    df = _infer_cycle_index(df)

    logger.info(
        "Loaded %d rows | cycles: %d | duration: %.1f h",
        len(df),
        int(df["cycle_index"].max()),
        df["time_s"].max() / 3600,
    )
    return df


def save_processed(df: pd.DataFrame, path: str | Path) -> None:
    """Save the processed DataFrame as a compressed CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")
    logger.info("Saved processed data → %s", path)
