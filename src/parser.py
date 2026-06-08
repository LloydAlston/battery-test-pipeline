"""
parser.py
---------
Ingest and normalize raw test data from diverse battery cycler formats.

This module uses a Registry pattern to decouple individual file parsers from 
the main ingestion logic, allowing for easy extension as new hardware is added.
"""

import re
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Type

import h5py
import numpy as np
import pandas as pd

from src.exceptions import ParserError

logger = logging.getLogger(__name__)

# Standardised column names used throughout the pipeline
COL_TIME    = "time_s"
COL_VOLT    = "voltage_v"
COL_CURR    = "current_a"
COL_TEMP    = "temperature_c"
COL_CYCLE   = "cycle_index"
COL_STEP    = "step_index"
COL_TYPE    = "step_type"

_ALIASES = {
    COL_TIME:  ["time", "time_s", "test_time(s)", "test time(s)", "timestamp", "time(s)", "time [s]", "t(s)"],
    COL_VOLT:  ["voltage", "voltage_v", "voltage(v)", "voltage [v]", "v(v)", "ecell/v", "volt", "u(v)"],
    COL_CURR:  ["current", "current_a", "current(a)", "current [a]", "i(a)", "<i>/ma", "cur(a)", "i/ma"],
    COL_TEMP:  ["temperature", "temperature_c", "temp", "temp(c)", "temp [c]", "temperature(°c)", "aux_temperature_1(c)", "t(°c)"],
    COL_CYCLE: ["cycle_index", "cycle", "cycle number", "cyc", "cycle_number"],
    COL_STEP:  ["step_index", "step", "step number", "step_number"],
    COL_TYPE:  ["step_type", "status", "state", "mode", "step mode"],
}

_MA_ALIASES = {"<i>/ma", "i/ma", "cur(ma)"}


class BaseParser(ABC):
    """Abstract base class for all battery data parsers."""
    
    @abstractmethod
    def identify(self, path: Path, header: str) -> bool:
        """Return True if this parser can handle the given file."""
        pass

    @abstractmethod
    def load(self, path: Path) -> pd.DataFrame:
        """Parse the file and return a raw DataFrame."""
        pass

    def get_metadata(self, path: Path) -> dict:
        """Extract metadata (Cell ID, Serial, etc.) from headers if possible."""
        return {}


class NewareParser(BaseParser):
    def identify(self, path: Path, header: str) -> bool:
        return any(k in header.lower() for k in ["neware", "barcode", "channel id"])

    def load(self, path: Path) -> pd.DataFrame:
        # Neware files often have variable header lengths; we find the main data block
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for i, line in enumerate(f):
                if re.search(r"record\s*id|step\s*index|cycle\s*index", line, re.I):
                    return pd.read_csv(path, skiprows=i, encoding="utf-8-sig", low_memory=False)
        raise ParserError(f"Could not find data header in Neware file: {path.name}")


class BioLogicParser(BaseParser):
    def identify(self, path: Path, header: str) -> bool:
        return any(k in header.lower() for k in ["ec-lab", "biologic", "ecell/v"])

    def load(self, path: Path) -> pd.DataFrame:
        # BioLogic MPT files are tab-separated with a fixed header length descriptor
        with open(path, encoding="latin-1", errors="replace") as f:
            for line in f:
                if line.startswith("Nb header lines"):
                    try:
                        skip = int(line.split(":")[1].strip()) - 1
                        return pd.read_csv(path, skiprows=skip, sep="\t", encoding="latin-1", 
                                           low_memory=False, decimal=",")
                    except (ValueError, IndexError):
                        break
        raise ParserError(f"Invalid BioLogic MPT header in {path.name}")

    def get_metadata(self, path: Path) -> dict:
        metadata = {}
        # Attempt to find Cell ID or Experiment Name from header
        with open(path, encoding="latin-1", errors="replace") as f:
            for _ in range(15): # Scan first 15 lines
                line = f.readline()
                if "Run on" in line:
                    metadata["timestamp"] = line.split(":", 1)[1].strip()
                if "Device" in line:
                    metadata["device"] = line.split(":", 1)[1].strip()
        return metadata


class ArbinParser(BaseParser):
    def identify(self, path: Path, header: str) -> bool:
        return any(k in header.lower() for k in ["arbin", "test_time(s)"])

    def load(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


class HDF5Parser(BaseParser):
    def identify(self, path: Path, header: str) -> bool:
        return path.suffix.lower() in {".hdf5", ".h5"}

    def load(self, path: Path) -> pd.DataFrame:
        records = []
        with h5py.File(path, "r") as f:
            f.visititems(lambda name, obj: records.append((name, obj[:])) if isinstance(obj, h5py.Dataset) else None)
        
        if not records:
            raise ParserError(f"No datasets found in HDF5: {path.name}")

        data, ref_len = {}, None
        for name, arr in records:
            if arr.ndim == 1:
                if ref_len is None: ref_len = len(arr)
                if len(arr) == ref_len: data[name.split("/")[-1]] = arr
        return pd.DataFrame(data)


class GenericParser(BaseParser):
    """Fallback parser for generic CSV files."""
    def identify(self, path: Path, header: str) -> bool:
        return True # Always fallback

    def load(self, path: Path) -> pd.DataFrame:
        for sep in [",", ";", "\t"]:
            try:
                df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)
                if len(df.columns) > 2: return df
            except Exception: continue
        raise ParserError(f"Unrecognized file format or corrupt CSV: {path.name}")


# ── Parser Registry ───────────────────────────────────────────────────────────

class ParserRegistry:
    def __init__(self):
        self._parsers: list[BaseParser] = [
            NewareParser(), BioLogicParser(), ArbinParser(), HDF5Parser()
        ]
        self._fallback = GenericParser()

    def get_parser(self, path: Path) -> BaseParser:
        # Peek at first 2KB for identification
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
                header = f.read(2048)
        except Exception:
            header = ""
        
        for p in self._parsers:
            if p.identify(path, header):
                return p
        return self._fallback


_REGISTRY = ParserRegistry()


# ── Standardisation Logic ─────────────────────────────────────────────────────

def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Rationale: Battery cyclers use wildly inconsistent column names. We map 
    them to a pipeline standard and handle unit conversions (mA -> A)."""
    col_map = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    for standard, aliases in _ALIASES.items():
        for alias in aliases:
            if alias.lower() in lower_cols:
                original = lower_cols[alias.lower()]
                col_map[original] = standard
                # Convert mA -> A if the alias suggests milli-units
                if standard == COL_CURR and alias.lower() in _MA_ALIASES:
                    df[original] = df[original] / 1000.0
                break

    df = df.rename(columns=col_map)
    
    # Fill missing columns with NaN to avoid KeyError in analysis
    for col in [COL_TIME, COL_VOLT, COL_CURR, COL_TEMP, COL_CYCLE, COL_STEP, COL_TYPE]:
        if col not in df.columns:
            df[col] = np.nan
    return df


def _infer_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Rationale: Some exports (Generic CSVs) lack cycle/step info. We infer 
    step_type from current sign and cycle_index from 'Charge' transitions."""
    if df[COL_TYPE].isna().all():
        df[COL_TYPE] = np.select([df[COL_CURR] > 0.01, df[COL_CURR] < -0.01], 
                                 ["charge", "discharge"], default="rest")
    
    if df[COL_CYCLE].isna().all():
        # New cycle starts when we move from rest/discharge into charge
        step = df[COL_TYPE].fillna("rest")
        df[COL_CYCLE] = ((step == "charge") & (step.shift(1) != "charge")).cumsum()
    return df


# ── Public API ────────────────────────────────────────────────────────────────

def load(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists(): raise FileNotFoundError(f"Missing file: {path}")

    # Use registry to find appropriate parser
    engine = _REGISTRY.get_parser(path)
    logger.info("Using %s for %s", engine.__class__.__name__, path.name)
    
    df = engine.load(path)
    df = _normalise(df)
    
    # Basic data integrity clean-up
    df = df.dropna(subset=[COL_TIME, COL_VOLT]).copy()
    df = df.sort_values(COL_TIME).reset_index(drop=True)
    
    # Coerce numeric types (parsers often return objects for mixed columns)
    for col in [COL_TIME, COL_VOLT, COL_CURR, COL_TEMP]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = _infer_indices(df)
    
    # Log metadata for traceability
    meta = engine.get_metadata(path)
    if meta: logger.info("Metadata extracted: %s", meta)
    
    return df

def save_processed(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")
