#!/usr/bin/env python3
"""
main.py
-------
Command-line entry point for the Battery Test Pipeline.

Examples
--------
# Run pipeline on a single file
    python main.py run data/raw/my_test.csv

# Generate sample data and run
    python main.py demo

# Start folder watcher
    python main.py watch

# Run pipeline on all CSVs in a folder
    python main.py batch data/raw/

# Just generate sample data
    python main.py generate --cycles 30 --output data/raw/sample.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# ── Logging setup ──────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="a"),
    ],
)
logger = logging.getLogger("battery_pipeline")


# ── Config loader ──────────────────────────────────────────────────────────

def load_cfg(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Sub-commands ───────────────────────────────────────────────────────────

def cmd_run(args, cfg):
    """Run the full pipeline on a single file."""
    from src.pipeline import run_file
    result = run_file(args.file, cfg)
    print("\n" + str(result))
    return 0 if result.success else 1


def cmd_batch(args, cfg):
    """Run the pipeline on every supported file in a folder."""
    from src.pipeline import run_file

    folder = Path(args.folder)
    exts   = {".csv", ".txt", ".mpt", ".hdf5", ".h5", ".xlsx"}
    files  = [f for f in folder.iterdir() if f.suffix.lower() in exts]

    if not files:
        logger.warning("No supported files found in %s", folder)
        return 1

    logger.info("Batch processing %d files…", len(files))
    results = [run_file(f, cfg) for f in files]

    ok  = sum(1 for r in results if r.success)
    err = len(results) - ok
    print(f"\nBatch complete: {ok} succeeded, {err} failed")
    return 0 if err == 0 else 1


def cmd_demo(args, cfg):
    """Generate synthetic data and run the full pipeline as a demo."""
    from tests.sample_data.generate_sample import generate, save
    from src.pipeline import run_file

    logger.info("Generating synthetic test data…")
    df = generate(
        n_cycles=30,
        inject_anomaly=True,
        anomaly_cycle=20,
    )
    demo_path = Path("data/raw/demo_test.csv")
    save(df, demo_path)

    logger.info("Running pipeline on demo data…")
    result = run_file(demo_path, cfg)
    print("\n" + str(result))

    if result.report_pdf:
        print(f"\nReport ready: {result.report_pdf.resolve()}")
    return 0 if result.success else 1


def cmd_generate(args, cfg):
    """Generate synthetic test data only."""
    from tests.sample_data.generate_sample import generate, save
    df = generate(
        n_cycles=args.cycles,
        capacity_ah=args.cap,
        c_rate=args.crate,
        inject_anomaly=args.anomaly,
    )
    save(df, args.output)
    return 0


def cmd_watch(args, cfg):
    """Start the folder watcher."""
    from src.watcher import start
    start(cfg)
    return 0


# ── CLI ────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="battery-pipeline",
        description="Automated Battery Test Data Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--config", default="config.yaml",
                    help="Path to config.yaml (default: config.yaml)")

    sub = ap.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Process a single test file")
    p_run.add_argument("file", type=Path, help="Path to raw test file")

    # batch
    p_batch = sub.add_parser("batch", help="Process all files in a folder")
    p_batch.add_argument("folder", type=Path, help="Folder containing test files")

    # demo
    sub.add_parser("demo", help="Generate demo data and run pipeline")

    # generate
    p_gen = sub.add_parser("generate", help="Generate synthetic test data")
    p_gen.add_argument("--cycles",  type=int,   default=30)
    p_gen.add_argument("--cap",     type=float, default=5.0)
    p_gen.add_argument("--crate",   type=float, default=1.0)
    p_gen.add_argument("--anomaly", action="store_true",
                       help="Inject thermal anomaly at cycle 20")
    p_gen.add_argument("--output",  type=Path,
                       default=Path("data/raw/sample_test.csv"))

    # watch
    sub.add_parser("watch", help="Watch folder for new files (auto-process)")

    return ap


def main():
    ap   = build_parser()
    args = ap.parse_args()
    cfg  = load_cfg(args.config)

    dispatch = {
        "run":      cmd_run,
        "batch":    cmd_batch,
        "demo":     cmd_demo,
        "generate": cmd_generate,
        "watch":    cmd_watch,
    }

    sys.exit(dispatch[args.command](args, cfg))


if __name__ == "__main__":
    main()
