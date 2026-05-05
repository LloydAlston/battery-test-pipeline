"""
pipeline.py
-----------
Orchestrator — ties together parser → analysis → visualization → reporter.

Usage
-----
    from src import pipeline
    import yaml

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    result = pipeline.run_file("data/raw/my_test.csv", cfg)
    print(result)
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from src import analysis, parser, reporter, visualization

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    input_file: Path
    processed_csv: Path | None
    report_pdf: Path | None
    figures_dir: Path | None
    metrics: analysis.BatteryMetrics | None
    success: bool
    error: str | None = None

    def __str__(self):
        lines = [
            f"Pipeline result for: {self.input_file.name}",
            f"  Success      : {self.success}",
        ]
        if self.error:
            lines.append(f"  Error        : {self.error}")
        if self.metrics and self.metrics.summary_stats:
            s = self.metrics.summary_stats
            lines += [
                f"  Cycles       : {s.get('total_cycles', '—')}",
                f"  Duration     : {s.get('test_duration_h', '—')} h",
                f"  Final Cap.   : {s.get('last_cycle_capacity_ah', '—')} Ah",
                f"  Retention    : {s.get('final_retention_pct', '—')} %",
                f"  Anomalies    : {len(self.metrics.anomalies)}",
            ]
        if self.report_pdf:
            lines.append(f"  Report       : {self.report_pdf}")
        return "\n".join(lines)


def run_file(input_path: str | Path, cfg: dict) -> PipelineResult:
    """
    Run the full pipeline for a single test file.

    Steps
    -----
    1. Parse raw file → normalised DataFrame
    2. Save processed CSV (optional)
    3. Run analysis → BatteryMetrics
    4. Generate figures → PNG + HTML
    5. Generate PDF report

    Parameters
    ----------
    input_path : path to the raw test file
    cfg        : config dict (from config.yaml)

    Returns
    -------
    PipelineResult
    """
    input_path = Path(input_path)
    stem       = input_path.stem

    processed_dir  = Path(cfg.get("pipeline", {}).get("processed_folder", "data/processed"))
    reports_dir    = Path(cfg.get("pipeline", {}).get("reports_folder", "reports"))
    figures_dir    = reports_dir / stem / "figures"

    processed_csv  = processed_dir / f"{stem}_processed.csv.gz"
    report_pdf     = reports_dir   / stem / f"{stem}_report.pdf"

    logger.info("=" * 60)
    logger.info("Pipeline start: %s", input_path.name)

    try:
        # 1. Parse
        df = parser.load(input_path)

        # 2. Save processed
        parser.save_processed(df, processed_csv)

        # 3. Analyse
        metrics = analysis.run(df, cfg)

        # 4. Visualise
        png_paths = visualization.save_all(df, metrics, cfg, figures_dir)

        # 5. Report
        report_path = reporter.generate(metrics, png_paths, cfg, report_pdf)

        logger.info("Pipeline complete → %s", report_pdf)
        return PipelineResult(
            input_file=input_path,
            processed_csv=processed_csv,
            report_pdf=report_path,
            figures_dir=figures_dir,
            metrics=metrics,
            success=True,
        )

    except Exception as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        return PipelineResult(
            input_file=input_path,
            processed_csv=None,
            report_pdf=None,
            figures_dir=None,
            metrics=None,
            success=False,
            error=str(exc),
        )
