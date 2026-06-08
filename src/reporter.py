"""
reporter.py
-----------
Automated generation of technical test reports using FPDF2.

Rationale:
In high-throughput battery testing, clear reporting is just as critical as 
accurate analysis. This module automates the assembly of a dark-themed 
engineering dossier that includes anomaly logs and visual health summaries.
"""

import logging
from datetime import datetime
from pathlib import Path

from fpdf import FPDF
from src.analysis import BatteryMetrics

logger = logging.getLogger(__name__)

# ── Design Tokens ──────────────────────────────────────────────────────────
# Rationale: Using a consistent color palette across analysis, plotting, 
# and reporting creates a professional, 'integrated system' feel.
_COLORS = {
    "bg":      (13,  17, 23),
    "surface": (22,  27, 34),
    "accent":  (0,  212, 255),
    "text":    (230, 237, 243),
    "warn":    (255, 165, 0),
    "danger":  (255, 68, 68),
    "muted":   (139, 148, 158),
}

class BatteryReport(FPDF):
    """Custom PDF template for dark-themed battery dossiers."""
    
    def __init__(self, cfg: dict):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.cfg = cfg
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(20, 20, 20)
        self.set_font("Helvetica", "", 9) # Rationale: Web-safe core fonts are reliable across OS.

    def header(self):
        if self.page_no() > 1:
            self.set_fill_color(*_COLORS["surface"])
            self.rect(0, 0, 210, 15, "F")
            self.set_text_color(*_COLORS["muted"])
            self.cell(0, 10, f"{self.cfg.get('reporting', {}).get('project_name', 'Battery Project')} | Technical Report", ln=True)

    def footer(self):
        self.set_y(-15)
        self.set_text_color(*_COLORS["muted"])
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def _apply_bg(self):
        self.set_fill_color(*_COLORS["bg"])
        self.rect(0, 0, 210, 297, "F")

    def _section_title(self, txt: str):
        self.ln(5)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*_COLORS["accent"])
        self.cell(0, 10, txt.upper(), ln=True)
        self.ln(2)

    def _insert_plot(self, path: Path, caption: str):
        if not path or not path.exists(): return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*_COLORS["muted"])
        self.cell(0, 5, caption, ln=True, align="C")
        self.image(str(path), x=22, w=166)
        self.ln(5)


def generate(metrics: BatteryMetrics, png_paths: dict[str, Path], cfg: dict, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    
    pdf = BatteryReport(cfg)
    
    # ── Page 1: Cover ──
    pdf.add_page()
    pdf._apply_bg()
    
    pdf.ln(50)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(*_COLORS["accent"])
    pdf.cell(0, 20, cfg.get("reporting", {}).get("project_name", "Battery Campaign"), ln=True, align="C")
    
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(*_COLORS["muted"])
    pdf.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")
    
    # Summary Box
    pdf.ln(20)
    pdf.set_fill_color(*_COLORS["surface"])
    pdf.rect(40, pdf.get_y(), 130, 60, "F")
    pdf.set_xy(50, pdf.get_y() + 10)
    
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*_COLORS["text"])
    s = metrics.summary_stats
    pdf.cell(0, 8, f"Total Cycles: {s.get('total_cycles', '-')}", ln=True)
    pdf.cell(0, 8, f"Final Retention: {s.get('final_retention', '-'):.1f}%", ln=True)
    pdf.cell(0, 8, f"Max Operating Temp: {s.get('max_temp', '-')}°C", ln=True)
    pdf.cell(0, 8, f"Anomaly Count: {len(metrics.anomalies)}", ln=True)

    # ── Page 2: Anomalies ──
    pdf.add_page()
    pdf._apply_bg()
    pdf._section_title("Anomaly & Health Logs")
    
    if not metrics.anomalies:
        pdf.set_text_color(*_COLORS["text"])
        pdf.cell(0, 10, "No critical anomalies or safety violations detected.", ln=True)
    else:
        for a in metrics.anomalies:
            color = _COLORS["danger"] if a.get("severity") == "critical" else _COLORS["warn"]
            pdf.set_text_color(*color)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 7, f"[{a.get('type')}] Cycle {a.get('cycle')}", ln=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*_COLORS["text"])
            pdf.multi_cell(0, 5, a.get("message", ""))
            pdf.ln(3)

    # ── Page 3: Figures ──
    pdf.add_page()
    pdf._apply_bg()
    pdf._section_title("Engineering Visualization")
    
    fig_meta = [
        ("01_raw_profile", "Time-series Telemetry (V/I/T)"),
        ("03_capacity_fade", "Lifetime Degradation & CE"),
        ("05_dqdv", "Differential Capacity (dQ/dV) Analysis")
    ]
    
    for key, caption in fig_meta:
        if pdf.get_y() > 220:
            pdf.add_page()
            pdf._apply_bg()
        pdf._insert_plot(png_paths.get(key), caption)

    pdf.output(str(out))
    logger.info("Technical dossier generated: %s", out)
    return out
