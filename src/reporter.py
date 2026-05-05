"""
reporter.py
-----------
Auto-generate a structured PDF test report from analysis results.

The report contains
  - Cover page with campaign metadata
  - Summary (key stats & anomaly table)
  - Cycle summary table
  - Embedded PNG figures (voltage profile, capacity fade, dQ/dV, DCIR)
  - Anomaly log
"""

import logging
import textwrap
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

from src.analysis import BatteryMetrics

logger = logging.getLogger(__name__)

# ── Colours (R, G, B) ──────────────────────────────────────────────────────
_BG        = (13,  17, 23)
_SURFACE   = (22,  27, 34)
_BORDER    = (48,  54, 61)
_ACCENT    = (0,  212, 255)
_TEXT      = (230, 237, 243)
_SUBTEXT   = (139, 148, 158)
_OK        = (127, 255, 110)
_WARN      = (255, 215,   0)
_CRITICAL  = (255,  68,  68)


def _sanitize(text: str) -> str:
    """Strip non-latin-1 characters for fpdf2 core fonts."""
    return text.encode('latin-1', errors='replace').decode('latin-1')

_SEVERITY_COLOR = {
    "warning":  _WARN,
    "critical": _CRITICAL,
}


class BatteryReport(FPDF):
    def __init__(self, cfg: dict):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.cfg = cfg
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(20, 20, 20)

        # Register Unicode-capable font
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        if Path(font_path).exists():
            self.add_font("DejaVu", "", font_path)
            self.add_font("DejaVu", "B", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
            self.add_font("DejaVu", "I", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf")
            self.add_font("DejaVu", "BI", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf")
            self.font_family_main = "DejaVu"
        else:
            self.font_family_main = "Helvetica"

    # ── Header / Footer ────────────────────────────────────────────────────

    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(*_SURFACE)
        self.rect(0, 0, 210, 12, "F")
        self.set_font(self.font_family_main, "B", 8)
        self.set_text_color(*_SUBTEXT)
        project = self.cfg.get("reporting", {}).get("project_name", "")
        self.cell(0, 12, f"{project}  |  Battery Test Report", align="L")
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font(self.font_family_main, "", 8)
        self.set_text_color(*_SUBTEXT)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    # ── Helpers ────────────────────────────────────────────────────────────

    def _fill_bg(self):
        self.set_fill_color(*_BG)
        self.rect(0, 0, 210, 297, "F")

    def _section_title(self, text: str):
        self.ln(4)
        self.set_font(self.font_family_main, "B", 12)
        self.set_text_color(*_ACCENT)
        self.cell(0, 8, text, ln=True)
        self.set_draw_color(*_BORDER)
        self.set_line_width(0.3)
        self.line(20, self.get_y(), 190, self.get_y())
        self.ln(3)

    def _body_text(self, text: str, indent: int = 0):
        self.set_font(self.font_family_main, "", 9)
        self.set_text_color(*_TEXT)
        self.set_x(20 + indent)
        self.multi_cell(170 - indent, 5, text)

    def _kv(self, key: str, value: str, color=None):
        """Key: value inline."""
        self.set_font(self.font_family_main, "B", 9)
        self.set_text_color(*_SUBTEXT)
        self.cell(60, 6, key + ":")
        self.set_font(self.font_family_main, "", 9)
        self.set_text_color(*(color or _TEXT))
        self.cell(0, 6, str(value), ln=True)

    def _table_header(self, cols: list[tuple[str, int]]):
        """cols = [(label, width_mm), ...]"""
        self.set_fill_color(*_SURFACE)
        self.set_text_color(*_ACCENT)
        self.set_font(self.font_family_main, "B", 8)
        self.set_draw_color(*_BORDER)
        self.set_line_width(0.2)
        for label, w in cols:
            self.cell(w, 7, label, border=1, fill=True, align="C")
        self.ln()

    def _table_row(self, values: list[str], cols: list[tuple[str, int]],
                   even: bool = False, color=None):
        self.set_fill_color(*((_SURFACE) if even else _BG))
        self.set_text_color(*(color or _TEXT))
        self.set_font(self.font_family_main, "", 8)
        for val, (_, w) in zip(values, cols):
            self.cell(w, 6, str(val), border=1, fill=True, align="R")
        self.ln()

    def _insert_image(self, path: Path, caption: str, w: int = 165):
        if not path or not path.exists():
            self._body_text(f"[Figure not available: {caption}]")
            return
        self.set_font(self.font_family_main, "I", 8)
        self.set_text_color(*_SUBTEXT)
        self.cell(0, 5, caption, ln=True, align="C")
        try:
            x = (210 - w) / 2
            self.image(str(path), x=x, w=w)
        except Exception as e:
            logger.warning("Could not embed image %s: %s", path, e)
        self.ln(2)


# ── Cover page ─────────────────────────────────────────────────────────────

def _cover_page(pdf: BatteryReport, stats: dict, cfg: dict):
    pdf.add_page()
    pdf._fill_bg()

    # Accent bar
    pdf.set_fill_color(*_ACCENT)
    pdf.rect(0, 0, 8, 297, "F")

    pdf.ln(40)
    project = cfg.get("reporting", {}).get("project_name", "Battery Test Campaign")
    pdf.ln(50)

    pdf.set_font(pdf.font_family_main, "B", 24)
    pdf.set_text_color(*_ACCENT)
    pdf.cell(0, 14, project, ln=True, align="C")

    pdf.set_font(pdf.font_family_main, "", 12)
    pdf.set_text_color(*_SUBTEXT)
    pdf.cell(0, 8, "Battery Test Campaign Report", ln=True, align="C")
    pdf.ln(8)

    # Date / author
    author = cfg.get("reporting", {}).get("author", "Test Department")
    pdf.set_font(pdf.font_family_main, "", 9)
    pdf.set_text_color(*_SUBTEXT)
    now = datetime.now().strftime("%Y-%m-%d  %H:%M")
    pdf.cell(0, 6, f"Generated: {now}  |  {author}", ln=True, align="C")
    pdf.ln(20)

    # Quick stats panel
    pdf.set_fill_color(*_SURFACE)
    pdf.set_draw_color(*_BORDER)
    pdf.set_line_width(0.3)
    pdf.rect(40, pdf.get_y(), 130, 70, "FD")
    pdf.set_xy(40, pdf.get_y() + 6)

    def _stat_line(label, val, color=None):
        pdf.set_x(50)
        pdf.set_font(pdf.font_family_main, "", 9)
        pdf.set_text_color(*_SUBTEXT)
        pdf.cell(70, 7, label)
        pdf.set_font(pdf.font_family_main, "B", 9)
        pdf.set_text_color(*(color or _TEXT))
        pdf.cell(0, 7, str(val), ln=True)

    _stat_line("Total Cycles",         stats.get("total_cycles", '-'))
    _stat_line("Test Duration",        f"{stats.get('test_duration_h', '-')} h")
    _stat_line("First Cycle Capacity", f"{stats.get('first_cycle_capacity_ah', '-')} Ah")
    _stat_line("Last Cycle Capacity",  f"{stats.get('last_cycle_capacity_ah', '-')} Ah")
    _stat_line("Final Retention",
               f"{stats.get('final_retention_pct', '-')} %",
               color=_OK if (stats.get("final_retention_pct") or 0) >= 80 else _CRITICAL)
    _stat_line("Avg Coulombic Eff.",   f"{stats.get('avg_coulombic_efficiency_pct', '-')} %")
    _stat_line("Total Energy Disch.",  f"{stats.get('total_energy_discharged_wh', '-')} Wh")
    _stat_line("Max Temperature",      f"{stats.get('max_temperature_c', '-')} °C")


# ── Anomaly section ────────────────────────────────────────────────────────

def _anomaly_section(pdf: BatteryReport, anomalies: list[dict]):
    pdf._section_title("Anomaly Log")
    if not anomalies:
        pdf._body_text("No anomalies detected during this test campaign.")
        return

    cols = [("Severity", 28), ("Type", 52), ("Cycle", 18), ("Detail", 72)]
    pdf._table_header(cols)

    for i, a in enumerate(anomalies):
        sev   = a.get("severity", "").upper()
        color = _SEVERITY_COLOR.get(a.get("severity", ""), _TEXT)
        vals  = [
            sev,
            a.get("type", "").replace("_", " ").title(),
            str(a.get("cycle", '-')),
            textwrap.shorten(a.get("message", ""), width=55, placeholder="…"),
        ]
        pdf._table_row(vals, cols, even=(i % 2 == 0), color=color)


# ── Cycle summary table ────────────────────────────────────────────────────

def _cycle_table_section(pdf: BatteryReport, cycle_summary):
    pdf._section_title("Cycle Summary Table")
    if cycle_summary.empty:
        pdf._body_text("No cycle data available.")
        return

    cols = [
        ("Cycle", 16), ("Dch Cap (Ah)", 28), ("Chg Cap (Ah)", 28),
        ("CE (%)", 20), ("Ret. (%)", 20), ("Max T (°C)", 22), ("Dch E (Wh)", 24),
    ]
    pdf._table_header(cols)

    for i, (idx, row) in enumerate(cycle_summary.iterrows()):
        def _f(val, decimals=3):
            return f"{val:.{decimals}f}" if not isinstance(val, float) or not \
                   __import__("math").isnan(val) else '-'

        ret = row.get("capacity_retention_pct", float("nan"))
        ret_color = _OK if ret >= 80 else (_WARN if ret >= 70 else _CRITICAL) \
                    if not __import__("math").isnan(ret) else _TEXT

        vals = [
            str(int(idx)),
            _f(row.get("discharge_capacity_ah", float("nan"))),
            _f(row.get("charge_capacity_ah", float("nan"))),
            _f(row.get("coulombic_efficiency_pct", float("nan")), 2),
            _f(ret, 1),
            _f(row.get("max_temperature_c", float("nan")), 1),
            _f(row.get("discharge_energy_wh", float("nan")), 3),
        ]
        pdf._table_row(vals, cols, even=(i % 2 == 0))
        # Page break guard
        if pdf.get_y() > 265:
            pdf.add_page()
            pdf._fill_bg()
            pdf._table_header(cols)


# ── Figure pages ───────────────────────────────────────────────────────────

def _figures_section(pdf: BatteryReport, png_paths: dict[str, Path]):
    pdf._section_title("Test Figures")

    figure_meta = [
        ("01_raw_profile",   "Figure 1 - Raw Voltage / Current / Temperature Profile"),
        ("02_vq_curves",     "Figure 2 - Charge & Discharge V-Q Curves"),
        ("03_capacity_fade", "Figure 3 - Capacity Fade & Coulombic Efficiency"),
        ("04_dcir",          "Figure 4 - DC Internal Resistance (DCIR)"),
        ("05_dqdv",          "Figure 5 - Differential Capacity (dQ/dV)"),
    ]

    for key, caption in figure_meta:
        path = png_paths.get(key)
        if pdf.get_y() > 190:  # Safer threshold to avoid cutting off figures
            pdf.add_page()
            pdf._fill_bg()
        pdf._insert_image(path, caption)


# ── Public entry point ─────────────────────────────────────────────────────

def generate(metrics: BatteryMetrics,
             png_paths: dict[str, Path],
             cfg: dict,
             output_path: str | Path) -> Path:
    """
    Render the full PDF report.

    Parameters
    ----------
    metrics     : BatteryMetrics from analysis.run()
    png_paths   : Dict of figure name → PNG Path (from visualization.save_all)
    cfg         : Config dict (from config.yaml)
    output_path : Where to write the PDF

    Returns
    -------
    Path to the generated PDF
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pdf = BatteryReport(cfg)

    # Page 1 - Cover
    _cover_page(pdf, metrics.summary_stats, cfg)

    # Page 2 - Anomalies
    pdf.add_page()
    pdf._fill_bg()
    _anomaly_section(pdf, metrics.anomalies)

    # Page 3+ - Cycle table
    pdf.add_page()
    pdf._fill_bg()
    _cycle_table_section(pdf, metrics.cycle_summary)

    # Figures
    if png_paths:
        pdf.add_page()
        pdf._fill_bg()
        _figures_section(pdf, png_paths)

    pdf.output(str(output_path))
    logger.info("PDF report saved → %s", output_path)
    return output_path
