# Battery Test Pipeline

> Automated processing, analysis, and PDF reporting for Li-ion battery test campaigns.

Provides engineers with a streamlined workflow for transforming raw cycler data into structured CSVs and professional PDF reports.

---

## Features

| Capability | Detail |
|---|---|
| **Support for multiple formats** | Generic CSV, Neware, BioLogic MPT, Arbin, HDF5/H5, Excel |
| **Battery metrics** | Capacity, CE, capacity retention, DCIR, energy throughput |
| **dQ/dV analysis** | Differential capacity with Savitzky-Golay smoothing |
| **Anomaly detection** | Overvoltage, undervoltage, thermal events, capacity fade, CE drop |
| **Interactive figures** | Plotly HTML (pan/zoom) + static PNG exports |
| **PDF report** | Auto-generated, dark-themed, embeds all figures + anomaly log |
| **Folder watcher** | Drop a file → report appears automatically |
| **CLI** | `run`, `batch`, `demo`, `generate`, `watch` commands |
| **Test suite** | 25+ unit tests with pytest |

---

## Quickstart

```bash
# 1. Clone & install
git clone https://github.com/your-username/battery-test-pipeline.git
cd battery-test-pipeline
pip install -r requirements.txt

# 2. Run the demo (generates synthetic data + full pipeline)
python main.py demo

# 3. Open your report
open reports/demo_test/demo_test_report.pdf
```

---

## Installation

**Requirements:** Python ≥ 3.10

```bash
pip install -r requirements.txt

# Or install as a package
pip install -e ".[dev]"
```

---

## Usage

### Process a single test file
```bash
python main.py run data/raw/my_test.csv
```

### Batch-process a folder
```bash
python main.py batch data/raw/
```

### Generate synthetic data
```bash
# 50-cycle dataset with a thermal anomaly at cycle 30
python main.py generate --cycles 50 --anomaly --output data/raw/my_sim.csv
```

### Auto-watch folder (drop file → auto-report)
```bash
python main.py watch
# Then copy any test file to data/raw/
```

### Run tests
```bash
pytest tests/ -v
pytest tests/ -v --cov=src --cov-report=html
```

---


## Configuration

Edit `config.yaml` to match your cell chemistry and test setup:

```yaml
battery:
  nominal_capacity_ah: 5.0
  min_voltage_v: 2.5
  max_voltage_v: 4.2
  max_temperature_c: 60.0

analysis:
  capacity_fade_threshold: 0.80   # flag if < 80% retention
  coulombic_efficiency_min: 0.98  # flag if CE < 98%

reporting:
  project_name: "Battery Test Campaign"
```

---

## Supported File Formats

| Format | Extension | Auto-detected |
|---|---|---|
| Generic CSV | `.csv`, `.txt` | Yes |
| Neware | `.csv` | Yes |
| BioLogic MPT | `.mpt`, `.txt` | Yes |
| Arbin | `.csv` | Yes |
| HDF5 | `.hdf5`, `.h5` | Yes |
| Excel | `.xlsx`, `.xls` | Yes |

**Column auto-mapping** — the parser recognises common column name variations across cycler software:

| Standard name | Recognised aliases |
|---|---|
| `time_s` | `Time(s)`, `Test_Time(s)`, `t(s)`, … |
| `voltage_v` | `Voltage(V)`, `Ecell/V`, `V(V)`, … |
| `current_a` | `Current(A)`, `I(A)`, `<I>/mA` (auto-converted), … |
| `temperature_c` | `Temperature(°C)`, `Aux_Temperature_1(C)`, … |

---

## Output

### Report PDF
- Cover page with headline metrics
- Anomaly log with severity classification
- Per-cycle summary table with colour-coded retention
- All 5 figures embedded

### Figures
1. **Raw Profile** — Voltage / Current / Temperature vs time
2. **V–Q Curves** — Charge & discharge voltage vs capacity per cycle
3. **Capacity Fade** — Capacity & Coulombic efficiency vs cycle number
4. **DCIR** — Internal resistance evolution
5. **dQ/dV** — Differential capacity, cycle 1 vs last cycle

---

## Python API

```python
import yaml
from src import parser, analysis, visualization, reporter

# Load config
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# Parse
df = parser.load("data/raw/my_test.csv")

# Analyse
metrics = analysis.run(df, cfg)
print(metrics.summary_stats)
print(metrics.anomalies)

# Visualise
png_paths = visualization.save_all(df, metrics, cfg, "reports/my_test/figures")

# Report
reporter.generate(metrics, png_paths, cfg, "reports/my_test/report.pdf")
```

---


