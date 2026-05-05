"""
Battery Test Pipeline
=====================
Automated ingestion, analysis, visualization, and reporting
for lithium-ion battery test campaigns.

Modules
-------
parser       : Ingest CSV / HDF5 from common battery cyclers
analysis     : Compute capacity, DCIR, CE, dQ/dV, anomaly flags
visualization: Interactive Plotly + static Matplotlib plots
reporter     : Auto-generate PDF test reports
watcher      : File-system watcher that triggers the pipeline
"""

__version__ = "1.0.0"
__author__ = "Battery Test Pipeline"
