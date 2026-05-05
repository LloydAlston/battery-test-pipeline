from setuptools import setup, find_packages

setup(
    name="battery-test-pipeline",
    version="1.0.0",
    description="Automated Li-ion Battery Test Data Processing Pipeline",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "plotly>=5.15.0",
        "scipy>=1.11.0",
        "fpdf2>=2.7.0",
        "watchdog>=3.0.0",
        "PyYAML>=6.0",
        "h5py>=3.9.0",
        "openpyxl>=3.1.0",
        "kaleido>=0.2.1",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov"],
    },
    entry_points={
        "console_scripts": [
            "battery-pipeline=main:main",
        ],
    },
)
