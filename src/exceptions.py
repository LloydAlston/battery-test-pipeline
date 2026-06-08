"""
exceptions.py
-------------
Custom exception hierarchy for the Battery Test Pipeline.
Using domain-specific errors helps distinguish between data quality issues,
parsing failures, and safety violations.
"""

class BatteryPipelineError(Exception):
    """Base class for all pipeline exceptions."""
    pass

class ParserError(BatteryPipelineError):
    """Raised when a file cannot be parsed or format is unrecognized."""
    pass

class AnalysisError(BatteryPipelineError):
    """Raised when metrics calculations fail due to insufficient or corrupt data."""
    pass

class SafetyViolation(BatteryPipelineError):
    """Raised when critical safety thresholds (e.g. thermal runaway) are breached."""
    pass

class ConfigurationError(BatteryPipelineError):
    """Raised when config.yaml is missing or contains invalid parameters."""
    pass
