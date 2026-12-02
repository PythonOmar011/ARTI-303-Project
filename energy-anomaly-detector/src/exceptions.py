"""Project-specific exceptions so callers (and the UI) can show friendly messages."""


class EnergyAnomalyError(Exception):
    """Base class for all errors raised deliberately by this project."""


class ConfigError(EnergyAnomalyError):
    """The configuration file is missing, unreadable or contains invalid values."""


class DataLoadError(EnergyAnomalyError):
    """The input file could not be read or parsed."""


class DataValidationError(EnergyAnomalyError):
    """The data was read but fails one or more validation checks."""


class ModelError(EnergyAnomalyError):
    """The anomaly detector was used incorrectly or could not be trained."""
