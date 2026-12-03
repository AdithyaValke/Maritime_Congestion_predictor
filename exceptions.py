"""Application-specific exceptions for the port congestion predictor."""


class ScrapingError(RuntimeError):
    """Raised when a port page cannot be fetched or parsed."""


class DataValidationError(ValueError):
    """Raised when vessel or terminal data is invalid."""


class StorageError(RuntimeError):
    """Raised when snapshot data cannot be read or written."""
