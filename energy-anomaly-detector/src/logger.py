"""Logging setup shared by the CLI, the Streamlit app and the tests."""

from __future__ import annotations

import logging
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(log_file: str | None = None, level: str = "INFO") -> logging.Logger:
    """Configure the root ``energy`` logger once (safe to call repeatedly).

    Args:
        log_file: Optional path of a log file. Parent folders are created.
        level: Logging level name, e.g. ``"INFO"`` or ``"DEBUG"``.

    Returns:
        The configured ``energy`` logger.
    """
    logger = logging.getLogger("energy")
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False

    if not any(getattr(h, "_energy_console", False) for h in logger.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FORMAT))
        console._energy_console = True  # type: ignore[attr-defined]
        logger.addHandler(console)

    if log_file and not any(getattr(h, "_energy_file", False) for h in logger.handlers):
        try:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(logging.Formatter(_FORMAT))
            file_handler._energy_file = True  # type: ignore[attr-defined]
            logger.addHandler(file_handler)
        except OSError as exc:  # read-only file system, bad path, ...
            logger.warning("Could not create log file %s: %s", log_file, exc)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the project logger (``energy.<name>``)."""
    return logging.getLogger(f"energy.{name}")
