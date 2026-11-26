"""Versioned example configurations for problems, solvers, and exploration."""

from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent


def config_path(name):
    """Locate a bundled example independent of the caller's working directory."""
    return DIRECTORY / name
