"""A benchmark library for metaheuristic optimizers assisted by surrogate models."""

from importlib.metadata import version

from samabench.api import RunSummary, run_experiment

__all__ = ["RunSummary", "run_experiment"]

__version__ = version("samabench")
