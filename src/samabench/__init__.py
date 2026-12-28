"""A benchmark library for metaheuristic optimizers assisted by surrogate models."""

from importlib.metadata import version

from samabench.api import RunSummary, run_experiment
from samabench.batch import run_experiments

__all__ = ["RunSummary", "run_experiment", "run_experiments"]

__version__ = version("samabench")
