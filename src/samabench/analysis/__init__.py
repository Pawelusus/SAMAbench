"""Reads the results of runs. Nothing in here starts a run or changes its files."""

from samabench.analysis.comparison import Comparison, compare
from samabench.analysis.filters import filter_runs
from samabench.analysis.plots import plot
from samabench.analysis.runs import FoundRuns, Run, UnusableRun, read_runs
from samabench.analysis.setups import Component, Setup

__all__ = [
    "Comparison",
    "Component",
    "FoundRuns",
    "Run",
    "Setup",
    "UnusableRun",
    "compare",
    "filter_runs",
    "plot",
    "read_runs",
]
