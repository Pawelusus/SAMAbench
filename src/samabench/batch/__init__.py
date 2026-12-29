"""Runs many experiments, and calculates what they left out."""

from samabench.batch.execute import BatchResult, run_experiments
from samabench.batch.fitness import FitnessResult, calculate_fitness

__all__ = ["BatchResult", "FitnessResult", "calculate_fitness", "run_experiments"]
