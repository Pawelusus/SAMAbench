"""Runs experiments from Python."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from samabench.config.loader import load_config
from samabench.runner.build import build_components
from samabench.runner.experiment import Runner, RunSummary

__all__ = ["RunSummary", "run_experiment"]


def run_experiment(config: Mapping[str, Any] | str | Path) -> RunSummary:
    """Run one experiment and write its output files.

    Args:
        config: The path of a config file, or its content as a dictionary.

    Returns:
        What the run found and where its files are.

    Raises:
        SAMAbenchError: If the config is invalid or the run fails. Its ``code`` names
            the kind of the failure.
    """
    conf = load_config(config)
    return Runner(conf, build_components(conf)).run()
