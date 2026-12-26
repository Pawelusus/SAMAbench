"""Runs the experiment that a config file describes."""

from pathlib import Path

from samabench.config.loader import load_config
from samabench.runner.build import build_components
from samabench.runner.experiment import Runner, RunSummary


def run_from_config(path: Path) -> RunSummary:
    """Run the experiment that a config file describes.

    Args:
        path: The JSON config file.

    Raises:
        SAMAbenchError: If the config is invalid or the run fails.
    """
    config = load_config(path)
    return Runner(config, build_components(config)).run()
