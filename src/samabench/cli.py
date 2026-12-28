"""Command-line entry point."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from samabench.api import run_experiment
from samabench.errors import SAMAbenchError


def main() -> int:
    """Carry out one command, such as ``samabench run config.json``.

    Returns:
        The exit code 0. A failure ends the program with exit code 2 instead.
    """
    parser = argparse.ArgumentParser(description="Benchmark surrogate-assisted search")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)
    _add_run(commands)
    args = parser.parse_args()
    try:
        exit_code: int = args.command(args)
        return exit_code
    except SAMAbenchError as exc:
        lines = [f"{exc.code.value}: {exc}", *getattr(exc, "__notes__", [])]
        parser.exit(2, "\n".join(lines) + "\n")


def _add_run(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command ``run``.

    Args:
        commands: The commands of the program.
    """
    parser = commands.add_parser("run", help="run an experiment")
    parser.add_argument("config", type=Path, metavar="CONFIG", help="a config file")
    parser.set_defaults(command=_run)


def _run(args: argparse.Namespace) -> int:
    """Run one experiment and print its summary as JSON.

    Args:
        args: The arguments of the command.

    Returns:
        The exit code.
    """
    print(json.dumps(asdict(run_experiment(args.config)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
