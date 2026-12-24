"""Command-line entry point."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from samabench.app import run_from_config
from samabench.errors import SAMAbenchError


def main() -> int:
    """Run one experiment from a config file and print its summary as JSON.

    Returns:
        The exit code 0. A failure ends the program with exit code 2 instead.
    """
    parser = argparse.ArgumentParser(description="Run a SAMAbench experiment")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(asdict(run_from_config(args.config)), indent=2))
        return 0
    except SAMAbenchError as exc:
        lines = [f"{exc.code.value}: {exc}", *getattr(exc, "__notes__", [])]
        parser.exit(2, "\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
