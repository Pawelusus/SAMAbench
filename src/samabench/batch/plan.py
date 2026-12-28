"""Decides which runs belong to a batch, and which of them are left to do."""

import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path
from typing import Any

from samabench.config.loader import load_config
from samabench.config.model import AppConfig
from samabench.errors import ConfigurationError, IssueCode, SAMAbenchError
from samabench.runner.build import build_components
from samabench.runner.preflight import check_components

LOCK_FILE = ".lock"
_MISSING = object()


@dataclass(frozen=True, slots=True)
class PlannedRun:
    """One run of a batch.

    Args:
        source: The config file it comes from.
        folder: The output folder of this run alone.
        config: The content of the config file, with the seed and the output folder of
            this run.
        resolved_config: What the run will save as its resolved config.
    """

    source: Path
    folder: Path
    config: Mapping[str, Any]
    resolved_config: Mapping[str, Any]


def find_configs(places: str | Path | Iterable[str | Path]) -> list[Path]:
    """List the config files that are meant.

    Args:
        places: Config files, and folders with config files directly in them.

    Returns:
        The files in the order given, those of a folder by name. No file is listed twice.

    Raises:
        ConfigurationError: If there are none, or a folder has none.
    """
    files: list[Path] = []
    for place in [places] if isinstance(places, str | Path) else places:
        path = Path(place)
        found = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not found:
            raise _invalid(f"the folder {path} has no .json files directly in it")
        files += found
    if not files:
        raise _invalid("no configs were given")
    return list(dict.fromkeys(files))


def plan_runs(
    configs: str | Path | Iterable[str | Path],
    seeds: Iterable[int] | None,
    output: Path,
    only: str,
) -> list[PlannedRun]:
    """Find and check every run of a batch. Nothing is written.

    Args:
        configs: Config files, and folders with config files directly in them.
        seeds: The seeds to run every config with, or ``None`` to run each config once
            with the seed written in it.
        output: The folder for the folders of all runs.
        only: Text that the name of an experiment must contain.

    Returns:
        The runs in the order in which they should start: all configs with the first
        seed, then all with the second one, and so on.

    Raises:
        SAMAbenchError: If a config is invalid, two runs would share a folder, or
            nothing is left to run.
    """
    chosen = []
    for file in find_configs(configs):
        with _named(file):
            config = load_config(file)
        if only in config.experiment.name:
            chosen.append((file, config))
    if not chosen:
        raise _invalid(f"no experiment has {only!r} in its name")
    if seeds is None:
        planned = [(config.experiment.seed, file, config) for file, config in chosen]
        planned.sort(key=itemgetter(0))
    else:
        planned = [
            (s, file, config) for s in dict.fromkeys(seeds) for file, config in chosen
        ]
    if not planned:
        raise ConfigurationError(IssueCode.INVALID_SEED, "no seeds were given")
    runs: dict[Path, PlannedRun] = {}
    for seed, file, config in planned:
        with _named(file):
            run = _plan_run(file, config, seed, output)
        if run.folder in runs:
            raise _invalid(
                f"{runs[run.folder].source} and {file} have the same experiment.name and "
                f"seed, so both would write to {run.folder}; change one of the names"
            )
        runs[run.folder] = run
    return list(runs.values())


def split_finished(
    runs: Iterable[PlannedRun],
) -> tuple[list[PlannedRun], list[PlannedRun]]:
    """Tell the runs that are finished from those that are left to do.

    Args:
        runs: The runs of a batch.

    Returns:
        The finished runs, and all others.

    Raises:
        ConfigurationError: If a run was finished with other settings than those it
            would run with now.
    """
    finished, left = [], []
    for run in runs:
        if (run.folder / "final.json").exists():
            _check_same_settings(run)
            finished.append(run)
        else:
            left.append(run)
    return finished, left


def _plan_run(file: Path, config: AppConfig, seed: int, output: Path) -> PlannedRun:
    """Check one run in the same way as before a single run.

    Args:
        file: The config file.
        config: Its content.
        seed: The seed of this run.
        output: The folder for the folders of all runs.
    """
    name = config.experiment.name
    # ``Path.name`` is the last part of a path, so it differs if there are several.
    if name in ("..", LOCK_FILE) or "\0" in name or Path(name).name != name:
        raise _invalid(f"experiment.name {name!r} cannot be the name of a folder")
    folder = output / name / f"seed-{seed}"
    data = config.model_dump(mode="json")
    data["experiment"] |= {"seed": seed, "output_dir": str(folder)}
    checked = load_config(data)
    parts = build_components(checked)
    check_components(checked, parts)
    # As it will be read from the file, where for example every tuple is a list.
    resolved = json.loads(json.dumps(parts.resolved_config))
    return PlannedRun(file, folder, data, resolved)


def _check_same_settings(run: PlannedRun) -> None:
    """Refuse a finished run that had other settings.

    Args:
        run: The run as it would start now.

    Raises:
        ConfigurationError: If a setting differs, or the saved ones cannot be read.
    """
    code = IssueCode.INVALID_OUTPUT_CONFIGURATION
    advice = "choose another output folder"
    try:
        text = (run.folder / "resolved-config.json").read_text(encoding="utf-8")
        saved = json.loads(text)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(
            code,
            f"the finished run in {run.folder} has no readable resolved-config.json "
            f"({exc}); {advice}",
        ) from exc
    differences = "; ".join(_differences(saved, run.resolved_config))
    if differences:
        raise ConfigurationError(
            code,
            f"{run.folder} holds a finished run with other settings than {run.source}: "
            f"{differences}; {advice}",
        )


def _differences(saved: object, now: object, place: str = "") -> Iterator[str]:
    """Describe every setting that has changed since a run was finished.

    Args:
        saved: The setting of the finished run, or a whole section of settings.
        now: The same one in the config.
        place: Where it is in the config, such as ``problem.parameters``.
    """
    # The folder may have been moved, or named from another directory.
    if saved == now or place == "experiment.output_dir":
        return
    if isinstance(saved, Mapping) and isinstance(now, Mapping):
        for key in sorted(saved.keys() | now.keys()):
            yield from _differences(
                saved.get(key, _MISSING),
                now.get(key, _MISSING),
                f"{place}.{key}" if place else key,
            )
        return
    old, new = (
        "missing" if value is _MISSING else json.dumps(value) for value in (saved, now)
    )
    yield f"{place} is {old} in the finished run and {new} in the config"


@contextmanager
def _named(file: Path) -> Iterator[None]:
    """Name the config file in every error of the ``with`` block.

    Args:
        file: The config file that the block works with.
    """
    try:
        yield
    except SAMAbenchError as error:
        raise type(error)(error.code, f"{file}: {error}") from error


def _invalid(message: str) -> ConfigurationError:
    """Build the error for configs that cannot run together.

    Args:
        message: What is wrong with them.
    """
    return ConfigurationError(IssueCode.INVALID_CONFIGURATION, message)
