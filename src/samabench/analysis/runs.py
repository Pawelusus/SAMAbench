"""Reads the folders of runs."""

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from samabench.analysis.setups import Component, Setup, problem_of, setup_of
from samabench.config.loader import load_config
from samabench.core.arrays import FloatVector, read_only
from samabench.core.constants import ObjectiveDirection
from samabench.core.run_writer import SurrogateSeconds
from samabench.errors import ComparisonError, SAMAbenchError
from samabench.output.writers import EVALUATIONS_FILE

CONFIG_FILE = "resolved-config.json"
HOW_IT_RAN_FILE = "how-it-ran.json"
# The packages whose version can change the results of a run.
_PACKAGES = (
    "samabench",
    "numpy",
    "scipy",
    "scikit-learn",
    "torch",
    "tabicl",
    "tabpfn",
    "coco-experiment",
    "beamz",
    "jax",
)


@dataclass(frozen=True, slots=True, eq=False)
class Run:
    """A finished run.

    Args:
        folder: The folder with its files.
        problem: The problem and its search space.
        setup: Everything the run chose about the algorithm.
        seed: The seed of the run.
        budget: The most objective evaluations it was allowed to make.
        direction: Whether the best objective value is the lowest or the highest.
        objectives: The objective value of every evaluation, in order.
        started: When the run started.
        versions: The versions of the software that can change the results, by name. What
            was not installed or is not known is left out.
        uncommitted_changes: Whether the code of SAMAbench had changes that are in no
            commit.
        evaluation_seconds: How long all evaluations took together, or ``None`` if the
            run is older than this information.
        surrogate_seconds: How long the surrogate worked, or ``None`` without a surrogate.
        conditions: What these times depend on, by name: the processor, the device of the
            surrogate, the number of runs at once and the threads of each run.
        repeated_in: Other folders that hold the same run with the same evaluations, or
            only the first ones of them.
        differs_in: Other folders that hold the same run with different evaluations.
    """

    folder: Path
    problem: Component
    setup: Setup
    seed: int
    budget: int
    direction: ObjectiveDirection
    objectives: FloatVector
    started: datetime
    versions: Mapping[str, str]
    uncommitted_changes: bool
    evaluation_seconds: float | None
    surrogate_seconds: SurrogateSeconds | None
    conditions: Mapping[str, str | int]
    repeated_in: tuple[Path, ...] = ()
    differs_in: tuple[Path, ...] = ()

    @property
    def best_objectives(self) -> FloatVector:
        """The best objective value found so far, after every evaluation."""
        if self.direction is ObjectiveDirection.MINIMIZE:
            return np.minimum.accumulate(self.objectives)
        return np.maximum.accumulate(self.objectives)


@dataclass(frozen=True, slots=True, eq=False)
class UnusableRun:
    """A run without a result, or with damaged files.

    Args:
        folder: The folder with its files.
        reason: Why it cannot be used.
        problem: The problem and its search space. This and the fields below are
            ``None`` if the files do not say it.
        setup: Everything the run chose about the algorithm.
        seed: The seed of the run.
    """

    folder: Path
    reason: str
    problem: Component | None = None
    setup: Setup | None = None
    seed: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class FoundRuns:
    """The runs in one or more folders.

    Args:
        runs: The finished runs. Each combination of a problem, a setup and a seed is
            there only once.
        unusable: The folders of all other runs.
        filters: The filters that chose these runs.
    """

    runs: tuple[Run, ...]
    unusable: tuple[UnusableRun, ...]
    filters: tuple[str, ...] = ()

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know about runs that were found more than once, one text for each."""
        notes = []
        if repeated := sum(bool(run.repeated_in) for run in self.runs):
            notes.append(f"Runs found more than once, but counted once: {repeated}")
        for run in self.runs:
            if run.differs_in:
                others = ", ".join(map(str, run.differs_in))
                notes.append(
                    f"WARNING: {run.folder} holds the same run as {others}, but with "
                    "different evaluations. Only the first one counts, because it is the "
                    "newest."
                )
        return tuple(notes)


def read_runs(*folders: str | Path) -> FoundRuns:
    """Read all runs in some folders. No file is changed.

    Two folders hold the same run if the problem, the setup and the seed are equal. Such a
    run counts once. If one folder has only the first evaluations of the other, the longer
    one counts. If the evaluations differ, the one that started last counts.

    Args:
        *folders: Folders of runs, or folders that contain them at any depth.

    Returns:
        The finished runs, and those that cannot be used, with the reason.

    Raises:
        ComparisonError: If one of the folders contains no run.
    """
    found: dict[Path, Path] = {}
    for place in folders:
        inside = list(_run_folders(place))
        if not inside:
            raise ComparisonError(f"there are no runs in {place}")
        for folder in inside:
            # A folder that is reached in two ways is still one folder.
            found.setdefault(folder.resolve(), folder)
    results = [_read_run(folder) for folder in found.values()]
    return FoundRuns(
        _count_once(run for run in results if isinstance(run, Run)),
        tuple(run for run in results if isinstance(run, UnusableRun)),
    )


def _run_folders(place: str | Path) -> Iterator[Path]:
    """Find the folders that belong to a run, in alphabetical order.

    Args:
        place: Where to search. It does not have to exist.
    """
    for folder, subfolders, files in os.walk(place):
        subfolders.sort()
        if CONFIG_FILE in files or HOW_IT_RAN_FILE in files:
            yield Path(folder)


def _read_run(folder: Path) -> Run | UnusableRun:
    """Read one run.

    Args:
        folder: The folder of the run.
    """
    if not (folder / CONFIG_FILE).exists():
        return UnusableRun(folder, "ended before it began")
    unfinished = _why_unfinished(folder)
    try:
        with _reading(folder / CONFIG_FILE) as file:
            config = load_config(file)
        with _reading(folder / "provenance.json") as file:
            provenance = json.loads(file.read_text(encoding="utf-8"))
            started = datetime.fromisoformat(provenance["experiment"]["started_utc"])
            model = provenance["surrogate"]
            setup = setup_of(config, None if model is None else model["model_id"])
            versions = _versions(provenance)
            uncommitted = bool(
                provenance["experiment"]["source"]["uncommitted_changes"]
            )
            conditions = _conditions(folder, provenance)
    except _DamagedFileError as error:
        return UnusableRun(folder, unfinished or str(error))
    problem, seed = problem_of(config), config.experiment.seed
    if unfinished:
        return UnusableRun(folder, unfinished, problem, setup, seed)
    try:
        results = _read_results(folder)
    except _DamagedFileError as error:
        return UnusableRun(folder, str(error), problem, setup, seed)
    return Run(
        folder=folder,
        problem=problem,
        setup=setup,
        seed=seed,
        budget=config.experiment.evaluation_budget,
        started=started,
        versions=versions,
        uncommitted_changes=uncommitted,
        conditions=conditions,
        **results,
    )


def _versions(provenance: Mapping[str, Any]) -> dict[str, str]:
    """Collect the versions of the software that can change the results of a run.

    Args:
        provenance: The content of ``provenance.json``.

    Returns:
        The versions by name: the packages, the commit of SAMAbench, and the file with the
        weights of the surrogate, whose version is the beginning of its hash.
    """
    packages = provenance["software"]["packages"]
    versions = {name: packages[name] for name in _PACKAGES if name in packages}
    if commit := provenance["experiment"]["source"]["git_commit"]:
        versions["samabench commit"] = commit[:7]
    model = provenance["surrogate"]
    # Without weights, the revision is the version of a package, which is there already.
    if model and model["revision"] != packages.get(model["backend"]):
        versions[model["model_id"]] = model["revision"][:7]
    return versions


def _conditions(folder: Path, provenance: Mapping[str, Any]) -> dict[str, str | int]:
    """Collect what the times of a run depend on, apart from its setup.

    Args:
        folder: The folder of the run.
        provenance: The content of ``provenance.json``.

    Returns:
        The conditions by name. Only ``samabench run --output`` saves the runs at once and
        the threads, so they are ``unknown`` for any other run.
    """
    how = {}
    if (folder / HOW_IT_RAN_FILE).exists():
        with _reading(folder / HOW_IT_RAN_FILE) as file:
            how = json.loads(file.read_text(encoding="utf-8"))
    conditions = {"processor": provenance["hardware"]["cpu_model"] or "unknown"}
    if model := provenance["surrogate"]:
        conditions["device"] = model["device"]
    conditions["runs at once"] = how.get("runs_at_once", "unknown")
    conditions["threads"] = how.get("threads", "unknown")
    return conditions


def _why_unfinished(folder: Path) -> str | None:
    """Say why a run has no result.

    Args:
        folder: The folder of the run.

    Returns:
        The reason, or ``None`` if the run is finished.
    """
    if (folder / "final.json").exists():
        return None
    if not (folder / "failed.json").exists():
        return "unfinished"
    try:
        with _reading(folder / "failed.json") as file:
            message = json.loads(file.read_text(encoding="utf-8"))["message"]
    except _DamagedFileError as error:
        message = error
    return f"failed: {message}"


def _read_results(folder: Path) -> dict[str, Any]:
    """Read what a finished run found, and how long it took.

    Args:
        folder: The folder of the run.

    Returns:
        The fields ``direction``, ``objectives``, ``evaluation_seconds`` and
        ``surrogate_seconds`` of a ``Run``.
    """
    with _reading(folder / "final.json") as file:
        final: Any = json.loads(file.read_text(encoding="utf-8"))
        direction = ObjectiveDirection(final["experiment"]["objective_direction"])
        seconds = final["surrogate_seconds"]
        surrogate_seconds = None if seconds is None else SurrogateSeconds(**seconds)
        expected = final["progress"]["objective_evaluations"]
    with _reading(folder / EVALUATIONS_FILE) as file:
        lines = file.read_text(encoding="utf-8").splitlines()
        values = [json.loads(line)["objective"] for line in lines]
        if len(values) != expected:
            raise ValueError(f"{len(values)} evaluations instead of {expected}")
        objectives = read_only(np.array(values, dtype=np.float64))
    return {
        "direction": direction,
        "objectives": objectives,
        "evaluation_seconds": final.get("evaluation_seconds"),
        "surrogate_seconds": surrogate_seconds,
    }


def _count_once(runs: Iterable[Run]) -> tuple[Run, ...]:
    """Keep one folder for every run.

    Args:
        runs: The finished runs, in which the same run can occur more than once.
    """
    same: dict[tuple[Component, Setup, int], list[Run]] = {}
    for run in runs:
        same.setdefault((run.problem, run.setup, run.seed), []).append(run)
    return tuple(
        copies[0] if len(copies) == 1 else _choose(copies) for copies in same.values()
    )


def _choose(copies: Iterable[Run]) -> Run:
    """Choose the folder that counts for a run.

    Args:
        copies: The same run from several folders.

    Returns:
        The one that counts. It names the other folders.
    """
    different: list[tuple[Run, str, list[Path]]] = []
    for run in sorted(copies, key=lambda copy: len(copy.objectives), reverse=True):
        text = (run.folder / EVALUATIONS_FILE).read_text(encoding="utf-8")
        for _, longer, repeated_in in different:
            if longer.startswith(text):
                repeated_in.append(run.folder)
                break
        else:
            different.append((run, text, []))
    newest, _, repeated_in = max(different, key=lambda entry: entry[0].started)
    differs_in = [
        folder
        for run, _, others in different
        if run is not newest
        for folder in (run.folder, *others)
    ]
    return replace(newest, repeated_in=tuple(repeated_in), differs_in=tuple(differs_in))


class _DamagedFileError(Exception):
    """A file of a run is missing or has the wrong content."""


@contextmanager
def _reading(file: Path) -> Iterator[Path]:
    """Report any error in the ``with`` block as a ``_DamagedFileError`` that names the file.

    Args:
        file: The file that the block reads.

    Yields:
        The same file.
    """
    try:
        yield file
    except (OSError, ValueError, KeyError, TypeError, SAMAbenchError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        raise _DamagedFileError(f"{file.name} cannot be used ({reason})") from exc
