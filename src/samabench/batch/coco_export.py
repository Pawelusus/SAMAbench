"""Writes finished runs on the functions of COCO in COCO's own file format."""

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

from samabench.analysis.results import list_left_out
from samabench.analysis.runs import FoundRuns, Run, UnusableRun
from samabench.analysis.setups import Setup, folder_names
from samabench.analysis.tables import Table, count_text
from samabench.core.arrays import float_matrix
from samabench.errors import (
    ComparisonError,
    ConfigurationError,
    ContractError,
    IssueCode,
    OutputError,
)
from samabench.output.jsonl import read_rows
from samabench.output.writers import EVALUATIONS_FILE
from samabench.registry.builtins import problems

# A larger difference than this, absolute or relative, is more than rounding.
_ROUNDING = 1e-9


@dataclass(frozen=True, slots=True)
class CocoExport:
    """What became of the runs. ``str()`` sums it up as text.

    Args:
        output: The folder that holds the folders of all setups.
        folders: The folder of each setup, with the runs that are in it.
        refused: The folders of the runs with other values than COCO calculates, each with
            the reason.
        notes: What to know about the other runs, one text for each thing: which were left
            out or found more than once, and which setups lack a run that others have.
    """

    output: Path
    folders: tuple[tuple[Path, tuple[Run, ...]], ...]
    refused: tuple[tuple[Path, str], ...]
    notes: tuple[str, ...]

    def __str__(self) -> str:
        """Say what each folder holds, how to go on, and what is missing."""
        number = sum(len(runs) for _, runs in self.folders)
        texts = [f"Exported {count_text(number, 'run')} to {self.output}"]
        if self.folders:
            table = Table(
                "export",
                "Exported runs",
                ("Folder", "Runs", "Functions", "Variables", "Instances"),
                "lrlll",
                tuple(
                    (
                        folder.name,
                        str(len(runs)),
                        *map(
                            ranges_text, zip(*map(function_numbers, runs), strict=True)
                        ),
                    )
                    for folder, runs in self.folders
                ),
            )
            command = f"python -m cocopp --expensive -o PAGES {self.output}/*"
            texts += [str(table), f"Next: {command}"]
        texts += self.notes
        texts += [f"Refused: {folder}\n   {reason}" for folder, reason in self.refused]
        return "\n\n".join(texts)


def export_coco(found: FoundRuns, output: str | Path) -> CocoExport:
    """Write finished runs on ``bbob`` in the format of COCO, which ``cocopp`` reads.

    COCO itself writes the files while it calculates every value again. Runs whose saved
    values differ from that are left out. The files of the runs do not change.

    Args:
        found: The runs, from ``read_runs`` or ``filter_runs``. Those on other problems are
            left out.
        output: Where to write, a folder that is empty or does not exist. Each setup gets a
            folder of its own in it.

    Returns:
        The folders that were written, and what is not in them.

    Raises:
        ComparisonError: If there is no finished run on ``bbob``.
        ComponentError: If the packages of COCO are missing.
        ConfigurationError: If the output folder is not empty.
        OutputError: If a folder cannot be created.
    """
    output = Path(output)
    runs = sorted(
        (run for run in found.runs if run.problem.name == "bbob"),
        key=lambda run: (*function_numbers(run), run.seed),
    )
    if not runs:
        raise ComparisonError("there is no finished run on the problem bbob to export")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ConfigurationError(
            IssueCode.INVALID_OUTPUT_CONFIGURATION,
            f"{output} is not empty; export all runs together to a new folder",
        )
    checked = [(run, _find_wrong_value(run)) for run in runs]
    refused = tuple((run.folder, reason) for run, reason in checked if reason)
    setups: dict[Setup, list[Run]] = {}
    for run, reason in checked:
        if not reason:
            setups.setdefault(run.setup, []).append(run)
    names = folder_names(setups)
    _try_folders(output / name for name in names.values())
    folders = tuple(
        (_write(output, names[setup], chosen), tuple(chosen))
        for setup, chosen in sorted(setups.items(), key=lambda item: names[item[0]])
    )
    notes = [*found.notes, *_list_other_runs(found), *_list_uneven(folders)]
    return CocoExport(output, folders, refused, tuple(notes))


def function_numbers(run: Run) -> tuple[int, int, int]:
    """Tell which function of COCO a run was on.

    Args:
        run: A run on ``bbob``.

    Returns:
        The function, the number of variables and the instance.
    """
    chosen = run.problem.parameters
    return chosen["function"], chosen["dimension"], chosen["instance"]


def _find_wrong_value(run: Run) -> str | None:
    """Compare the values of a run with those that COCO calculates for its candidates.

    Args:
        run: The run.

    Returns:
        What is wrong with the first value that differs, or ``None`` if there is none.
    """
    function, dimension, instance = function_numbers(run)
    chosen = {"function": function, "dimension": dimension, "instance": instance}
    problem = problems.create("bbob", chosen)
    rows = read_rows(run.folder / EVALUATIONS_FILE)
    candidates = [row.get("candidate") for row in rows]
    try:
        # COCO itself accepts candidates of any length.
        matrix = float_matrix(candidates, "the candidates", columns=dimension)
    except ContractError as exc:
        return f"{EVALUATIONS_FILE} cannot be used: {exc}"
    values = problem.evaluate_batch(matrix)
    for number, (saved, value) in enumerate(
        zip(run.objectives, values, strict=True), start=1
    ):
        if not math.isclose(saved, value, rel_tol=_ROUNDING, abs_tol=_ROUNDING):
            return f"evaluation {number} is {saved} in the file, but COCO gives {value}"
    return None


def _try_folders(folders: Iterable[Path]) -> None:
    """Check that folders can be created. COCO ends the whole process if it cannot do it.

    Args:
        folders: The folders. Only those above them exist afterwards.

    Raises:
        OutputError: If one cannot be created.
    """
    for folder in folders:
        try:
            folder.mkdir(parents=True)
            folder.rmdir()
        except OSError as exc:
            raise OutputError(
                IssueCode.OUTPUT_ERROR, f"failed to create {folder}: {exc}"
            ) from exc


def _write(output: Path, name: str, runs: Iterable[Run]) -> Path:
    """Let COCO write the files for the runs of one setup.

    Args:
        output: The folder for the folders of all setups.
        name: The name of the setup. ``cocopp`` shows it.
        runs: The runs. Those on the same function follow each other.

    Returns:
        The folder with the files.
    """
    import cocoex

    # The quotation marks allow spaces in the path.
    options = f'outer_folder: "{output}" result_folder: {name} algorithm_name: {name}'
    former_level = cocoex.log_level("warning")  # COCO would announce every folder
    try:
        observer = cocoex.Observer("bbob", options)
        for run in runs:
            with _open_function(run) as function:
                function.observe_with(observer)
                for row in read_rows(run.folder / EVALUATIONS_FILE):
                    function(row["candidate"])
    finally:
        cocoex.log_level(former_level)
    return Path(observer.result_folder)


@contextmanager
def _open_function(run: Run) -> Iterator[Any]:
    """Open the function of a run in the form that COCO can watch.

    Args:
        run: The run.

    Yields:
        The function. It is closed afterwards, because COCO ends the whole process if it
        has to watch a second one before that.
    """
    import cocoex

    function, dimension, instance = function_numbers(run)
    # Without "instances", the suite has only a few of them. It has to exist as long as its
    # function is used, or the files do not name it.
    suite = cocoex.Suite(
        "bbob",
        f"instances:{instance}",
        f"function_indices:{function} dimensions:{dimension}",
    )
    opened = suite.get_problem_by_function_dimension_instance(
        function, dimension, instance
    )
    try:
        yield opened
    finally:
        opened.free()


def _list_other_runs(found: FoundRuns) -> list[str]:
    """Say which runs are left out because of their problem or because they are unusable.

    Args:
        found: All runs.
    """
    everything: tuple[Run | UnusableRun, ...] = (*found.runs, *found.unusable)
    others = [
        run.problem.name
        for run in everything
        if run.problem is not None and run.problem.name != "bbob"
    ]
    notes = []
    if others:
        names = ", ".join(sorted(set(others)))
        notes.append(
            f"Left out: {count_text(len(others), 'run')} on other problems ({names})"
        )
    unusable = [
        run
        for run in found.unusable
        if run.problem is None or run.problem.name == "bbob"
    ]
    return [*notes, list_left_out(unusable)] if unusable else notes


def _list_uneven(folders: Sequence[tuple[Path, tuple[Run, ...]]]) -> list[str]:
    """Say which setups do not have equally many runs on every instance.

    Args:
        folders: The folder of each setup, with its runs.

    Returns:
        One text with a line for each function of such a setup, or nothing.
    """
    counts = {
        folder.name: Counter(map(function_numbers, runs)) for folder, runs in folders
    }
    used = sorted({numbers for count in counts.values() for numbers in count})
    lines = []
    for name, count in counts.items():
        for (function, dimension), group in groupby(used, key=lambda n: n[:2]):
            runs = {numbers[2]: count[numbers] for numbers in group}
            missing = [instance for instance, number in runs.items() if not number]
            numbers = {number for number in runs.values() if number}
            place = f"f{function} d{dimension}"
            if missing:
                lines.append(
                    f"   {name} has no run on {place}, instance {ranges_text(missing)}"
                )
            if len(numbers) > 1:
                lines.append(
                    f"   {name} has {min(numbers)} to {max(numbers)} runs on each instance "
                    f"of {place}"
                )
    return ["\n".join(["Uneven:", *lines])] if lines else []


def ranges_text(numbers: Iterable[int]) -> str:
    """Write whole numbers as text, such as ``1-5, 31-40``.

    Args:
        numbers: The numbers, in any order. Each one is written only once.
    """
    ranges: list[list[int]] = []
    for number in sorted(set(numbers)):
        if ranges and number == ranges[-1][-1] + 1:
            ranges[-1][1:] = [number]
        else:
            ranges.append([number])
    return ", ".join("-".join(map(str, ends)) for ends in ranges)
