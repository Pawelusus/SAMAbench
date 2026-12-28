import json
from collections.abc import Callable
from pathlib import Path

import pytest

from samabench.analysis import FoundRuns, UnusableRun, read_runs
from samabench.errors import ComparisonError, IssueCode
from tests.helpers import write_run


def fail(folder: Path) -> None:
    (folder / "final.json").unlink()
    (folder / "failed.json").write_text(json.dumps({"message": "the disk is full"}))


def stop(folder: Path) -> None:
    (folder / "final.json").unlink()


def stop_early(folder: Path) -> None:
    stop(folder)
    (folder / "provenance.json").unlink()


def end_before_it_began(folder: Path) -> None:
    for file in folder.iterdir():
        file.unlink()
    (folder / "how-it-ran.json").write_text("{}")


def cut(name: str) -> Callable[[Path], None]:
    """Damage a file by removing its last characters."""

    def damage(folder: Path) -> None:
        (folder / name).write_text((folder / name).read_text()[:-5])

    return damage


def fail_without_a_message(folder: Path) -> None:
    fail(folder)
    cut("failed.json")(folder)


def lose_a_line(folder: Path) -> None:
    lines = (folder / "evaluations.jsonl").read_text().splitlines(keepends=True)
    (folder / "evaluations.jsonl").write_text("".join(lines[:-1]))


def old_format(folder: Path) -> None:
    (folder / "resolved-config.json").write_text('{"schema_version": 1}')


@pytest.mark.parametrize(
    "change,reason,setup_known",
    [
        (fail, "failed: the disk is full", True),
        (fail_without_a_message, "failed: failed.json cannot be used", True),
        (stop, "unfinished", True),
        (stop_early, "unfinished", False),
        (end_before_it_began, "ended before it began", False),
        (cut("resolved-config.json"), "resolved-config.json cannot be used", False),
        (old_format, "schema_version", False),
        (cut("provenance.json"), "provenance.json cannot be used", False),
        (cut("final.json"), "final.json cannot be used", True),
        (cut("evaluations.jsonl"), "evaluations.jsonl cannot be used", True),
        (lose_a_line, "2 evaluations instead of 3", True),
    ],
)
def test_run_that_cannot_be_used_is_listed_with_the_reason(
    tmp_path: Path, change: Callable[[Path], None], reason: str, setup_known: bool
) -> None:
    good = write_run(tmp_path / "good")
    bad = write_run(tmp_path / "bad", seed=2)
    change(bad)
    found = read_runs(tmp_path)
    assert [run.folder for run in found.runs] == [good]
    (unusable,) = found.unusable
    assert (unusable.folder, reason in unusable.reason) == (bad, True)
    if setup_known:
        assert (unusable.setup, unusable.seed) == (found.runs[0].setup, 2)
        assert unusable.problem == found.runs[0].problem
    else:
        assert (unusable.setup, unusable.problem, unusable.seed) == (None, None, None)


@pytest.mark.parametrize(
    "direction,best", [("minimize", [3, 1, 1]), ("maximize", [3, 3, 4])]
)
def test_best_values_follow_the_direction_of_the_problem(
    tmp_path: Path, direction: str, best: list[float]
) -> None:
    write_run(tmp_path / "run", [3, 1, 4], direction=direction)
    (run,) = read_runs(tmp_path).runs
    assert run.objectives.tolist() == [3, 1, 4]
    assert run.best_objectives.tolist() == best


def counted(found: FoundRuns) -> list[tuple[str, list[str], list[str]]]:
    """Name the folder of each run, and the other folders that hold the same one."""
    return [
        (
            run.folder.name,
            [folder.name for folder in run.repeated_in],
            [folder.name for folder in run.differs_in],
        )
        for run in found.runs
    ]


def test_run_that_was_found_twice_counts_once(tmp_path: Path) -> None:
    write_run(tmp_path / "a", [3, 1, 2])
    write_run(tmp_path / "b", [3, 1, 2])
    write_run(tmp_path / "c", [3, 1, 2], seed=2)
    found = read_runs(tmp_path)
    assert counted(found) == [("a", ["b"], []), ("c", [], [])]
    assert found.notes == ("Runs found more than once, but counted once: 1",)


def test_longer_run_counts_if_the_other_one_is_its_beginning(tmp_path: Path) -> None:
    write_run(tmp_path / "a", [3, 1], started="2026-01-02T00:00:00+00:00")
    write_run(tmp_path / "b", [3, 1, 2])
    assert counted(read_runs(tmp_path)) == [("b", ["a"], [])]


def test_newest_run_counts_if_the_evaluations_differ(tmp_path: Path) -> None:
    write_run(tmp_path / "a", [3, 1, 2])
    write_run(tmp_path / "b", [3, 0], started="2026-01-02T00:00:00+00:00")
    write_run(tmp_path / "c", [3, 1])
    found = read_runs(tmp_path)
    assert counted(found) == [("b", [], ["a", "c"])]
    (note,) = found.notes
    assert note.startswith("WARNING")
    assert all(str(tmp_path / name) in note for name in "abc")


def test_folder_that_is_named_twice_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_run(tmp_path / "study" / "run")
    monkeypatch.chdir(tmp_path)
    found = read_runs(tmp_path, "study")
    assert (counted(found), found.notes) == ([("run", [], [])], ())


@pytest.mark.parametrize("name", ["empty", "missing"])
def test_folder_without_runs_is_refused(tmp_path: Path, name: str) -> None:
    write_run(tmp_path / "study")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ComparisonError, match=f"no runs in .*{name}") as caught:
        read_runs(tmp_path / "study", tmp_path / name)
    assert caught.value.code is IssueCode.INVALID_COMPARISON


def test_only_unusable_runs_are_no_error(tmp_path: Path) -> None:
    stop(write_run(tmp_path / "run"))
    found = read_runs(tmp_path)
    assert found.runs == ()
    assert isinstance(found.unusable[0], UnusableRun)
