import json
import subprocess
import sys
from pathlib import Path
from typing import Any, NoReturn

import pytest

from samabench import cli, run_experiment
from samabench.errors import (
    ComponentError,
    ConfigurationError,
    IssueCode,
    ObjectiveError,
    OutputError,
)
from samabench.optimizers.genetic_algorithm import GeneticAlgorithm
from samabench.optimizers.random_search import RandomSearch
from samabench.output import writers
from samabench.output.atomic import atomic_json
from samabench.runner import experiment
from samabench.runner.experiment import RUN_FILES
from samabench.surrogates.rbf import RBF
from tests.doubles import FunctionProblem
from tests.helpers import config, example, make_runner


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def positions(out: Path) -> list[tuple[int, int]]:
    """Read the iteration and position of every saved measurement."""
    lines = (out / "evaluations.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    return [(record["iteration"], record["batch_position"]) for record in records]


def failing(method: Any, call: int) -> Any:
    """Wrap a method so that one of its calls raises an error."""
    calls = 0

    def wrapper(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == call:
            raise RuntimeError("boom")
        return method(*args)

    return wrapper


@pytest.mark.parametrize(
    "method,call,completed,evaluated,snapshot",
    [("tell", 4, 3, 4, 3), ("ask", 2, 2, 2, 2), ("diagnostics", 2, 2, 2, 1)],
)
def test_failing_optimizer_ends_the_run_and_loses_no_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    method: str,
    call: int,
    completed: int,
    evaluated: int,
    snapshot: int,
) -> None:
    out = tmp_path / "out"
    config(tmp_path / "config.json", out, interval=1)
    monkeypatch.setattr(
        RandomSearch, method, failing(getattr(RandomSearch, method), call)
    )
    monkeypatch.setattr("sys.argv", ["samabench", str(tmp_path / "config.json")])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    message = f"the optimizer's {method} raised RuntimeError: boom"
    assert capsys.readouterr().err == f"COMPONENT_ERROR: {message}\n"
    failed = read(out / "failed.json")
    assert (failed["issue_code"], failed["message"]) == ("COMPONENT_ERROR", message)
    assert failed["completed_iterations"] == completed
    assert failed["objective_evaluations"] == evaluated
    assert (
        failed["last_completed_snapshot"] == f"snapshots/snapshot-{snapshot:06d}.json"
    )
    assert len(positions(out)) == evaluated
    assert not (out / "final.json").exists()
    assert read(out / "provenance.json")["experiment"]["ended_utc"] is not None


def test_failed_run_reports_its_skipped_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Only the first of the four fits before the failure can use its measurements.
    monkeypatch.setattr(
        RBF, "unusable_rows", lambda self, X: "too many" if len(X) > 20 else None
    )
    monkeypatch.setattr(GeneticAlgorithm, "tell", failing(GeneticAlgorithm.tell, 5))
    with pytest.warns(UserWarning), pytest.raises(ComponentError):
        run_experiment(example("sphere_ga_ib_rbf", tmp_path / "out"))
    fits = {"done": 1, "skipped": 3, "longest_skip_streak": 3}
    assert read(tmp_path / "out" / "failed.json")["surrogate_fits"] == fits
    warning = "WARNING: the surrogate was NOT refitted in 3 of 4 due fits"
    assert capsys.readouterr().err.startswith(warning)


def test_run_that_fails_before_its_first_fit_blames_no_surrogate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(GeneticAlgorithm, "tell", failing(GeneticAlgorithm.tell, 1))
    with pytest.raises(ComponentError):
        run_experiment(example("sphere_ga_ib_rbf", tmp_path / "out"))
    assert capsys.readouterr().err == ""


def test_failing_evaluation_does_not_stop_the_others_of_its_iteration(
    tmp_path: Path,
) -> None:
    problem = FunctionProblem(failing(lambda row: float(row[0]), call=5))
    runner, out = make_runner(tmp_path, problem, budget=12, batch_size=3)
    with pytest.raises(ObjectiveError):
        runner.run()
    assert positions(out) == [(1, 0), (1, 1), (1, 2), (2, 0), (2, 2)]
    failed = read(out / "failed.json")
    assert failed["issue_code"] == "OBJECTIVE_ERROR"
    assert failed["completed_iterations"] == 1
    assert failed["objective_evaluations"] == 5


KILLED_RUN = """
import os, sys
from pathlib import Path
from tests.doubles import FunctionProblem
from tests.helpers import make_runner

calls = 0

def value(row):
    global calls
    calls += 1
    if calls == 33:
        os._exit(1)  # ends the process at once, like a crash
    return 1.0

make_runner(Path(sys.argv[1]), FunctionProblem(value), budget=100, batch_size=20)[0].run()
"""


def test_killed_run_keeps_every_finished_evaluation(tmp_path: Path) -> None:
    project = Path(__file__).parents[2]
    command = [sys.executable, "-c", KILLED_RUN, str(tmp_path)]
    assert subprocess.run(command, cwd=project, check=False).returncode == 1
    out = tmp_path / "out"
    assert positions(out) == [(1, p) for p in range(20)] + [(2, p) for p in range(12)]
    assert not (out / "final.json").exists()
    assert not (out / "failed.json").exists()


def refuse(path: Path, *args: Any) -> NoReturn:
    raise OutputError(IssueCode.OUTPUT_ERROR, f"cannot write {path.name}")


@pytest.mark.parametrize("name", ["resolved-config.json", "final.json"])
def test_run_that_cannot_write_a_file_has_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    def refuse_one(path: Path, payload: object) -> None:
        refuse(path) if path.name == name else atomic_json(path, payload)

    monkeypatch.setattr(writers, "atomic_json", refuse_one)
    monkeypatch.setattr(experiment, "atomic_json", refuse_one)
    out = tmp_path / "out"
    config(tmp_path / "config.json", out)
    with pytest.raises(OutputError, match=f"cannot write {name}"):
        run_experiment(tmp_path / "config.json")
    assert read(out / "failed.json")["issue_code"] == "OUTPUT_ERROR"
    assert not (out / "final.json").exists()


def test_run_without_an_end_time_has_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "complete_provenance", refuse)
    out = tmp_path / "out"
    config(tmp_path / "config.json", out)
    with pytest.raises(OutputError):
        run_experiment(tmp_path / "config.json")
    failed = read(out / "failed.json")
    assert failed["notes"] == ["provenance.json has no end time: cannot write out"]
    assert not (out / "final.json").exists()


def test_second_failure_does_not_hide_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(RandomSearch, "ask", failing(RandomSearch.ask, 1))
    monkeypatch.setattr(writers, "atomic_json", refuse)
    config(tmp_path / "config.json", tmp_path / "out", interval=None)
    with pytest.raises(ComponentError) as caught:
        run_experiment(tmp_path / "config.json")
    assert caught.value.__notes__ == [
        "failed.json was not written: cannot write failed.json"
    ]


def test_output_folder_that_cannot_be_created_is_an_output_error(
    tmp_path: Path,
) -> None:
    (tmp_path / "file").write_text("")
    config(tmp_path / "config.json", tmp_path / "file" / "out")
    with pytest.raises(OutputError) as caught:
        run_experiment(tmp_path / "config.json")
    assert caught.value.code is IssueCode.OUTPUT_ERROR


def test_used_output_folder_is_refused_and_left_unchanged(tmp_path: Path) -> None:
    out = tmp_path / "out"
    config(tmp_path / "config.json", out)
    run_experiment(tmp_path / "config.json")
    before = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    with pytest.raises(ConfigurationError) as caught:
        run_experiment(tmp_path / "config.json")
    assert caught.value.code is IssueCode.INVALID_OUTPUT_CONFIGURATION
    after = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    assert after == before


@pytest.mark.parametrize("name", RUN_FILES)
def test_any_run_file_makes_a_folder_used(tmp_path: Path, name: str) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / name).write_text("")
    config(tmp_path / "config.json", out)
    with pytest.raises(ConfigurationError):
        run_experiment(tmp_path / "config.json")
    assert [path.name for path in out.iterdir()] == [name]


def test_folder_with_other_files_can_be_used(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    config(tmp_path / "config.json", out)
    run_experiment(tmp_path / "config.json")
    assert (out / "final.json").exists()


def test_folder_claimed_by_another_run_at_the_same_moment_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    config(tmp_path / "config.json", out)
    mkdir = Path.mkdir

    def other_run_claims_first(self: Path, *args: Any, **kwargs: Any) -> None:
        mkdir(self, *args, **kwargs)
        (self / "evaluations.jsonl").write_text("the other run")

    monkeypatch.setattr(Path, "mkdir", other_run_claims_first)
    with pytest.raises(ConfigurationError) as caught:
        run_experiment(tmp_path / "config.json")
    assert caught.value.code is IssueCode.INVALID_OUTPUT_CONFIGURATION
    assert [path.name for path in out.iterdir()] == ["evaluations.jsonl"]
    assert (out / "evaluations.jsonl").read_text() == "the other run"


def test_surrogate_is_prepared_before_any_file_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    folder_existed = []
    monkeypatch.setattr(
        RBF, "prepare", lambda self: folder_existed.append(out.exists())
    )
    run_experiment(example("sphere_ga_ib_rbf", out))
    with pytest.raises(ConfigurationError, match="choose another folder"):
        run_experiment(example("sphere_ga_ib_rbf", out))
    assert folder_existed == [False]


@pytest.mark.parametrize("name", ["prepare", "metadata"])
def test_run_whose_surrogate_cannot_get_ready_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    broken = failing(RBF.prepare, 1)
    monkeypatch.setattr(RBF, name, property(broken) if name == "metadata" else broken)
    message = f"the surrogate's {name} raised RuntimeError: boom"
    with pytest.raises(ComponentError, match=message) as caught:
        run_experiment(example("sphere_ga_ib_rbf", tmp_path / "out"))
    assert caught.value.code is IssueCode.COMPONENT_ERROR
    assert not (tmp_path / "out").exists()


def test_cli_prints_the_error_and_its_notes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing_run(config: Path) -> NoReturn:
        error = ObjectiveError(IssueCode.OBJECTIVE_ERROR, "objective failed")
        error.add_note("failed.json was not written")
        raise error

    monkeypatch.setattr(cli, "run_experiment", failing_run)
    monkeypatch.setattr("sys.argv", ["samabench", "config.json"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert capsys.readouterr().err == (
        "OBJECTIVE_ERROR: objective failed\nfailed.json was not written\n"
    )
