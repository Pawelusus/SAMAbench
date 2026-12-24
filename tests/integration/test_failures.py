import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

import pytest
from hypothesis import given
from hypothesis import strategies as st

from samabench import cli
from samabench.app import RUN_FILES, run_from_config
from samabench.archive.measured import MeasuredArchive
from samabench.core.constants import ObjectiveDirection
from samabench.errors import (
    ComponentError,
    ConfigurationError,
    ContractError,
    IssueCode,
    ObjectiveError,
    OutputError,
)
from samabench.problems.sphere import Sphere
from tests.helpers import config, make_runner

# Values that are not a finite real number.
INVALID_NUMBERS = st.one_of(
    st.none(),
    st.booleans(),
    st.text(),
    st.complex_numbers(),
    st.lists(st.floats()),
    st.sampled_from([float("nan"), float("inf"), float("-inf"), 10**400]),
)


class FailingProblem:
    identity = "failing"
    objective_direction = ObjectiveDirection.MINIMIZE

    def __init__(self) -> None:
        self.calls = 0

    def evaluate_batch(
        self, candidates: Sequence[Sequence[float]]
    ) -> tuple[float, ...]:
        self.calls += 1
        if self.calls == 3:
            raise RuntimeError("boom")
        return tuple(sum(x * x for x in candidate) for candidate in candidates)


class ConstantProblem:
    identity = "constant"
    objective_direction = ObjectiveDirection.MINIMIZE

    def __init__(self, result: object) -> None:
        self.result = result

    def evaluate_batch(self, candidates: Sequence[Sequence[float]]) -> object:
        return self.result


def test_objective_failure_writes_failed_and_preserves_snapshots(
    tmp_path: Path,
) -> None:
    runner, out = make_runner(tmp_path / "c.json", FailingProblem())
    with pytest.raises(ObjectiveError) as caught:
        runner.run()
    assert caught.value.code is IssueCode.OBJECTIVE_ERROR
    assert (out / "snapshots" / "snapshot-000001.json").exists()
    assert (out / "snapshots" / "snapshot-000002.json").exists()
    failed = json.loads((out / "failed.json").read_text())
    assert failed["kind"] == "failed"
    assert failed["issue_code"] == "OBJECTIVE_ERROR"
    assert not (out / "final.json").exists()
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["experiment"]["ended_utc"] is not None


def test_batch_size_separates_iterations_and_evaluations(tmp_path: Path) -> None:
    runner, _ = make_runner(
        tmp_path / "c.json", Sphere(), iterations=3, interval=None, batch_size=2
    )
    summary = runner.run()
    assert summary.iterations_completed == 3
    assert summary.objective_evaluations == 6
    assert runner.archive.count == 6


def test_output_folder_that_cannot_be_created_is_an_output_error(
    tmp_path: Path,
) -> None:
    (tmp_path / "file").write_text("")
    config(tmp_path / "c.json", tmp_path / "file" / "out")
    with pytest.raises(OutputError) as caught:
        run_from_config(tmp_path / "c.json")
    assert caught.value.code is IssueCode.OUTPUT_ERROR


def test_used_output_folder_is_refused_and_left_unchanged(tmp_path: Path) -> None:
    out = tmp_path / "out"
    config(tmp_path / "c.json", out)
    run_from_config(tmp_path / "c.json")
    before = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    with pytest.raises(ConfigurationError) as caught:
        run_from_config(tmp_path / "c.json")
    assert caught.value.code is IssueCode.INVALID_OUTPUT_CONFIGURATION
    after = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
    assert after == before


@pytest.mark.parametrize("name", RUN_FILES)
def test_any_run_file_makes_a_folder_used(tmp_path: Path, name: str) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / name).write_text("")
    config(tmp_path / "c.json", out)
    with pytest.raises(ConfigurationError):
        run_from_config(tmp_path / "c.json")
    assert [path.name for path in out.iterdir()] == [name]


def test_folder_with_other_files_can_be_used(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    config(tmp_path / "c.json", out)
    run_from_config(tmp_path / "c.json")
    assert (out / "final.json").exists()


def test_folder_claimed_by_another_run_at_the_same_moment_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    config(tmp_path / "c.json", out)
    mkdir = Path.mkdir

    def other_run_claims_first(self: Path, *args: Any, **kwargs: Any) -> None:
        mkdir(self, *args, **kwargs)
        (self / "evaluations.jsonl").write_text("the other run")

    monkeypatch.setattr(Path, "mkdir", other_run_claims_first)
    with pytest.raises(ConfigurationError) as caught:
        run_from_config(tmp_path / "c.json")
    assert caught.value.code is IssueCode.INVALID_OUTPUT_CONFIGURATION
    assert [path.name for path in out.iterdir()] == ["evaluations.jsonl"]
    assert (out / "evaluations.jsonl").read_text() == "the other run"


def test_cli_prints_the_error_and_its_notes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing_run(path: Path) -> NoReturn:
        error = ObjectiveError(IssueCode.OBJECTIVE_ERROR, "objective failed")
        error.add_note("failed.json was not written")
        raise error

    monkeypatch.setattr(cli, "run_from_config", failing_run)
    monkeypatch.setattr("sys.argv", ["samabench", "config.json"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert capsys.readouterr().err == (
        "OBJECTIVE_ERROR: objective failed\nfailed.json was not written\n"
    )


@given(invalid=INVALID_NUMBERS, position=st.integers(0, 2), in_candidate=st.booleans())
def test_archive_stores_nothing_of_an_invalid_batch(
    invalid: Any, position: int, in_candidate: bool
) -> None:
    archive = MeasuredArchive(ObjectiveDirection.MINIMIZE)
    stored = archive.append_batch(1, [(0.0, 1.0)], [1.0])
    candidates: list[Any] = [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]
    values: list[Any] = [1.0, 13.0, 41.0]
    if in_candidate:
        candidates[position] = (0.0, invalid)
    else:
        values[position] = invalid
    with pytest.raises(ContractError) as caught:
        archive.append_batch(2, candidates, values)
    assert caught.value.code is IssueCode.INTERNAL_CONTRACT_ERROR
    assert archive.records == stored


def test_archive_refuses_a_batch_with_a_missing_value() -> None:
    archive = MeasuredArchive(ObjectiveDirection.MINIMIZE)
    with pytest.raises(ContractError):
        archive.append_batch(1, [(0.0,), (1.0,)], [0.0])
    assert archive.count == 0


@given(invalid=INVALID_NUMBERS, position=st.integers(0, 1))
def test_invalid_objective_value_is_reported(invalid: object, position: int) -> None:
    values: list[object] = [1.0, 2.0]
    values[position] = invalid
    with tempfile.TemporaryDirectory() as folder:
        runner, out = make_runner(
            Path(folder) / "c.json", ConstantProblem(values), batch_size=2
        )
        with pytest.raises(ObjectiveError):
            runner.run()
        failed = json.loads((out / "failed.json").read_text())
    assert failed["issue_code"] == "OBJECTIVE_ERROR"
    assert failed["objective_evaluations"] == 0


@pytest.mark.parametrize("result", [None, [], [1.0], [1.0, 2.0, 3.0]])
def test_wrong_number_of_objective_values_is_reported(
    tmp_path: Path, result: object
) -> None:
    runner, _ = make_runner(tmp_path / "c.json", ConstantProblem(result), batch_size=2)
    with pytest.raises(ObjectiveError):
        runner.run()


def fail_on_second_call(method: Any) -> Any:
    calls = 0

    def wrapper(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom")
        return method(*args)

    return wrapper


@pytest.mark.parametrize(
    "method,completed,evaluated", [("ask", 1, 1), ("tell", 1, 2), ("diagnostics", 2, 2)]
)
def test_optimizer_failure_keeps_every_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    completed: int,
    evaluated: int,
) -> None:
    runner, out = make_runner(tmp_path / "c.json", Sphere())
    failing = fail_on_second_call(getattr(runner.optimizer, method))
    monkeypatch.setattr(runner.optimizer, method, failing)
    with pytest.raises(ComponentError):
        runner.run()
    failed = json.loads((out / "failed.json").read_text())
    assert failed["issue_code"] == "COMPONENT_ERROR"
    assert failed["completed_iterations"] == completed
    assert failed["objective_evaluations"] == evaluated
    assert failed["last_completed_snapshot"] == "snapshots/snapshot-000001.json"
    assert len((out / "evaluations.jsonl").read_text().splitlines()) == evaluated
    assert not (out / "final.json").exists()


@pytest.mark.parametrize("proposal", [(), ((0.0, 5.0),), ((0.0,),)])
def test_invalid_proposal_is_a_contract_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, proposal: object
) -> None:
    runner, out = make_runner(tmp_path / "c.json", Sphere())
    monkeypatch.setattr(runner.optimizer, "ask", lambda: proposal)
    with pytest.raises(ContractError):
        runner.run()
    failed = json.loads((out / "failed.json").read_text())
    assert failed["issue_code"] == "INTERNAL_CONTRACT_ERROR"
