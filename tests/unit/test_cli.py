from pathlib import Path
from typing import Any

import pytest

from samabench import cli
from samabench.batch import BatchResult


def call(monkeypatch: pytest.MonkeyPatch, *arguments: str, command: str = "run") -> int:
    """Type a command of ``samabench`` with these arguments and return the exit code."""
    monkeypatch.setattr("sys.argv", ["samabench", command, *arguments])
    try:
        return cli.main()
    except SystemExit as caught:
        assert isinstance(caught.code, int)
        return caught.code


@pytest.mark.parametrize(
    "typed,passed_on",
    [
        ([], {}),
        (["--seeds", "1-3,7", "--at-once", "4"], {"seeds": [1, 2, 3, 7], "at_once": 4}),
        (
            ["--threads", "2", "--only", "_ga_", "--dry-run"],
            {"threads": 2, "only": "_ga_", "dry_run": True},
        ),
    ],
)
def test_options_reach_the_function(
    monkeypatch: pytest.MonkeyPatch, typed: list[str], passed_on: dict[str, Any]
) -> None:
    received: list[Any] = []

    def run_experiments(configs: list[Path], **options: Any) -> BatchResult:
        received.extend([configs, options])
        return BatchResult()

    monkeypatch.setattr(cli, "run_experiments", run_experiments)
    assert call(monkeypatch, "a.json", "more", "--output", "out", *typed) == 0
    assert received == [
        [Path("a.json"), Path("more")],
        {"output": Path("out"), **passed_on},
    ]


def test_failed_runs_are_listed_and_change_the_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    result = BatchResult(
        finished=(Path("a"), Path("b")), skipped=(Path("c"),), failed=(Path("d"),)
    )
    monkeypatch.setattr(cli, "run_experiments", lambda *args, **options: result)
    assert call(monkeypatch, "configs", "--output", "out") == 2
    assert capsys.readouterr().out == (
        "Finished: 2\n"
        "Skipped, because they were finished before: 1\n"
        "Failed, see run.log in each folder: 1\n"
        "   d\n"
    )


@pytest.mark.parametrize(
    "command,function",
    [("run", "run_experiments"), ("calculate-fitness", "calculate_fitness")],
)
def test_interruption_says_how_to_continue(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    function: str,
) -> None:
    def interrupted(*args: Any, **options: Any) -> BatchResult:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, function, interrupted)
    options = ["--output", "out"] if command == "run" else []
    assert call(monkeypatch, "folder", *options, command=command) == 130
    assert "same command continues" in capsys.readouterr().err


@pytest.mark.parametrize(
    "typed,message",
    [
        (["a.json", "--at-once", "1", "--dry-run"], "needed for --at-once, --dry-run"),
        (["a.json", "b.json"], "needed for 2 configs"),
    ],
)
def test_many_runs_need_an_output_folder(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: list[str],
    message: str,
) -> None:
    assert call(monkeypatch, *typed) == 2
    assert f"--output is missing; it is {message}" in capsys.readouterr().err


@pytest.mark.parametrize("seeds", ["", "a", "3-1", "1-", "1,,2"])
def test_text_that_is_no_list_of_seeds_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], seeds: str
) -> None:
    assert call(monkeypatch, "configs", "--output", "out", "--seeds", seeds) == 2
    assert "is not a list of seeds" in capsys.readouterr().err
