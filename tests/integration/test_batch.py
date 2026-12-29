import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from samabench import run_experiments
from samabench.batch import BatchResult
from samabench.errors import ConfigurationError, IssueCode
from tests.helpers import config


def write(folder: Path, name: str, *, bound: float = 1, budget: int = 5) -> None:
    """Write a config. The sphere has no finite value at bounds from 1e200."""
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.json"
    data = config(path, folder / "unused", budget=budget, interval=None)
    data["experiment"]["name"] = name
    data["space"]["parameters"] = {"lower": [bound] * 2, "upper": [2 * bound] * 2}
    path.write_text(json.dumps(data))


def test_failed_run_does_not_stop_the_others_and_only_it_is_repeated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configs, output = tmp_path / "configs", tmp_path / "out"
    write(configs, "good")
    write(configs, "bad", bound=1e200)

    def start(**options: Any) -> BatchResult:
        return run_experiments(configs, [1, 2], output=output, **options)

    bad = (output / "bad/seed-1", output / "bad/seed-2")
    good = (output / "good/seed-1", output / "good/seed-2")
    assert start(dry_run=True).waiting == (bad[0], good[0], bad[1], good[1])
    assert not output.exists()

    first = start(at_once=2, threads=3)
    assert (set(first.finished), set(first.failed)) == (set(good), set(bad))
    assert "[4/4]" in capsys.readouterr().err
    assert "OBJECTIVE_ERROR" in (bad[0] / "run.log").read_text()
    how = json.loads((good[0] / "how-it-ran.json").read_text())
    assert how == {"runs_at_once": 2, "threads": 3}
    provenance = json.loads((good[0] / "provenance.json").read_text())
    assert provenance["threads"]["OMP_NUM_THREADS"] == "3"
    results = (good[0] / "evaluations.jsonl").read_bytes()

    write(configs, "bad")  # the same runs, but now they work
    again = start()
    assert again == BatchResult(finished=bad, skipped=good)
    assert (good[0] / "evaluations.jsonl").read_bytes() == results
    aside = tmp_path / "out-unfinished" / "bad"
    assert sorted(p.name for p in aside.iterdir()) == ["seed-1-1", "seed-2-1"]
    assert (aside / "seed-1-1" / "failed.json").exists()


def test_temporary_files_that_a_run_leaves_are_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temporary, code = tmp_path / "temporary", tmp_path / "code"
    temporary.mkdir()
    code.mkdir()
    # Python imports this module at its start.
    leave = "import tempfile; print(tempfile.mkdtemp(prefix='left-'))"
    (code / "sitecustomize.py").write_text(leave)
    monkeypatch.setenv("PYTHONPATH", str(code))
    monkeypatch.setenv("TMPDIR", str(temporary))
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    write(tmp_path / "configs", "run")
    result = run_experiments(tmp_path / "configs", output=tmp_path / "out")
    assert "left-" in (result.finished[0] / "run.log").read_text()
    assert not list(temporary.iterdir())


START = """
import signal, sys
from samabench import run_experiments
signal.signal(signal.SIGINT, signal.default_int_handler)  # a shell may ignore it
run_experiments(sys.argv[1], output=sys.argv[2], at_once=2)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no lock")
@pytest.mark.parametrize("sent,goes_on", [("SIGKILL", True), ("SIGINT", False)])
def test_folder_stays_locked_as_long_as_its_runs_are_alive(
    tmp_path: Path, sent: str, goes_on: bool
) -> None:
    """Killing the command leaves its two runs alive. Ctrl+C stops everything."""
    long, short, output = tmp_path / "long", tmp_path / "short", tmp_path / "out"
    for name in ("a", "b", "c"):
        write(long, name, budget=10_000_000)
    write(short, "short")
    results = [output / name / "seed-7" / "evaluations.jsonl" for name in ("a", "b")]
    command = subprocess.Popen(
        [sys.executable, "-c", START, str(long), str(output)],
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        # A killed command cannot delete its temporary files.
        env=os.environ | {"TMPDIR": str(tmp_path)},
    )
    try:
        deadline = time.monotonic() + 60
        while not all(file.exists() and file.stat().st_size for file in results):
            assert command.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        assert not (output / "c").exists()
        command.send_signal(getattr(signal, sent))
        command.wait(timeout=30)
        if goes_on:
            with pytest.raises(ConfigurationError, match="still in use") as caught:
                run_experiments(short, output=output)
            assert caught.value.code is IssueCode.INVALID_OUTPUT_CONFIGURATION
        else:
            assert len(run_experiments(short, output=output).finished) == 1
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(command.pid, signal.SIGKILL)


def test_windows_gets_a_warning_instead_of_a_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, "good")
    monkeypatch.setattr(sys, "platform", "win32")
    assert len(run_experiments(tmp_path, output=tmp_path / "out").finished) == 1
    assert capsys.readouterr().err.startswith("WARNING: on Windows")
    assert not (tmp_path / "out" / ".lock").exists()


@pytest.mark.parametrize("option", ["at_once", "threads"])
def test_number_below_one_is_refused(tmp_path: Path, option: str) -> None:
    write(tmp_path, "good")
    with pytest.raises(ConfigurationError, match=option):
        run_experiments(tmp_path, output=tmp_path / "out", **{option: 0})  # type: ignore[arg-type]
