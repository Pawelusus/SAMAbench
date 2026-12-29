"""Starts the runs of a batch, several at once, each as a process of its own."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from samabench.batch.plan import LOCK_FILE, PlannedRun, plan_runs, split_finished
from samabench.errors import ConfigurationError, IssueCode, OutputError
from samabench.output.atomic import atomic_json
from samabench.runner.provenance import THREAD_SETTINGS


@dataclass(frozen=True, slots=True)
class BatchResult:
    """What became of the runs of a batch. ``str()`` sums it up as text.

    Args:
        finished: The folders of the runs that were started and are finished, in the
            order in which they ended.
        skipped: The folders of the runs that were finished before.
        failed: The folders of the runs that failed, in the same order. ``run.log`` in
            each says why.
        waiting: The folders of the runs that would start. Only a dry run has them.
    """

    finished: tuple[Path, ...] = ()
    skipped: tuple[Path, ...] = ()
    failed: tuple[Path, ...] = ()
    waiting: tuple[Path, ...] = ()

    def __str__(self) -> str:
        """Say how many runs there are of each kind, and list the failed ones."""
        counts = {
            "Finished": self.finished,
            "Skipped, because they were finished before": self.skipped,
            "Would start": self.waiting,
            "Failed, see run.log in each folder": self.failed,
        }
        lines = [f"{what}: {len(runs)}" for what, runs in counts.items() if runs]
        return "\n".join([*lines, *(f"   {folder}" for folder in self.failed)])


def run_experiments(
    configs: str | Path | Iterable[str | Path],
    seeds: Iterable[int] | None = None,
    *,
    output: str | Path,
    at_once: int = 1,
    threads: int = 1,
    only: str = "",
    dry_run: bool = False,
) -> BatchResult:
    """Run many experiments, each as a process of its own.

    Each run writes to ``<output>/<experiment.name>/seed-<seed>``. Runs that are finished
    there already are skipped. The folder of any other run is moved to
    ``<output>-unfinished``, and the run starts from the beginning. Progress is printed to
    standard error.

    Args:
        configs: Config files, and folders with config files directly in them. The files
            are not changed.
        seeds: The seeds to run every config with, or ``None`` to run each config once
            with the seed written in it.
        output: The folder for the folders of all runs. It replaces the ``output_dir`` of
            the configs.
        at_once: How many runs may work at the same time.
        threads: How many threads each run may use for its calculations.
        only: Run only the configs with this text in their ``experiment.name``.
        dry_run: Whether to check everything, but start nothing and write nothing.

    Returns:
        The folders of all runs. A failed run does not stop the others and raises no
        error.

    Raises:
        SAMAbenchError: If something is wrong with the configs, or the output folder is in
            use or holds finished runs with other settings. No run has started then.
            Also if the files of a run cannot be created, which stops all runs.
    """
    for name, number in (("at_once", at_once), ("threads", threads)):
        if number < 1:
            raise ConfigurationError(
                IssueCode.INVALID_CONFIGURATION,
                f"{name} must be at least 1, but is {number}",
            )
    output = Path(output)
    runs = plan_runs(configs, seeds, output, only)
    if dry_run:
        finished, left = split_finished(runs)
        return BatchResult(skipped=_folders(finished), waiting=_folders(left))
    with _locked(output) as lock:
        # Not before the folder is locked: an earlier command may just have finished some.
        finished, left = split_finished(runs)
        report_progress(f"{len(runs)} runs, {len(finished)} finished before")
        batch = _Batch(output, at_once, threads, lock)
        new, failed = batch.run(left)
    return BatchResult(new, _folders(finished), failed)


@dataclass(frozen=True, slots=True)
class _Batch:
    """Works through the runs that are left to do.

    Args:
        output: The folder for the folders of all runs.
        at_once: How many runs may work at the same time.
        threads: How many threads each run may use.
        lock: The open files that keep the output folder locked. Every process gets them,
            so that the folder stays locked until the last one has ended.
    """

    output: Path
    at_once: int
    threads: int
    lock: tuple[int, ...]

    def run(
        self, runs: Iterable[PlannedRun]
    ) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        """Start all runs and wait for them.

        An interruption, such as Ctrl+C, stops the processes that are still running.

        Args:
            runs: The runs, in the order in which they start.

        Returns:
            The folders of the runs that finished and of those that failed.
        """
        waiting = deque(runs)
        total, seconds = len(waiting), 0.0
        finished: list[Path] = []
        failed: list[Path] = []
        running: dict[subprocess.Popen[bytes], tuple[Path, float]] = {}
        with tempfile.TemporaryDirectory(prefix="samabench-") as configs:
            try:
                while waiting or running:
                    while waiting and len(running) < self.at_once:
                        run = waiting.popleft()
                        process = self._start(run, Path(configs))
                        running[process] = (run.folder, time.monotonic())
                    time.sleep(0.05)
                    for process in [p for p in running if p.poll() is not None]:
                        folder, started = running.pop(process)
                        ended_well = process.returncode == 0
                        (finished if ended_well else failed).append(folder)
                        took = time.monotonic() - started
                        seconds += took
                        done = len(finished) + len(failed)
                        message = (
                            f"[{done}/{total}] {'finished' if ended_well else 'FAILED'} "
                            f"{folder} in {duration_text(took)}"
                        )
                        if done < total:
                            rest = seconds / done * (total - done) / self.at_once
                            message += f", about {duration_text(rest)} left"
                        report_progress(message)
            finally:
                for process in running:
                    process.terminate()
                for process in running:
                    process.wait()
        return tuple(finished), tuple(failed)

    def _start(self, run: PlannedRun, configs: Path) -> subprocess.Popen[bytes]:
        """Start one run. What it prints goes to ``run.log`` in its folder.

        Args:
            run: The run.
            configs: A folder for the config that the process reads and for its temporary
                files.

        Raises:
            OutputError: If a file or folder cannot be created.
        """
        folder = run.folder
        config = configs / f"{folder.parent.name}-{folder.name}.json"
        try:
            self._move_aside(folder)
            folder.mkdir(parents=True)
            config.write_text(json.dumps(run.config), encoding="utf-8")
            how = {"runs_at_once": self.at_once, "threads": self.threads}
            atomic_json(folder / "how-it-ran.json", how)
            with (folder / "run.log").open("wb") as log:
                return subprocess.Popen(
                    # -P: modules in the current folder do not replace installed ones.
                    [sys.executable, "-P", "-m", "samabench.cli", "run", str(config)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=os.environ
                    | dict.fromkeys(THREAD_SETTINGS, str(self.threads))
                    # A stopped run cannot delete its temporary files, but this folder
                    # is always deleted.
                    | {"TMPDIR": str(configs)},
                    pass_fds=self.lock,
                )
        except OSError as exc:
            raise OutputError(
                IssueCode.OUTPUT_ERROR, f"cannot start the run in {folder}: {exc}"
            ) from exc

    def _move_aside(self, folder: Path) -> None:
        """Move the folder of an unfinished run away, so that the run can start again.

        Args:
            folder: The folder of the run. It does not have to exist.
        """
        if not folder.exists():
            return
        output = self.output.resolve()
        aside = output.with_name(f"{output.name}-unfinished") / folder.parent.name
        number = 1
        while (target := aside / f"{folder.name}-{number}").exists():
            number += 1
        aside.mkdir(parents=True, exist_ok=True)
        shutil.move(folder, target)


@contextmanager
def _locked(output: Path) -> Iterator[tuple[int, ...]]:
    """Keep other commands from starting runs in the same output folder.

    Args:
        output: The folder. It is created if it is missing.

    Yields:
        The open files that a process has to inherit to keep the folder locked too.

    Raises:
        ConfigurationError: If the folder is in use.
        OutputError: If it cannot be created or locked.
    """
    if sys.platform == "win32":
        report_progress(
            "WARNING: on Windows, nothing stops a second command from starting runs in "
            f"the same folder. Do not start one for {output} before this one has ended."
        )
        yield ()
        return
    import fcntl

    try:
        output.mkdir(parents=True, exist_ok=True)
        file = (output / LOCK_FILE).open("w")
    except OSError as exc:
        raise _cannot_lock(output, exc) from exc
    with file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ConfigurationError(
                IssueCode.INVALID_OUTPUT_CONFIGURATION,
                f"{output} is still in use: runs of an earlier command are not finished.\n"
                "Wait until they end, then start again. Finished runs will be kept.",
            ) from None
        except OSError as exc:
            raise _cannot_lock(output, exc) from exc
        yield (file.fileno(),)


def _cannot_lock(output: Path, error: OSError) -> OutputError:
    """Build the error for an output folder that cannot be used.

    Args:
        output: The folder.
        error: What the operating system reported.
    """
    return OutputError(
        IssueCode.OUTPUT_ERROR, f"cannot lock the output folder {output}: {error}"
    )


def _folders(runs: Iterable[PlannedRun]) -> tuple[Path, ...]:
    """List the folders of some runs.

    Args:
        runs: The runs.
    """
    return tuple(run.folder for run in runs)


def duration_text(seconds: float) -> str:
    """Write a duration in the unit that suits it.

    Args:
        seconds: The duration.
    """
    if seconds < 100:
        return f"{seconds:.0f} s"
    if seconds < 6000:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def report_progress(message: str) -> None:
    """Print a line about the progress at once.

    Args:
        message: The line. It goes to standard error, because the command line prints
            the result to standard output.
    """
    print(message, file=sys.stderr, flush=True)
