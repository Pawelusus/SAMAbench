"""Runs one experiment and writes its output files."""

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from samabench.archive.measured import MeasuredArchive
from samabench.config.model import AppConfig
from samabench.errors import IssueCode, ObjectiveError, OutputError
from samabench.optimizers.random_search import RandomSearch
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.problems.sphere import Sphere
from samabench.spaces.continuous import ContinuousBox


def now() -> str:
    """The current UTC time in ISO 8601 form."""
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class Summary:
    """What a completed run reports to its caller."""

    iterations_completed: int
    objective_evaluations: int
    best_objective: float
    best_candidate: tuple[float, ...]
    final_result: str


class Runner:
    """Runs the ask, evaluate, tell loop for the configured iterations."""

    def __init__(
        self,
        config: AppConfig,
        space: ContinuousBox,
        problem: Sphere,
        optimizer: RandomSearch,
        evaluation_writer: EvaluationWriter,
        writers: RunWriters,
    ) -> None:
        self.config = config
        self.space = space
        self.problem = problem
        self.optimizer = optimizer
        self.evaluation_writer = evaluation_writer
        self.writers = writers
        self.archive = MeasuredArchive()
        self.last_snapshot: Path | None = None

    def view(self, iteration: int) -> dict[str, object]:
        """The content that a snapshot and ``final.json`` share."""
        b = self.archive.best
        return {
            "schema": "samabench.observational-output.v1",
            "timestamp_utc": now(),
            "experiment": {
                "name": self.config.experiment.name,
                "seed": self.config.experiment.seed,
                "problem": self.problem.identity,
                "optimizer": self.optimizer.identity,
            },
            "progress": {
                "iteration": iteration,
                "iterations_configured": self.config.experiment.iterations,
                "objective_evaluations": self.archive.count,
                "best_measured": None
                if b is None
                else {
                    "evaluation_id": b.evaluation_id,
                    "candidate": list(b.candidate),
                    "objective": b.objective,
                },
            },
            "results_file": "evaluations.jsonl",
            "optimizer_diagnostics": self.optimizer.diagnostics(),
        }

    def run(self) -> Summary:
        """Run every iteration; on a failure, write ``failed.json`` and re-raise."""
        completed = 0
        try:
            for iteration in range(1, self.config.experiment.iterations + 1):
                candidates = self.optimizer.ask()
                if not candidates or any(
                    not self.space.contains(c) for c in candidates
                ):
                    raise ObjectiveError(
                        IssueCode.INTERNAL_CONTRACT_ERROR,
                        "optimizer proposed invalid candidates",
                    )
                try:
                    values = tuple(self.problem.evaluate_batch(candidates))
                except Exception as exc:
                    raise ObjectiveError(
                        IssueCode.OBJECTIVE_ERROR, f"objective failed: {exc}"
                    ) from exc
                if len(values) != len(candidates) or any(
                    not math.isfinite(v) for v in values
                ):
                    raise ObjectiveError(
                        IssueCode.OBJECTIVE_ERROR, "objective returned invalid values"
                    )
                self.optimizer.tell(candidates, values)
                records = self.archive.append_batch(iteration, candidates, values)
                self.evaluation_writer.append(records)
                completed = iteration
                interval = self.config.experiment.snapshot_interval
                if interval is not None and iteration % interval == 0:
                    self.last_snapshot = self.writers.snapshot(
                        iteration, self.view(iteration)
                    )
            final = self.writers.final(self.view(completed))
            best = self.archive.best
            assert best is not None  # a run has at least one iteration
            return Summary(
                completed,
                self.archive.count,
                best.objective,
                best.candidate,
                str(final),
            )
        except (ObjectiveError, OutputError) as primary:
            try:
                self.writers.failed(
                    {
                        "schema": "samabench.failed-run.v1",
                        "issue_code": primary.code.value,
                        "message": str(primary),
                        "experiment_name": self.config.experiment.name,
                        "completed_iterations": completed,
                        "objective_evaluations": self.archive.count,
                        "last_completed_snapshot": None
                        if self.last_snapshot is None
                        else str(
                            self.last_snapshot.relative_to(self.writers.output_dir)
                        ),
                        "results_file": "evaluations.jsonl",
                        "failed_at_utc": now(),
                    }
                )
            except OutputError as secondary:
                primary.add_note(
                    f"secondary failure while writing failed.json: {secondary}"
                )
            raise
