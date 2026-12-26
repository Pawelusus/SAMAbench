"""Runs one experiment and writes its output files."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from samabench.archive.measured import MeasuredArchive, is_finite_number
from samabench.config.model import AppConfig
from samabench.core.arrays import FloatMatrix, float_matrix, read_only
from samabench.core.optimizer import Optimizer
from samabench.core.problem import Problem
from samabench.core.search_space import SearchSpace
from samabench.errors import (
    ContractError,
    IssueCode,
    ObjectiveError,
    OutputError,
    SAMAbenchError,
    component_errors,
)
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.runner.provenance import complete_provenance


def now() -> str:
    """The current UTC time in ISO 8601 form."""
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class Summary:
    """What a completed run reports to its caller.

    Args:
        iterations_completed: Iterations the run completed.
        objective_evaluations: Objective evaluations it made.
        best_objective: The objective value of the best measurement.
        best_candidate: The candidate of the best measurement.
        final_result: The path of ``final.json``.
    """

    iterations_completed: int
    objective_evaluations: int
    best_objective: float
    best_candidate: tuple[float, ...]
    final_result: str


class Runner:
    """Runs the ask, evaluate, tell loop until the evaluation budget is used.

    Args:
        config: The validated config.
        space: The search space every candidate has to lie in.
        problem: The problem to optimize.
        optimizer: The optimizer that proposes the candidates.
        evaluation_writer: Saves the measurements of each iteration.
        writers: Writes the snapshots and the last file of the run.
    """

    def __init__(
        self,
        config: AppConfig,
        space: SearchSpace,
        problem: Problem,
        optimizer: Optimizer,
        evaluation_writer: EvaluationWriter,
        writers: RunWriters,
    ) -> None:
        self.config = config
        self.space = space
        self.problem = problem
        self.optimizer = optimizer
        self.evaluation_writer = evaluation_writer
        self.writers = writers
        self.archive = MeasuredArchive(problem.objective_direction)
        self.completed_iterations = 0
        self.last_snapshot: Path | None = None

    def view(self, iteration: int) -> dict[str, object]:
        """Describe the progress of the run.

        Args:
            iteration: The last completed iteration.

        Returns:
            The content that a snapshot and ``final.json`` share.

        Raises:
            ComponentError: If the optimizer cannot describe its state.
        """
        b = self.archive.best
        with component_errors("the optimizer's diagnostics"):
            diagnostics = self.optimizer.diagnostics()
        return {
            "schema": "samabench.observational-output.v1",
            "timestamp_utc": now(),
            "experiment": {
                "name": self.config.experiment.name,
                "seed": self.config.experiment.seed,
                "objective_direction": self.problem.objective_direction,
                "problem": self.problem.identity,
                "optimizer": self.optimizer.identity,
            },
            "progress": {
                "iteration": iteration,
                "objective_evaluations": self.archive.count,
                "evaluation_budget": self.config.experiment.evaluation_budget,
                "best_measured": None
                if b is None
                else {
                    "evaluation_id": b.evaluation_id,
                    "candidate": b.candidate.tolist(),
                    "objective": b.objective,
                },
            },
            "results_file": "evaluations.jsonl",
            "optimizer_diagnostics": diagnostics,
        }

    def run(self) -> Summary:
        """Run every iteration and write the output files.

        Raises:
            SAMAbenchError: What made the run fail, after ``failed.json`` is written.
        """
        try:
            return self._run()
        except SAMAbenchError as primary:
            self._report_failure(primary)
            raise

    def _run(self) -> Summary:
        """Do the work of ``run``, without handling a failure."""
        budget = self.config.experiment.evaluation_budget
        while self.archive.count + self.optimizer.batch_size <= budget:
            iteration = self.completed_iterations + 1
            candidates = self._ask()
            values = self._evaluate(candidates)
            # Saved before the optimizer is told, so its failure loses no measurement.
            records = [
                self.archive.append(iteration, position, candidate, value)
                for position, (candidate, value) in enumerate(
                    zip(candidates, values, strict=True)
                )
            ]
            self.evaluation_writer.append(records)
            fitness = read_only(np.array([record.fitness for record in records]))
            with component_errors("the optimizer's tell"):
                self.optimizer.tell(candidates, fitness)
            self.completed_iterations = iteration
            interval = self.config.experiment.snapshot_interval
            if interval is not None and iteration % interval == 0:
                self.last_snapshot = self.writers.snapshot(
                    iteration, self.view(iteration)
                )
        report = self.view(self.completed_iterations)
        complete_provenance(self.writers.output_dir)
        final = self.writers.final(report)
        best = self.archive.best
        assert best is not None  # the budget has room for an iteration
        return Summary(
            self.completed_iterations,
            self.archive.count,
            best.objective,
            tuple(best.candidate.tolist()),
            str(final),
        )

    def _ask(self) -> FloatMatrix:
        """Ask the optimizer for candidates and check them.

        Returns:
            One candidate per row, at least one, all inside the search space.

        Raises:
            ComponentError: If the optimizer or the search space raises.
            ContractError: If the proposal is not a matrix with at least one row, or a
                candidate lies outside the space.
        """
        with component_errors("the optimizer's ask"):
            proposed = self.optimizer.ask()
        candidates = float_matrix(proposed, "the optimizer's proposal")
        with component_errors("the search space"):
            valid = len(candidates) > 0 and self.space.contains(candidates).all()
        if not valid:
            raise ContractError(
                IssueCode.INTERNAL_CONTRACT_ERROR,
                "the optimizer proposed no candidates or one outside the search space",
            )
        return candidates

    def _evaluate(self, candidates: FloatMatrix) -> tuple[float, ...]:
        """Calculate the objective value of candidates and check the values.

        Args:
            candidates: One candidate per row.

        Returns:
            One finite number per candidate, in the same order.

        Raises:
            ObjectiveError: If the problem raises, or returns anything else.
        """
        try:
            values = tuple(self.problem.evaluate_batch(candidates))
        except Exception as exc:
            raise ObjectiveError(
                IssueCode.OBJECTIVE_ERROR, f"objective failed: {exc}"
            ) from exc
        if len(values) != len(candidates):
            raise ObjectiveError(
                IssueCode.OBJECTIVE_ERROR,
                f"objective returned {len(values)} values "
                f"for {len(candidates)} candidates",
            )
        for position, value in enumerate(values):
            if not is_finite_number(value):
                raise ObjectiveError(
                    IssueCode.OBJECTIVE_ERROR,
                    f"objective returned {value!r} for batch position {position}, "
                    "not a finite number",
                )
        return values

    def _report_failure(self, primary: SAMAbenchError) -> None:
        """Write ``failed.json`` and the end time of a failed run.

        If that fails too, a note on the first error says so.

        Args:
            primary: What made the run fail.
        """
        snapshot = self.last_snapshot
        report = {
            "schema": "samabench.failed-run.v1",
            "issue_code": primary.code.value,
            "message": str(primary),
            "experiment_name": self.config.experiment.name,
            "completed_iterations": self.completed_iterations,
            "objective_evaluations": self.archive.count,
            "last_completed_snapshot": None
            if snapshot is None
            else str(snapshot.relative_to(self.writers.output_dir)),
            "results_file": "evaluations.jsonl",
            "failed_at_utc": now(),
        }
        try:
            complete_provenance(self.writers.output_dir)
        except OutputError as secondary:
            primary.add_note(f"provenance.json has no end time: {secondary}")
        try:
            self.writers.failed(report)
        except OutputError as secondary:
            primary.add_note(f"failed.json was not written: {secondary}")
