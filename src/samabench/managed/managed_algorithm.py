"""The managed algorithm: runs the optimizer within the evaluation budget."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from samabench.archive.measured import MeasuredArchive
from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import (
    FloatMatrix,
    FloatVector,
    IntVector,
    float_matrix,
    int_vector,
    read_only,
)
from samabench.core.constants import StopReason, TellRule
from samabench.core.initial_design import InitialDesign
from samabench.core.optimizer import Optimizer
from samabench.core.problem import Problem
from samabench.core.records import MeasurementRecord
from samabench.core.run_writer import RunStatus, RunWriter
from samabench.core.search_space import SearchSpace
from samabench.core.strategy import (
    GenerationView,
    ModelManagementStrategy,
    OptimizerDeclarations,
    RunState,
    Selection,
)
from samabench.errors import (
    ContractError,
    IssueCode,
    OutputError,
    component_errors,
)
from samabench.managed.evaluation import evaluate_candidates
from samabench.managed.prediction_log import PredictionLog
from samabench.managed.training_controller import SurrogateTrainingController


@dataclass(frozen=True, slots=True, eq=False)
class _Generation:
    """One generation of candidates, and what the strategy decided about it.

    Args:
        rows: The proposed candidates, one per row.
        predictions: What the strategy sees: the predicted fitness of each row, or its
            score times -1. It is ``None`` without a surrogate.
        selected: The positions of the rows to evaluate, in ascending order. It is empty
            if the generation receives only predictions.
        tell: Which rows the optimizer is told about.
    """

    rows: FloatMatrix
    predictions: FloatVector | None
    selected: IntVector
    tell: TellRule


class ManagedAlgorithm:
    """Runs an optimizer and evaluates the candidates that the strategy selects.

    It is the only part of a run that calls the problem, so every evaluation is counted
    and stored. What components return is checked before it is used.

    Args:
        problem: The problem to optimize.
        space: The search space that all components share.
        initial_design: Chooses the candidates of the first iteration.
        optimizer: Proposes the candidates of all later iterations.
        strategy: Decides which of these candidates are evaluated. It gets predictions
            only if there is a training controller.
        declarations: What is known about the optimizer.
        evaluation_budget: The most objective evaluations the run may make, at least the
            size of the initial design.
        training_controller: Looks after the surrogate, or ``None`` for a run without
            one.
    """

    def __init__(
        self,
        *,
        problem: Problem,
        space: SearchSpace,
        initial_design: InitialDesign,
        optimizer: Optimizer,
        strategy: ModelManagementStrategy,
        declarations: OptimizerDeclarations,
        evaluation_budget: int,
        training_controller: SurrogateTrainingController | None = None,
    ) -> None:
        self._problem = problem
        self._space = space
        self._initial_design = initial_design
        self._optimizer = optimizer
        self._strategy = strategy
        self._declarations = declarations
        self._evaluation_budget = evaluation_budget
        self._training_controller = training_controller
        self._archive = MeasuredArchive(problem.objective_direction)
        self._prediction_log = PredictionLog()
        self._started = False
        self._completed_iterations = 0
        self._diagnostics: dict[str, object] | None = None
        self._evaluation_seconds = 0.0

    @property
    def status(self) -> RunStatus:
        """The progress so far. It can also be read after a failure."""
        controller = self._training_controller
        return RunStatus(
            completed_iterations=self._completed_iterations,
            objective_evaluations=self._archive.count,
            evaluation_budget=self._evaluation_budget,
            best=self._archive.best,
            optimizer_diagnostics=self._diagnostics,
            evaluation_seconds=self._evaluation_seconds,
            surrogate_fits=controller.surrogate_fits if controller else None,
            surrogate_seconds=controller.surrogate_seconds if controller else None,
        )

    def run(self, writer: RunWriter) -> StopReason:
        """Evaluate the initial design, then iterate until the budget is used.

        An iteration starts only if all its evaluations still fit into the budget, so a
        few evaluations can stay unused.

        Args:
            writer: Receives each measurement as soon as it is made, each fit of the
                surrogate, the predictions of each iteration, and the status after each
                iteration.

        Returns:
            Why the run ended.

        Raises:
            ComponentError: If a component raises an error.
            ContractError: If a component returns something invalid, or this method is
                called a second time.
            ObjectiveError: If an objective evaluation fails.
            OutputError: If the writer cannot save something.
        """
        if self._started:
            raise _contract_error("a managed algorithm can run only once")
        self._started = True
        self._run_initial_design(writer)
        while self._run_iteration(writer):
            pass
        return StopReason.BUDGET

    def _run_initial_design(self, writer: RunWriter) -> None:
        """Do the first iteration: evaluate the initial design.

        The optimizer is told only the best candidates, as many as it proposes at a time.

        Args:
            writer: Receives the measurements and the status.
        """
        with component_errors("the initial design"):
            size = self._initial_design.size
            proposed = self._initial_design.generate(self._space)
        candidates = self._checked(proposed, size, "the initial design")
        records = evaluate_candidates(
            self._problem,
            candidates,
            1,
            self._archive,
            writer.measurement,
            self._add_seconds,
        )
        records.sort(key=lambda record: (record.fitness, record.evaluation_id))
        best = records[: self._declarations.batch_size]
        candidates = read_only(np.array([record.candidate for record in best]))
        self._complete_iteration(candidates, _fitness(best), writer)

    def _run_iteration(self, writer: RunWriter) -> bool:
        """Do one later iteration, if the budget allows it.

        Args:
            writer: Receives the measurements, the fit of the surrogate, the predictions
                and the status.

        Returns:
            Whether the iteration was done.
        """
        state = RunState(
            iteration=self._completed_iterations + 1,
            remaining_budget=self._evaluation_budget - self._archive.count,
            declarations=self._declarations,
            archive_view=self._archive.view(),
        )
        with component_errors("the strategy's required_evaluations"):
            required = self._strategy.required_evaluations(state)
        if isinstance(required, bool) or not isinstance(required, int) or required < 1:
            raise _contract_error(
                f"the strategy requires {required!r} evaluations, not a whole number "
                "from 1"
            )
        if required > state.remaining_budget:
            return False
        try:
            chosen = self._choose_candidates(state, required, writer)
            candidates = read_only(chosen.rows[chosen.selected])
            fitness = self._evaluate(
                candidates, chosen.selected, state.iteration, writer
            )
        except Exception as error:
            self._save_predictions_after(error, writer)
            raise
        self._prediction_log.write(writer)
        if chosen.predictions is not None and chosen.tell is TellRule.ALL_ROWS:
            told = chosen.predictions.copy()
            told[chosen.selected] = fitness
            self._complete_iteration(chosen.rows, read_only(told), writer)
        else:
            self._complete_iteration(candidates, fitness, writer)
        return True

    def _choose_candidates(
        self, state: RunState, required: int, writer: RunWriter
    ) -> _Generation:
        """Ask for generations until the strategy selects candidates to evaluate.

        The optimizer is told the predictions of the generations before that one, so it
        can improve its candidates without using the budget.

        Args:
            state: The state of the run before this iteration.
            required: The number of evaluations the strategy asked for.
            writer: Receives the record of the surrogate's fit.

        Returns:
            The last generation, which has selected rows.

        Raises:
            ContractError: If the strategy selects nothing more often than it may.
        """
        number = 1
        while True:
            rows = self._ask()
            if number == 1:
                self._update_surrogate(state.archive_view, rows, writer)
            generation = self._select(state, number, rows, required)
            if generation.predictions is None or len(generation.selected) > 0:
                return generation
            with component_errors("the strategy's max_prediction_generations"):
                limit = self._strategy.max_prediction_generations
                too_many = number > limit
            if too_many:
                raise _contract_error(
                    f"the strategy selected nothing in {number} generations of "
                    f"iteration {state.iteration}, but its limit is {limit}"
                )
            self._tell(rows, generation.predictions)
            number += 1

    def _select(
        self, state: RunState, number: int, rows: FloatMatrix, required: int
    ) -> _Generation:
        """Predict one generation and let the strategy select from it.

        Args:
            state: The state of the run before this iteration.
            number: The number of the generation within the iteration, from 1.
            rows: The candidates of the generation.
            required: The number of evaluations the strategy asked for.

        Raises:
            ContractError: If the selection is invalid, or the optimizer would be told
                scores as if they were fitness.
        """
        predictions = self._predict(state.iteration, number, rows)
        view = GenerationView(
            iteration=state.iteration,
            generation=number,
            rows=rows,
            predictions=predictions,
            groups=self._groups(len(rows)),
            remaining_budget=state.remaining_budget,
            archive_view=state.archive_view,
        )
        with component_errors("the strategy's select"):
            selection = self._strategy.select(view)
        if selection.tell is TellRule.ALL_ROWS and self._predicts_scores:
            raise _contract_error(
                "the strategy wants the optimizer to be told predictions, but the "
                "surrogate returns scores, which are no fitness values"
            )
        selected = _selected_rows(
            selection, len(rows), required, predicted=predictions is not None
        )
        return _Generation(rows, predictions, selected, selection.tell)

    def _evaluate(
        self,
        candidates: FloatMatrix,
        selected: IntVector,
        iteration: int,
        writer: RunWriter,
    ) -> FloatVector:
        """Evaluate the selected candidates and link their predictions to the results.

        Args:
            candidates: The selected candidates, one per row, read-only.
            selected: Their positions in the generation.
            iteration: The current iteration, from 1.
            writer: Receives the measurements.

        Returns:
            The measured fitness of each candidate, read-only.
        """
        before = self._archive.count
        try:
            records = evaluate_candidates(
                self._problem,
                candidates,
                iteration,
                self._archive,
                writer.measurement,
                self._add_seconds,
            )
        finally:
            # If one evaluation fails, the others still have results.
            made = self._archive.records[before:]
            self._prediction_log.link(selected, made)
        return _fitness(records)

    def _add_seconds(self, seconds: float) -> None:
        """Add the time of one evaluation to the total.

        Args:
            seconds: How long it took.
        """
        self._evaluation_seconds += seconds

    def _save_predictions_after(self, error: Exception, writer: RunWriter) -> None:
        """Save the predictions of an iteration that failed.

        If that fails too, a note on the error says so.

        Args:
            error: What made the iteration fail.
            writer: Receives the predictions.
        """
        try:
            self._prediction_log.write(writer)
        except OutputError as secondary:
            error.add_note(f"the last predictions were not written: {secondary}")

    def _ask(self) -> FloatMatrix:
        """Ask the optimizer for the next generation and check it.

        Returns:
            One candidate per row, all inside the search space.
        """
        count = self._declarations.rows_per_ask
        with component_errors("the optimizer's ask"):
            if count == self._declarations.batch_size:
                proposed = self._optimizer.ask()
            else:
                proposed = self._optimizer.ask(count)
        return self._checked(proposed, count, "the optimizer's proposal")

    def _update_surrogate(
        self, archive_view: ArchiveView, rows: FloatMatrix, writer: RunWriter
    ) -> None:
        """Fit the surrogate, if there is one and a fit is due.

        Args:
            archive_view: All measurements made so far.
            rows: The candidates that are predicted next.
            writer: Receives the record of the fit, also if it was skipped.
        """
        if self._training_controller is None:
            return
        record = self._training_controller.update_if_due(
            archive_view, self._completed_iterations, rows
        )
        if record is not None:
            writer.surrogate_update(record)

    def _predict(
        self, iteration: int, generation: int, rows: FloatMatrix
    ) -> FloatVector | None:
        """Predict how good a generation is, and keep the predictions for the writer.

        Args:
            iteration: The current iteration, from 1.
            generation: The number of the generation within the iteration, from 1.
            rows: The candidates of the generation.

        Returns:
            One value per candidate, where lower is better: the predicted fitness, or the
            score times -1. It is ``None`` without a surrogate.
        """
        controller = self._training_controller
        if controller is None:
            return None
        predictions = controller.predict(rows)
        current_fit = controller.surrogate_fits.done - 1
        self._prediction_log.add(
            iteration,
            generation,
            rows,
            predictions,
            current_fit,
            are_scores=self._predicts_scores,
        )
        return read_only(-predictions) if self._predicts_scores else predictions

    @property
    def _predicts_scores(self) -> bool:
        """Whether the run has a surrogate that returns scores."""
        controller = self._training_controller
        return controller is not None and controller.predicts_scores

    def _groups(self, count: int) -> tuple[IntVector, IntVector] | None:
        """Ask the optimizer which of its last candidates belong together.

        Args:
            count: The number of these candidates.

        Returns:
            The group number of each candidate and the quota of each group, or ``None``
            if the optimizer does not group its candidates.
        """
        if self._declarations.group_quota_total is None:
            return None
        with component_errors("the optimizer's candidate_groups"):
            groups, quotas = self._optimizer.candidate_groups()
        return (
            int_vector(groups, "the optimizer's group numbers", size=count),
            int_vector(quotas, "the optimizer's group quotas"),
        )

    def _checked(self, proposed: object, count: int, source: str) -> FloatMatrix:
        """Copy proposed candidates into a matrix, or refuse them.

        Args:
            proposed: What the component returned.
            count: The number of candidates there have to be.
            source: Which component proposed them, for the error message.

        Raises:
            ContractError: If it is not a matrix of that many candidates, or one of them
                lies outside the search space.
        """
        candidates = float_matrix(
            proposed, source, rows=count, columns=self._space.dimension
        )
        with component_errors("the search space"):
            inside = self._space.contains(candidates)
        if not inside.all():
            outside = int(np.argmin(inside))
            raise _contract_error(
                f"{source} has a candidate outside the search space: candidate "
                f"{outside} {candidates[outside].tolist()}"
            )
        return candidates

    def _complete_iteration(
        self, candidates: FloatMatrix, fitness: FloatVector, writer: RunWriter
    ) -> None:
        """Tell the optimizer about candidates and count the iteration.

        Args:
            candidates: The candidates the optimizer learns about, read-only.
            fitness: The measured or predicted fitness of each, read-only.
            writer: Receives the status.
        """
        self._tell(candidates, fitness)
        self._completed_iterations += 1
        with component_errors("the optimizer's diagnostics"):
            self._diagnostics = self._optimizer.diagnostics()
        writer.iteration_completed(self.status)

    def _tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
        """Tell the optimizer about candidates.

        Args:
            candidates: The candidates the optimizer learns about, read-only.
            fitness: The measured or predicted fitness of each, read-only.
        """
        with component_errors("the optimizer's tell"):
            self._optimizer.tell(candidates, fitness)


def _fitness(records: Sequence[MeasurementRecord]) -> FloatVector:
    """Collect the fitness of measurements in a read-only vector.

    Args:
        records: The measurements.
    """
    return read_only(np.array([record.fitness for record in records]))


def _selected_rows(
    selection: Selection, count: int, required: int, *, predicted: bool
) -> IntVector:
    """Check which rows of a generation a strategy selected.

    Args:
        selection: What the strategy decided.
        count: The number of rows in the generation.
        required: The number of evaluations the strategy asked for.
        predicted: Whether the rows have predictions.

    Returns:
        The positions of the selected rows, in ascending order. There are none if the
        generation receives only predictions.

    Raises:
        ContractError: If a position is not in the generation or is repeated, their
            number is not the required one, or the optimizer would be told about a row
            that has neither a measurement nor a prediction.
    """
    rows = np.unique(int_vector(selection.evaluate, "the strategy's selection"))
    if len(rows) != len(selection.evaluate) or np.any((rows < 0) | (rows >= count)):
        raise _contract_error(
            f"the strategy selected rows {np.asarray(selection.evaluate).tolist()} of a "
            f"generation with {count} rows"
        )
    if predicted and selection.tell is TellRule.ALL_ROWS and len(rows) == 0:
        return rows
    if len(rows) != required:
        raise _contract_error(
            f"the strategy selected {len(rows)} rows after requiring {required}"
        )
    if selection.tell is TellRule.ALL_ROWS and not predicted and len(rows) != count:
        raise _contract_error(
            "the strategy wants the optimizer to be told about rows that have neither a "
            "measurement nor a prediction"
        )
    return rows


def _contract_error(message: str) -> ContractError:
    """Build the error for a component that breaks the rules of its interface.

    Args:
        message: What it did wrong.
    """
    return ContractError(IssueCode.INTERNAL_CONTRACT_ERROR, message)
