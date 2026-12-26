"""The managed algorithm: runs the optimizer within the evaluation budget."""

from collections.abc import Sequence

import numpy as np

from samabench.archive.measured import MeasuredArchive
from samabench.core.arrays import FloatMatrix, float_matrix, read_only
from samabench.core.initial_design import InitialDesign
from samabench.core.optimizer import Optimizer
from samabench.core.problem import Problem
from samabench.core.records import MeasurementRecord
from samabench.core.run_writer import RunStatus, RunWriter
from samabench.core.search_space import SearchSpace
from samabench.core.strategy import OptimizerDeclarations
from samabench.errors import ContractError, IssueCode, component_errors
from samabench.managed.evaluation import evaluate_candidates


class ManagedAlgorithm:
    """Runs an optimizer and gives its candidates objective evaluations.

    It is the only part of a run that calls the problem, so every evaluation is counted
    and stored. What components return is checked before it is used.

    Args:
        problem: The problem to optimize.
        space: The search space that all components share.
        initial_design: Chooses the candidates of the first iteration.
        optimizer: Proposes the candidates of all later iterations.
        declarations: What is known about the optimizer.
        evaluation_budget: The most objective evaluations the run may make, at least the
            size of the initial design.
    """

    def __init__(
        self,
        *,
        problem: Problem,
        space: SearchSpace,
        initial_design: InitialDesign,
        optimizer: Optimizer,
        declarations: OptimizerDeclarations,
        evaluation_budget: int,
    ) -> None:
        self._problem = problem
        self._space = space
        self._initial_design = initial_design
        self._optimizer = optimizer
        self._declarations = declarations
        self._evaluation_budget = evaluation_budget
        self._archive = MeasuredArchive(problem.objective_direction)
        self._started = False
        self._completed_iterations = 0
        self._diagnostics: dict[str, object] | None = None

    @property
    def status(self) -> RunStatus:
        """The progress so far. It can also be read after a failure."""
        return RunStatus(
            completed_iterations=self._completed_iterations,
            objective_evaluations=self._archive.count,
            evaluation_budget=self._evaluation_budget,
            best=self._archive.best,
            optimizer_diagnostics=self._diagnostics,
            surrogate_fits=None,
            surrogate_seconds=None,
        )

    def run(self, writer: RunWriter) -> None:
        """Evaluate the initial design and tell the optimizer about it.

        Args:
            writer: Receives each measurement as soon as it is made, and the status
                after each iteration.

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
            self._problem, candidates, 1, self._archive, writer
        )
        records.sort(key=lambda record: (record.fitness, record.evaluation_id))
        self._complete_iteration(records[: self._declarations.batch_size], writer)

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
        self, told: Sequence[MeasurementRecord], writer: RunWriter
    ) -> None:
        """Tell the optimizer about measurements and count the iteration.

        Args:
            told: The measurements the optimizer learns about.
            writer: Receives the status.
        """
        candidates = read_only(np.array([record.candidate for record in told]))
        fitness = read_only(np.array([record.fitness for record in told]))
        with component_errors("the optimizer's tell"):
            self._optimizer.tell(candidates, fitness)
        self._completed_iterations += 1
        with component_errors("the optimizer's diagnostics"):
            self._diagnostics = self._optimizer.diagnostics()
        writer.iteration_completed(self.status)


def _contract_error(message: str) -> ContractError:
    """Build the error for a component that breaks the rules of its interface.

    Args:
        message: What it did wrong.
    """
    return ContractError(IssueCode.INTERNAL_CONTRACT_ERROR, message)
