"""One registry per role, for the components in SAMAbench's own packages."""

from samabench.core.initial_design import InitialDesign
from samabench.core.optimizer import Optimizer
from samabench.core.problem import Problem
from samabench.core.search_space import SearchSpace
from samabench.core.strategy import ModelManagementStrategy
from samabench.errors import IssueCode
from samabench.registry.core import Registry

spaces: Registry[SearchSpace] = Registry("samabench.spaces", IssueCode.UNKNOWN_SPACE)
problems: Registry[Problem] = Registry("samabench.problems", IssueCode.UNKNOWN_PROBLEM)
initial_designs: Registry[InitialDesign] = Registry(
    "samabench.initial_designs", IssueCode.UNKNOWN_INITIAL_DESIGN
)
optimizers: Registry[Optimizer] = Registry(
    "samabench.optimizers", IssueCode.UNKNOWN_OPTIMIZER
)
strategies: Registry[ModelManagementStrategy] = Registry(
    "samabench.strategies", IssueCode.UNKNOWN_STRATEGY
)
# The interfaces of these three roles do not exist yet.
surrogates: Registry[object] = Registry(
    "samabench.surrogates", IssueCode.UNKNOWN_SURROGATE
)
training_strategies: Registry[object] = Registry(
    "samabench.training_strategies", IssueCode.UNKNOWN_TRAINING_STRATEGY
)
archive_managements: Registry[object] = Registry(
    "samabench.archive_management", IssueCode.UNKNOWN_ARCHIVE_MANAGEMENT
)
