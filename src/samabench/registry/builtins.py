"""One registry per role, for the components in SAMAbench's own packages."""

from typing import TYPE_CHECKING

from samabench.core.initial_design import InitialDesign
from samabench.core.strategy import ModelManagementStrategy
from samabench.errors import IssueCode
from samabench.registry.core import Registry

if TYPE_CHECKING:  # these modules import this one to register themselves
    from samabench.optimizers.random_search import RandomSearch
    from samabench.problems.sphere import Sphere
    from samabench.spaces.continuous import ContinuousBox

spaces: Registry["ContinuousBox"] = Registry(
    "samabench.spaces", IssueCode.UNKNOWN_SPACE
)
problems: Registry["Sphere"] = Registry("samabench.problems", IssueCode.UNKNOWN_PROBLEM)
initial_designs: Registry[InitialDesign] = Registry(
    "samabench.initial_designs", IssueCode.UNKNOWN_INITIAL_DESIGN
)
optimizers: Registry["RandomSearch"] = Registry(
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
