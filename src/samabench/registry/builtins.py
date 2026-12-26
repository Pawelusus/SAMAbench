"""One registry per role, for the components in SAMAbench's own packages."""

from typing import TYPE_CHECKING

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
optimizers: Registry["RandomSearch"] = Registry(
    "samabench.optimizers", IssueCode.UNKNOWN_OPTIMIZER
)
