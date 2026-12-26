"""The registries, filled with the components SAMAbench ships."""

from samabench.errors import IssueCode
from samabench.optimizers.random_search import RandomSearch, create_random_search
from samabench.problems.sphere import Sphere, create_sphere
from samabench.registry.core import Registry
from samabench.spaces.continuous import ContinuousBox, create_continuous_box

spaces: Registry[ContinuousBox] = Registry(IssueCode.UNKNOWN_SPACE)
spaces.register("continuous_box", example={"lower": [-1.0], "upper": [1.0]})(
    create_continuous_box
)
problems: Registry[Sphere] = Registry(IssueCode.UNKNOWN_PROBLEM)
problems.register("sphere", example={})(create_sphere)
optimizers: Registry[RandomSearch] = Registry(IssueCode.UNKNOWN_OPTIMIZER)
optimizers.register("random_search", example={"batch_size": 2})(create_random_search)
