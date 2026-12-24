"""How a config names a component."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ComponentConfig:
    """Which component to use, and how to set it up.

    Args:
        name: The name the component is registered under.
        parameters: The component's parameters by name, as in a config file.
    """

    name: str
    parameters: dict[str, Any]
