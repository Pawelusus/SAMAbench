"""The splitter problem: divide light between two strips and lose little of it."""

from collections.abc import Callable
from functools import cache, partial
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Final

import numpy as np
from pydantic import Field

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems

Widths = Annotated[int, Field(ge=2)]
Length = Annotated[float, Field(gt=0)]
# With less, half of the gap would be smaller than one square of the simulation. With more,
# even the widest splitter would not reach the outer edges of the two strips.
Gap = Annotated[float, Field(ge=0.1, le=0.6)]

# All lengths are in micrometres. The splitter is described by its width at some places,
# from its start to its end.
_NARROWEST, _WIDEST = 0.4, 1.6
# A smooth curve through the widths can swing below them, but not below this.
_THINNEST = 0.1
_POINTS_BETWEEN_WIDTHS = 10
# How wide all strips are, and how much of them is simulated in front of the splitter
# and behind it.
_STRIP, _BEFORE, _AFTER = 0.5, 1.0, 1.6
# What is simulated above the middle of the splitter. The margin around it swallows light.
_HEIGHT, _MARGIN = 2.0, 0.8
_CELL = 0.05
# Where the light starts, and how far behind the splitter it is measured.
_SOURCE, _DETECTOR = _MARGIN + 0.2, 1.3
_WAVELENGTHS = (1.50, 1.55, 1.60)
# How much slower light is than in empty space: in a silicon layer of 220 nanometres
# between glass, and in the glass. Both hold for the middle wavelength.
_SILICON, _GLASS = 2.848, 1.444
# Long enough for the light to pass: at least the first number, and the second one for each
# micrometre of the splitter. If the time is too short, the loss is wrong.
_FEMTOSECONDS, _FEMTOSECONDS_PER_UM = 400.0, 200.0


class LightSplitter:
    """Minimizes how much light gets lost where one strip of silicon becomes two.

    The value is the loss in decibels, averaged over three wavelengths. With 0, all light
    arrives in the two strips, and with 3, half of it.

    Args:
        widths: At how many places the splitter gets a width. Each one is a variable.
        length: How long the splitter is, in micrometres.
        simulate: Gets the upper edge of the splitter, one point per row: how far it is
            behind the start and above the middle, in micrometres. It returns the share
            of the light that arrives, for each wavelength.
    """

    identity = "light_splitter"
    objective_direction = ObjectiveDirection.MINIMIZE
    space_replaceable = False

    def __init__(
        self,
        widths: int,
        length: float,
        simulate: Callable[[FloatMatrix], FloatVector],
    ) -> None:
        # Imported here, because loading it would slow down every start of the library.
        from scipy.interpolate import CubicSpline

        self.dimension: Final = widths
        self._length: Final = length
        self._simulate: Final = simulate
        self._spline: Final = CubicSpline

    @property
    def default_space(self) -> ComponentConfig:
        """The same bounds for every width."""
        return ComponentConfig(
            "continuous_space",
            {
                "lower": [_NARROWEST] * self.dimension,
                "upper": [_WIDEST] * self.dimension,
            },
        )

    def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
        """Simulate one splitter after the other.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        return tuple(map(self._evaluate, X))

    def _evaluate(self, candidate: FloatVector) -> float:
        """Calculate the value of one candidate.

        Args:
            candidate: The widths from the start to the end of the splitter.
        """
        arriving = self._simulate(self._edge(candidate))
        return float(-10 * np.log10(arriving).mean())

    def _edge(self, widths: FloatVector) -> FloatMatrix:
        """Draw a smooth curve through the widths.

        Args:
            widths: The widths from the start to the end of the splitter.

        Returns:
            The upper edge of the splitter, as ``simulate`` expects it.
        """
        places = np.linspace(0, self._length, self.dimension)
        points = (self.dimension - 1) * _POINTS_BETWEEN_WIDTHS + 1
        along = np.linspace(0, self._length, points)
        smooth = np.maximum(self._spline(places, widths)(along), _THINNEST)
        return np.column_stack((along, smooth / 2))


def _simulate(beamz: Any, gap: float, edge: FloatMatrix) -> FloatVector:
    """Send a pulse of light through the splitter and measure what arrives.

    Args:
        beamz: The package BeamZ.
        gap: How far the two strips are apart, in micrometres.
        edge: The upper edge of the splitter, as ``LightSplitter`` describes it.

    Returns:
        The share of the light that arrives in the two strips, for each wavelength.
    """
    um = beamz.um
    start = _MARGIN + _BEFORE
    splitter = float(edge[-1, 0])
    end = start + splitter
    length = end + _AFTER + _MARGIN
    silicon = beamz.Material(permittivity=_SILICON**2)

    def strip(left: float, right: float, bottom: float, top: float) -> Any:
        """Describe a straight piece of silicon.

        Args:
            left: Where it starts.
            right: Where it ends.
            bottom: Its lower edge.
            top: Its upper edge.
        """
        return beamz.Rectangle(
            position=(left * um, bottom * um),
            width=(right - left) * um,
            height=(top - bottom) * um,
            material=silicon,
        )

    # Only the upper half is simulated, because the lower one is its mirror image.
    outline = [(start, 0), *((start + x, y) for x, y in edge), (end, 0)]
    chip = beamz.Design(
        width=length * um,
        height=(_HEIGHT + _MARGIN) * um,
        material=beamz.Material(permittivity=_GLASS**2),
    )
    chip += strip(0, start, 0, _STRIP / 2)
    chip += beamz.Polygon(
        vertices=[(x * um, y * um) for x, y in outline], material=silicon
    )
    chip += strip(end, length, gap / 2, gap / 2 + _STRIP)

    # Light is sent and measured in the form in which the strips guide it.
    guided = beamz.ModeSpec(polarization="te")
    across = (0, _HEIGHT * um, um)
    middle = beamz.LIGHT_SPEED / (_WAVELENGTHS[1] * um)
    femtoseconds = max(_FEMTOSECONDS, _FEMTOSECONDS_PER_UM * splitter)
    simulation = beamz.Simulation(
        design=chip,
        resolution=_CELL * um,
        run_time=femtoseconds * 1e-15,
        polarization="te",
        sources=[
            beamz.ModeSource(
                center=(_SOURCE * um, _HEIGHT / 2 * um, 0),
                size=across,
                direction="+",
                mode_spec=guided,
                source_time=beamz.GaussianPulse(freq0=middle, fwidth=middle / 12),
            )
        ],
        monitors=[
            beamz.ModeMonitor(
                center=((end + _DETECTOR) * um, _HEIGHT / 2 * um, 0),
                size=across,
                freqs=[beamz.LIGHT_SPEED / (length * um) for length in _WAVELENGTHS],
                mode_spec=guided,
                name="arriving",
            )
        ],
        boundaries=[
            # BeamZ's default edge reflects some light, which changes the loss.
            beamz.PML(
                edges=["left", "right", "top"],
                thickness=_MARGIN * um,
                formulation="cpml",
            ),
            # A metal wall sends light back just as the other half would.
            beamz.PEC(edges=["bottom"]),
        ],
    )
    result = simulation.run(backend="jax", performance=False).mode("arriving")
    waves = result.amps.sel(direction="+", mode_index=0).values
    return np.asarray(np.abs(waves) ** 2, dtype=np.float64).ravel()


@cache
def _compiled_programs() -> TemporaryDirectory[str]:
    """Create the folder for what JAX has compiled. It is deleted when Python ends."""
    return TemporaryDirectory(prefix="samabench-jax-")


@problems.register("light_splitter", example={}, extra="splitter")
def create_light_splitter(
    *, widths: Widths = 13, length: Length = 2.0, gap: Gap = 0.2
) -> LightSplitter:
    """Build ``light_splitter``.

    Args:
        widths: At how many places the splitter gets a width, at least 2. Each one is a
            variable.
        length: How long the splitter is, in micrometres.
        gap: How far the two strips behind it are apart, in micrometres, from 0.1 to 0.6.
    """
    import beamz
    import jax

    # On a graphics card, the last digits of a value could differ.
    jax.config.update("jax_platforms", "cpu")
    # BeamZ compiles its program again for every splitter, which takes longer than the
    # simulation. JAX finds the finished program in this folder.
    jax.config.update("jax_compilation_cache_dir", _compiled_programs().name)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    return LightSplitter(widths, length, partial(_simulate, beamz, gap))
