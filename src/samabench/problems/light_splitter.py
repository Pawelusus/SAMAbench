"""The splitter problem: divide light between two strips and lose little of it."""

from collections.abc import Callable
from functools import cache, partial
from tempfile import TemporaryDirectory
from typing import Any, Final

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems

# All lengths are in micrometres. The splitter is described by its width at 13 places,
# from its start to its end.
_WIDTHS = 13
_NARROWEST, _WIDEST = 0.4, 1.6
_LENGTH = 2.0
# A smooth curve through the widths can swing below them, but not below this.
_THINNEST = 0.1
_POINTS_BETWEEN_WIDTHS = 10
# The strip in front of the splitter, and the two behind it with the gap between them.
_STRIP, _GAP = 0.5, 0.2
_BEFORE, _AFTER = 1.0, 1.6
# What is simulated above the middle of the splitter. The margin around it swallows light.
_HEIGHT, _MARGIN = 2.0, 0.8
_CELL = 0.05
# Where the light starts, and where it is measured behind the splitter.
_SOURCE, _DETECTOR = _MARGIN + 0.2, _MARGIN + _BEFORE + _LENGTH + 1.3
_WAVELENGTHS = (1.50, 1.55, 1.60)
# How much slower light is than in empty space: in a silicon layer of 220 nanometres
# between glass, and in the glass. Both hold for the middle wavelength.
_SILICON, _GLASS = 2.848, 1.444
# Long enough for the light to pass. If it is too short, the loss is wrong.
_FEMTOSECONDS = 400.0


class LightSplitter:
    """Minimizes how much light gets lost where one strip of silicon becomes two.

    The value is the loss in decibels, averaged over three wavelengths. With 0, all light
    arrives in the two strips, and with 3, half of it.

    Args:
        simulate: Gets the upper edge of the splitter, one point per row: how far it is
            behind the start and above the middle, in micrometres. It returns the share
            of the light that arrives, for each wavelength.
    """

    identity = "light_splitter"
    objective_direction = ObjectiveDirection.MINIMIZE
    dimension = _WIDTHS
    space_replaceable = False

    def __init__(self, simulate: Callable[[FloatMatrix], FloatVector]) -> None:
        # Imported here, because loading it would slow down every start of the library.
        from scipy.interpolate import CubicSpline

        self._simulate: Final = simulate
        self._spline: Final = CubicSpline

    @property
    def default_space(self) -> ComponentConfig:
        """The same bounds for every width."""
        return ComponentConfig(
            "continuous_space",
            {"lower": [_NARROWEST] * _WIDTHS, "upper": [_WIDEST] * _WIDTHS},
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
        places = np.linspace(0, _LENGTH, _WIDTHS)
        along = np.linspace(0, _LENGTH, (_WIDTHS - 1) * _POINTS_BETWEEN_WIDTHS + 1)
        smooth = np.maximum(self._spline(places, widths)(along), _THINNEST)
        return np.column_stack((along, smooth / 2))


def _simulate(beamz: Any, edge: FloatMatrix) -> FloatVector:
    """Send a pulse of light through the splitter and measure what arrives.

    Args:
        beamz: The package BeamZ.
        edge: The upper edge of the splitter, as ``LightSplitter`` describes it.

    Returns:
        The share of the light that arrives in the two strips, for each wavelength.
    """
    um = beamz.um
    start = _MARGIN + _BEFORE
    end = start + _LENGTH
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
    chip += strip(end, length, _GAP / 2, _GAP / 2 + _STRIP)

    # Light is sent and measured in the form in which the strips guide it.
    guided = beamz.ModeSpec(polarization="te")
    across = (0, _HEIGHT * um, um)
    middle = beamz.LIGHT_SPEED / (_WAVELENGTHS[1] * um)
    simulation = beamz.Simulation(
        design=chip,
        resolution=_CELL * um,
        run_time=_FEMTOSECONDS * 1e-15,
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
                center=(_DETECTOR * um, _HEIGHT / 2 * um, 0),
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
def create_light_splitter() -> LightSplitter:
    """Build ``light_splitter``."""
    import beamz
    import jax

    # On a graphics card, the last digits of a value could differ.
    jax.config.update("jax_platforms", "cpu")
    # BeamZ compiles its program again for every splitter, which takes longer than the
    # simulation. JAX finds the finished program in this folder.
    jax.config.update("jax_compilation_cache_dir", _compiled_programs().name)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    return LightSplitter(partial(_simulate, beamz))
