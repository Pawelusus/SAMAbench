"""What a surrogate offers to a run."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from samabench.core.arrays import FloatMatrix, FloatVector


@dataclass(frozen=True, slots=True)
class SurrogateMetadata:
    """Which model a surrogate uses and how it is run, for ``provenance.json``.

    Args:
        family: The kind of model.
        model_id: The exact model, for example the name of its weight file.
        revision: The version of that model, or of the package that provides it.
        backend: The package that does the calculations.
        device: What they run on, for example ``cpu``.
        precision: The kind of numbers they use.
        uses_in_context_learning: Whether the surrogate stores the measurements instead
            of training on them. Exactly the subclasses of ``InContextSurrogateModel``
            do.
    """

    family: str
    model_id: str
    revision: str
    backend: str
    device: str
    precision: str
    uses_in_context_learning: bool


class SurrogateModel(ABC):
    """The base class of every surrogate.

    A surrogate learns the fitness of measured candidates and predicts it for others.
    """

    @property
    @abstractmethod
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements it can be fitted to, 1 unless overridden."""
        return 1

    def prepare(self) -> None:  # noqa: B027  # most surrogates need no preparation
        """Get ready for a run, for example by loading a weight file.

        It is called once, before a run writes its first file.
        """

    def unusable_rows(self, X: FloatMatrix) -> str | None:
        """Say why it cannot be fitted to these rows.

        Args:
            X: The features of the candidates, one row per candidate.

        Returns:
            The reason, or ``None`` if the rows can be used, which is the answer unless
            this method is overridden.
        """
        return None

    @abstractmethod
    def fit(self, X: FloatMatrix, y: FloatVector) -> None:
        """Learn from measurements and forget all earlier ones.

        Args:
            X: The features of the candidates, one row per candidate.
            y: The value to learn for each row; lower is better.
        """

    @abstractmethod
    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict the values of other candidates.

        Args:
            X: Their features, one row per candidate.

        Returns:
            One finite value per row, on the scale of the values it was fitted to.
        """


class InContextSurrogateModel(SurrogateModel):
    """The base class of surrogates that learn in context.

    Such a model is already trained. ``fit`` only stores the measurements, and the model
    reads them again for every prediction.
    """

    @property
    @abstractmethod
    def maximum_context_size(self) -> int:
        """The most measurements it can store."""

    @property
    @abstractmethod
    def context_size(self) -> int:
        """The number of measurements it stores now."""
