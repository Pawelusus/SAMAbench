"""What a surrogate offers to a run."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from samabench.core.arrays import BoolVector, FloatMatrix, FloatVector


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


class BaseSurrogate(ABC):
    """What all surrogates have in common.

    A surrogate inherits from one of its two kinds, ``SurrogateModel`` or
    ``ClassificationSurrogateModel``.
    """

    @property
    @abstractmethod
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""

    @property
    @abstractmethod
    def settings(self) -> dict[str, object]:
        """Every setting of its model by name, also those that no config can change.

        They are saved in ``provenance.json``, so JSON has to be able to hold them. A run
        reads them after ``prepare``.
        """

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


class SurrogateModel(BaseSurrogate):
    """The base class of surrogates that predict fitness.

    Such a surrogate learns the fitness of measured candidates and predicts it for
    others.
    """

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


class ClassificationSurrogateModel(BaseSurrogate):
    """The base class of surrogates that only tell good candidates from bad ones.

    Such a surrogate learns which measured candidates are good and gives others a score.
    The run decides which ones are good, anew for every fit.

    Args:
        good_share: The share of the measurements that count as good in a fit, greater
            than 0 and less than 1.

    Raises:
        ValueError: If the share is not between 0 and 1.
    """

    def __init__(self, good_share: float) -> None:
        if not 0 < good_share < 1:
            raise ValueError("good_share must be greater than 0 and less than 1")
        self._good_share = good_share

    @property
    def good_share(self) -> float:
        """The share of the measurements that count as good in a fit."""
        return self._good_share

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements it can be fitted to: a good one and a bad one."""
        return 2

    @abstractmethod
    def fit(self, X: FloatMatrix, good: BoolVector) -> None:
        """Learn from measurements and forget all earlier ones.

        Args:
            X: The features of the candidates, one row per candidate.
            good: Whether each candidate is good. There is at least one of each kind.
        """

    @abstractmethod
    def score(self, X: FloatMatrix) -> FloatVector:
        """Say how likely other candidates are to be good.

        Args:
            X: Their features, one row per candidate.

        Returns:
            One finite score per row; higher is better. Only the order of the scores
            counts, so they can have any scale.
        """


class InContextSurrogateModel(BaseSurrogate):
    """What surrogates that learn in context have in addition.

    Such a model is already trained. ``fit`` only stores the measurements, and the model
    reads them again for every prediction. A surrogate inherits from this class and from
    one of the two kinds of surrogates.
    """

    @property
    @abstractmethod
    def maximum_context_size(self) -> int:
        """The most measurements it can store."""

    @property
    @abstractmethod
    def context_size(self) -> int:
        """The number of measurements it stores now."""


def estimator_settings(estimator: Any) -> dict[str, object]:
    """List the settings of a model with the interface of scikit-learn.

    Args:
        estimator: The model, fitted or not.

    Returns:
        Every setting by its name in the model's own library. ``model_path`` is left out:
        it is a folder on this computer, and ``metadata`` names the file.
    """
    settings: dict[str, object] = estimator.get_params(deep=False)
    return {name: settings[name] for name in settings if name != "model_path"}
