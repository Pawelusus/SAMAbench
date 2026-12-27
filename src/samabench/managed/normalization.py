"""Scales candidates and fitness values for the surrogate, and predictions back."""

from dataclasses import dataclass

from samabench.core.arrays import FloatMatrix, FloatVector, read_only
from samabench.core.constants import FeatureNormalization, TargetNormalization
from samabench.core.search_space import SearchSpace
from samabench.errors import component_errors


@dataclass(frozen=True, slots=True)
class FitnessScale:
    """The scaling of the fitness values in one fit.

    Args:
        kind: How the values are scaled.
        mean: What is subtracted from each value, or ``None`` if nothing is scaled.
        std: What it is then divided by, or ``None`` if nothing is scaled.
    """

    kind: TargetNormalization
    mean: float | None
    std: float | None

    def scale(self, fitness: FloatVector) -> FloatVector:
        """Turn fitness values into the values that the surrogate learns.

        Args:
            fitness: The fitness of each selected measurement.
        """
        if self.mean is None or self.std is None:
            return fitness
        return read_only((fitness - self.mean) / self.std)

    def restore(self, predictions: FloatVector) -> FloatVector:
        """Turn what the surrogate predicts back into fitness; this undoes ``scale``.

        Args:
            predictions: What the surrogate predicted for each candidate.
        """
        if self.mean is None or self.std is None:
            return predictions
        return read_only(predictions * self.std + self.mean)


@dataclass(frozen=True, slots=True)
class Normalization:
    """What a run scales for the surrogate.

    Args:
        features: How candidates are described to it.
        targets: How fitness values are scaled for it.
    """

    features: FeatureNormalization
    targets: TargetNormalization

    def to_features(self, candidates: FloatMatrix, space: SearchSpace) -> FloatMatrix:
        """Describe candidates to the surrogate.

        Args:
            candidates: One candidate per row, all inside the space.
            space: The run's search space.

        Returns:
            One row of features per candidate.
        """
        if self.features is FeatureNormalization.IDENTITY:
            return candidates
        with component_errors("the search space's to_features"):
            return space.to_features(candidates)

    def fitness_scale(self, fitness: FloatVector) -> FitnessScale:
        """Choose the scaling of the fitness values for one fit.

        Args:
            fitness: The fitness of each selected measurement, at least one.
        """
        if self.targets is TargetNormalization.IDENTITY:
            return FitnessScale(self.targets, None, None)
        # Equal values have a standard deviation of 0, which cannot be divided by.
        std = float(fitness.std()) or 1.0
        return FitnessScale(self.targets, float(fitness.mean()), std)
