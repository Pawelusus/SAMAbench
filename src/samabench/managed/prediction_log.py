"""Collects the predictions of an iteration until they are written."""

from collections.abc import Sequence
from dataclasses import replace

from samabench.core.arrays import FloatMatrix, FloatVector, IntVector
from samabench.core.records import MeasurementRecord, PredictionRecord
from samabench.core.run_writer import RunWriter


class PredictionLog:
    """Keeps the predictions of the current iteration until they are written.

    A record says which evaluation its candidate received. This is only known at the end
    of the iteration, so the records cannot be written earlier.
    """

    def __init__(self) -> None:
        self._records: list[PredictionRecord] = []
        self._written = 0

    def add(
        self,
        iteration: int,
        generation: int,
        candidates: FloatMatrix,
        predictions: FloatVector,
        surrogate_update_index: int,
        *,
        are_scores: bool,
    ) -> None:
        """Keep the predictions of one generation.

        Args:
            iteration: The current iteration, from 1.
            generation: The number of the generation within the iteration, from 1.
            candidates: The candidates of the generation, one per row, read-only.
            predictions: The predicted fitness of each candidate, or its score.
            surrogate_update_index: The ``update_index`` of the fit that produced the
                model.
            are_scores: Whether the predictions are scores.
        """
        first_id = self._written + len(self._records) + 1
        self._records.extend(
            PredictionRecord(
                prediction_id=first_id + position,
                iteration=iteration,
                generation=generation,
                position=position,
                candidate=candidate,
                predicted_fitness=None if are_scores else float(predictions[position]),
                predicted_score=float(predictions[position]) if are_scores else None,
                surrogate_update_index=surrogate_update_index,
                evaluation_id=None,
            )
            for position, candidate in enumerate(candidates)
        )

    def link(
        self, selected: IntVector, measurements: Sequence[MeasurementRecord]
    ) -> None:
        """Note which candidates of the last generation were evaluated.

        They are matched by position, because a generation can hold equal candidates.

        Args:
            selected: The positions of the candidates selected for evaluation.
            measurements: The measurements of these candidates. Some can be missing.
        """
        ids = {int(selected[m.batch_position]): m.evaluation_id for m in measurements}
        last = max((record.generation for record in self._records), default=0)
        self._records = [
            replace(record, evaluation_id=ids.get(record.position))
            if record.generation == last
            else record
            for record in self._records
        ]

    def write(self, writer: RunWriter) -> None:
        """Hand all kept predictions to the writer, if there are any, and forget them.

        Args:
            writer: Saves the predictions.
        """
        records, self._records = self._records, []
        self._written += len(records)
        if records:
            writer.predictions(records)
