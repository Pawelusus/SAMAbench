import json
from pathlib import Path
from typing import Any

from samabench.core.arrays import float_vector
from samabench.core.constants import SurrogateUpdateMode, SurrogateUpdateReason
from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)
from samabench.output.writers import FileRunWriter

CANDIDATE = float_vector([0.5, -2.0], "the candidate")
MEASUREMENT = MeasurementRecord(21, 3, 1, CANDIDATE, 4.25, -4.25)
PREDICTION = PredictionRecord(1, 3, 1, 0, CANDIDATE, 1.5, 0, 21)
UPDATE = SurrogateUpdateRecord(
    update_index=0,
    iteration=3,
    completed_iterations=2,
    objective_evaluations=20,
    mode=SurrogateUpdateMode.INITIAL_FIT,
    reason=SurrogateUpdateReason.INITIALIZATION,
    skip_cause=None,
    selected_rows=1,
    evaluation_ids=(20,),
    data_hash="sha256:9f2c",
    features="unit_cube",
    targets=None,
    fit_seconds=0.25,
)


def lines(path: Path) -> list[Any]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_record_is_in_its_file_at_once(tmp_path: Path) -> None:
    writer = FileRunWriter(tmp_path)
    for count in (1, 2):
        writer.measurement(MEASUREMENT)
        measurements = lines(tmp_path / "evaluations.jsonl")
        assert [line["evaluation_id"] for line in measurements] == [21] * count
    writer.predictions([PREDICTION, PREDICTION])
    assert len(lines(tmp_path / "predictions.jsonl")) == 2
    writer.surrogate_update(UPDATE)
    assert len(lines(tmp_path / "surrogate-updates.jsonl")) == 1


def test_run_without_a_surrogate_has_no_files_for_it(tmp_path: Path) -> None:
    FileRunWriter(tmp_path).measurement(MEASUREMENT)
    assert [path.name for path in tmp_path.iterdir()] == ["evaluations.jsonl"]
