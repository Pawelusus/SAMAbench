import os
from dataclasses import replace
from pathlib import Path

import pytest

from samabench.core.arrays import float_vector
from samabench.core.constants import SurrogateUpdateMode, SurrogateUpdateReason
from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)
from samabench.errors import IssueCode, OutputError
from samabench.output.evaluations import EvaluationWriter
from samabench.output.jsonl import JsonlWriter
from samabench.output.predictions import PredictionWriter
from samabench.output.surrogate_updates import SurrogateUpdateWriter

MEASUREMENT = MeasurementRecord(
    evaluation_id=21,
    iteration=2,
    batch_position=0,
    candidate=float_vector([0.5, -2.0], "the candidate"),
    objective=4.25,
    fitness=-4.25,
)
MEASUREMENT_LINE = (
    '{"batch_position":0,"candidate":[0.5,-2.0],"evaluation_id":21,'
    '"fitness":-4.25,"iteration":2,"objective":4.25}\n'
)


def test_measurement_line(tmp_path: Path) -> None:
    path = tmp_path / "new folder" / "evaluations.jsonl"
    writer = EvaluationWriter(path)
    writer.append([MEASUREMENT, MEASUREMENT])
    writer.append([MEASUREMENT])
    assert path.read_text(encoding="utf-8") == MEASUREMENT_LINE * 3


def test_prediction_lines(tmp_path: Path) -> None:
    measured = PredictionRecord(
        prediction_id=1,
        iteration=2,
        generation=1,
        position=0,
        candidate=float_vector([0.5, 1.25], "the candidate"),
        predicted_fitness=1.5,
        predicted_score=None,
        surrogate_update_index=0,
        evaluation_id=21,
    )
    scored = replace(
        measured,
        prediction_id=2,
        position=1,
        predicted_fitness=None,
        predicted_score=0.75,
        evaluation_id=None,
    )
    path = tmp_path / "predictions.jsonl"
    PredictionWriter(path).append([measured, scored])
    assert path.read_text(encoding="utf-8") == (
        '{"candidate":[0.5,1.25],"evaluation_id":21,"generation":1,"iteration":2,'
        '"position":0,"predicted_fitness":1.5,"predicted_score":null,"prediction_id":1,'
        '"surrogate_update_index":0}\n'
        '{"candidate":[0.5,1.25],"evaluation_id":null,"generation":1,"iteration":2,'
        '"position":1,"predicted_fitness":null,"predicted_score":0.75,"prediction_id":2,'
        '"surrogate_update_index":0}\n'
    )


def test_surrogate_update_lines(tmp_path: Path) -> None:
    fitted = SurrogateUpdateRecord(
        update_index=0,
        iteration=2,
        completed_iterations=1,
        objective_evaluations=20,
        mode=SurrogateUpdateMode.INITIAL_FIT,
        reason=SurrogateUpdateReason.INITIALIZATION,
        skip_cause=None,
        selected_rows=2,
        evaluation_ids=(19, 20),
        data_hash="sha256:9f2c",
        features="unit_cube",
        targets={"kind": "standard", "mean": 12.5, "std": 4.0},
        fit_seconds=0.25,
    )
    skipped = SurrogateUpdateRecord(
        update_index=None,
        iteration=14,
        completed_iterations=13,
        objective_evaluations=80,
        mode=SurrogateUpdateMode.SKIPPED,
        reason=SurrogateUpdateReason.EVERY_ITERATION,
        skip_cause="too few distinct rows",
        selected_rows=2,
        evaluation_ids=(79, 80),
        data_hash="sha256:41d0",
        features="unit_cube",
        targets=None,
        fit_seconds=None,
    )
    path = tmp_path / "surrogate-updates.jsonl"
    SurrogateUpdateWriter(path).append([fitted, skipped])
    assert path.read_text(encoding="utf-8") == (
        '{"completed_iterations":1,"data_hash":"sha256:9f2c","evaluation_ids":[19,20],'
        '"features":"unit_cube","fit_seconds":0.25,"iteration":2,"mode":"initial_fit",'
        '"objective_evaluations":20,"reason":"initialization","selected_rows":2,'
        '"skip_cause":null,"targets":{"kind":"standard","mean":12.5,"std":4.0},'
        '"update_index":0}\n'
        '{"completed_iterations":13,"data_hash":"sha256:41d0","evaluation_ids":[79,80],'
        '"features":"unit_cube","fit_seconds":null,"iteration":14,"mode":"skipped",'
        '"objective_evaluations":80,"reason":"every_iteration","selected_rows":2,'
        '"skip_cause":"too few distinct rows","targets":null,"update_index":null}\n'
    )


def test_row_that_cannot_be_converted_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    with pytest.raises(OutputError) as caught:
        JsonlWriter(path).append([{"valid": 1}, {"invalid": object()}])
    assert caught.value.code is IssueCode.OUTPUT_ERROR
    assert not path.exists()


def test_folder_that_cannot_be_created_is_an_output_error(tmp_path: Path) -> None:
    (tmp_path / "file").touch()
    with pytest.raises(OutputError) as caught:
        JsonlWriter(tmp_path / "file" / "rows.jsonl").append([{"valid": 1}])
    assert caught.value.code is IssueCode.OUTPUT_ERROR


def test_sync_forces_the_written_file_to_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = JsonlWriter(tmp_path / "rows.jsonl")
    writer.append([{"valid": 1}])
    synced: list[os.stat_result] = []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(os.fstat(fd)))
    writer.sync()
    assert [stat.st_ino for stat in synced] == [writer.path.stat().st_ino]
    assert writer.path.read_text(encoding="utf-8") == '{"valid":1}\n'
