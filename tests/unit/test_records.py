import os
from pathlib import Path

import pytest

from samabench.core.records import MeasurementRecord
from samabench.errors import IssueCode, OutputError
from samabench.output.evaluations import EvaluationWriter
from samabench.output.jsonl import JsonlWriter

MEASUREMENT = MeasurementRecord(
    evaluation_id=21,
    iteration=2,
    batch_position=0,
    candidate=(0.5, -2.0),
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
