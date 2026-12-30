import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from samabench import run_experiment
from samabench.analysis import read_runs
from samabench.batch import export_coco
from samabench.errors import ComparisonError, ConfigurationError, OutputError
from tests.helpers import config, named, write_run

pytest.importorskip("cocoex", reason="needs samabench[coco]")

# The names of the folders for the two setups of these tests.
ONE, TWO = (f"none-baseline-none-random_search-batch_size-{size}" for size in (1, 2))


def run_bbob(folder: Path, instance: int, batch_size: int = 1, seed: int = 1) -> Path:
    """Make a short run on function 21 with 2 variables."""
    folder.parent.mkdir(exist_ok=True)
    data = config(folder.parent / "config.json", folder)
    del data["space"]
    data["experiment"]["seed"] = seed
    data["optimizer"] = named("random_search", batch_size=batch_size)
    data["problem"] = named("bbob", function=21, dimension=2, instance=instance)
    run_experiment(data)
    return folder


def best_of(run: Path) -> Any:
    """Read the best value of a run from its own files."""
    final = json.loads((run / "final.json").read_text())
    return final["progress"]["best_measured"]["objective"]


def test_every_setup_gets_a_folder_with_all_its_instances(tmp_path: Path) -> None:
    instances = (31, 1, 6)
    runs = {
        size: {i: run_bbob(tmp_path / f"runs/{size}-{i}", i, size) for i in instances}
        for size in (1, 2)
    }
    output = tmp_path / "with a space"
    result = export_coco(read_runs(tmp_path / "runs"), output)
    assert [folder for folder, _ in result.folders] == [output / ONE, output / TWO]
    assert (result.refused, result.notes) == ((), ())
    for (folder, exported), own in zip(result.folders, runs.values(), strict=True):
        assert [run.folder for run in exported] == [own[1], own[6], own[31]]
        info = (folder / "bbobexp_f21.info").read_text()
        assert info.startswith("suite = 'bbob', funcId = 21, DIM = 2, ")
        assert [part.split(":")[0] for part in info.split(", ")[-3:]] == [
            "1",
            "6",
            "31",
        ]
        # Each run begins with a line of headings, and its last line has the best value.
        data = (folder / "data_f21/bbobexp_f21_DIM2.dat").read_text()
        best = [float(run.splitlines()[-1].split()[2]) for run in data.split("%")[1:]]
        assert best == pytest.approx([best_of(own[i]) for i in (1, 6, 31)], rel=1e-9)


def test_run_with_another_value_is_refused(tmp_path: Path) -> None:
    good, changed = (run_bbob(tmp_path / f"runs/{i}", i) for i in (1, 2))
    rows = [json.loads(line) for line in (changed / "evaluations.jsonl").open()]
    rows[3]["objective"] += 1e-6
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (changed / "evaluations.jsonl").write_text(text)
    result = export_coco(read_runs(tmp_path / "runs"), tmp_path / "coco")
    ((_, exported),) = result.folders
    assert [run.folder for run in exported] == [good]
    ((folder, reason),) = result.refused
    assert folder == changed
    assert reason.startswith(f"evaluation 4 is {rows[3]['objective']} in the file, but")


def test_other_and_unusable_runs_are_left_out(tmp_path: Path) -> None:
    shutil.copytree(run_bbob(tmp_path / "runs/good", 1), tmp_path / "runs/copy")
    (run_bbob(tmp_path / "runs/bad", 2) / "final.json").unlink()
    write_run(tmp_path / "other/1")
    write_run(tmp_path / "other/2", seed=2)
    result = export_coco(read_runs(tmp_path), tmp_path / "coco")
    assert result.notes == (
        "Runs found more than once, but counted once: 1",
        "Left out: 2 runs on other problems (sphere)",
        f"Left out: 1 run\n   {tmp_path / 'runs/bad'}: unfinished",
    )
    with pytest.raises(ComparisonError, match="no finished run on the problem bbob"):
        export_coco(read_runs(tmp_path / "other"), tmp_path / "nothing")
    assert not (tmp_path / "nothing").exists()


def test_uneven_setups_are_named(tmp_path: Path) -> None:
    for instance in (1, 2, 3, 5):
        run_bbob(tmp_path / f"runs/one-{instance}", instance)
    run_bbob(tmp_path / "runs/one-again", 2, seed=2)
    run_bbob(tmp_path / "runs/two", 1, batch_size=2)
    result = export_coco(read_runs(tmp_path / "runs"), tmp_path / "coco")
    assert result.notes == (
        "Uneven:\n"
        f"   {ONE} has 1 to 2 runs on each instance of f21 d2\n"
        f"   {TWO} has no run on f21 d2, instance 2-3, 5",
    )


def test_output_folder_has_to_be_empty(tmp_path: Path) -> None:
    run_bbob(tmp_path / "runs/1", 1)
    output = tmp_path / "coco"
    output.mkdir()
    (output / "mine").touch()
    with pytest.raises(ConfigurationError, match="is not empty"):
        export_coco(read_runs(tmp_path / "runs"), output)
    assert [file.name for file in output.iterdir()] == ["mine"]


def test_folder_that_cannot_be_created_is_an_error(tmp_path: Path) -> None:
    run_bbob(tmp_path / "runs/1", 1)
    (tmp_path / "file").touch()
    # Without a check of our own, COCO would end the whole process here.
    with pytest.raises(OutputError, match="failed to create"):
        export_coco(read_runs(tmp_path / "runs"), tmp_path / "file" / "coco")
