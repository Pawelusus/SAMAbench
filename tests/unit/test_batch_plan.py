import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from samabench.batch.plan import PlannedRun, find_configs, plan_runs, split_finished
from samabench.errors import ConfigurationError, IssueCode
from tests.helpers import config


def write(folder: Path, file: str, **experiment: Any) -> Path:
    """Write a config file with other settings of the experiment."""
    path = folder / file
    data = config(path, folder / "unused")
    data["experiment"] |= experiment
    path.write_text(json.dumps(data))
    return path


def plan(
    folder: Path, seeds: Iterable[int] | None = None, only: str = ""
) -> list[PlannedRun]:
    return plan_runs(folder, seeds, folder / "out", only)


def folders(runs: Iterable[PlannedRun]) -> list[str]:
    return ["/".join(run.folder.parts[-2:]) for run in runs]


def finish(run: PlannedRun) -> None:
    """Write the files of a finished run that decide whether it is skipped."""
    run.folder.mkdir(parents=True)
    (run.folder / "final.json").write_text("{}")
    saved = json.dumps(run.resolved_config)
    (run.folder / "resolved-config.json").write_text(saved)


def test_every_config_runs_with_the_first_seed_before_the_second(
    tmp_path: Path,
) -> None:
    write(tmp_path, "b.json", name="second")
    write(tmp_path, "a.json", name="first")
    runs = plan(tmp_path, seeds=[3, 1, 3])
    expected = ["first/seed-3", "second/seed-3", "first/seed-1", "second/seed-1"]
    assert folders(runs) == expected
    assert runs[0].config["experiment"]["seed"] == 3
    assert runs[0].config["experiment"]["output_dir"] == str(runs[0].folder)


def test_without_seeds_each_config_runs_with_its_own(tmp_path: Path) -> None:
    write(tmp_path, "a.json", name="same", seed=5)
    write(tmp_path, "b.json", name="same", seed=2)
    assert folders(plan(tmp_path)) == ["same/seed-2", "same/seed-5"]


def test_only_the_experiments_with_the_text_in_their_name_run(tmp_path: Path) -> None:
    write(tmp_path, "a.json", name="sphere_ga")
    write(tmp_path, "b.json", name="sphere_de")
    assert folders(plan(tmp_path, only="_de")) == ["sphere_de/seed-7"]
    with pytest.raises(ConfigurationError, match="'ackley'"):
        plan(tmp_path, only="ackley")


def test_folder_means_only_the_configs_directly_in_it(tmp_path: Path) -> None:
    (tmp_path / "more").mkdir()
    inner = write(tmp_path / "more", "inner.json")
    with pytest.raises(ConfigurationError, match="no .json files"):
        find_configs(tmp_path)
    outer = write(tmp_path, "outer.json")
    assert find_configs([tmp_path, inner, outer]) == [outer, inner]


@pytest.mark.parametrize("seeds", [None, [1]])
def test_two_runs_in_one_folder_are_refused(
    tmp_path: Path, seeds: list[int] | None
) -> None:
    write(tmp_path, "a.json", name="same")
    write(tmp_path, "b.json", name="same")
    with pytest.raises(ConfigurationError, match="a.json and .*b.json"):
        plan(tmp_path, seeds)


@pytest.mark.parametrize("name", ["a/b", "..", ".", ".lock", "a\0b"])
def test_name_that_cannot_be_a_folder_is_refused(tmp_path: Path, name: str) -> None:
    write(tmp_path, "a.json", name=name)
    with pytest.raises(ConfigurationError, match="a.json: experiment.name"):
        plan(tmp_path)


@pytest.mark.parametrize(
    "experiment,seeds,code",
    [
        ({"evaluation_budget": 0}, [1], IssueCode.INVALID_EVALUATION_BUDGET),
        ({}, [1, -1], IssueCode.INVALID_SEED),
        ({}, [], IssueCode.INVALID_SEED),
    ],
)
def test_invalid_config_or_seed_is_refused(
    tmp_path: Path, experiment: dict[str, Any], seeds: list[int], code: IssueCode
) -> None:
    write(tmp_path, "a.json", **experiment)
    with pytest.raises(ConfigurationError) as caught:
        plan(tmp_path, seeds)
    assert caught.value.code is code


def test_components_that_do_not_fit_together_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    data = config(path, tmp_path)
    data["initial_design"]["parameters"]["size"] = 6
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigurationError, match="a.json: the initial design"):
        plan(tmp_path)


def test_finished_run_is_kept_after_its_folder_was_moved(tmp_path: Path) -> None:
    file = write(tmp_path, "a.json")
    for run in plan_runs(file, [1], tmp_path / "before", ""):
        finish(run)
    (tmp_path / "before").rename(tmp_path / "out")
    finished, left = split_finished(plan(tmp_path, seeds=[1, 2]))
    assert (folders(finished), folders(left)) == (["test/seed-1"], ["test/seed-2"])


def test_finished_run_with_other_settings_is_refused(tmp_path: Path) -> None:
    write(tmp_path, "a.json")
    (run,) = plan(tmp_path)
    finish(run)
    saved = json.loads((run.folder / "resolved-config.json").read_text())
    saved["experiment"]["evaluation_budget"] = 9
    del saved["problem"]["parameters"]["dimension"]
    (run.folder / "resolved-config.json").write_text(json.dumps(saved))
    with pytest.raises(ConfigurationError) as caught:
        split_finished([run])
    message = str(caught.value)
    assert str(run.folder) in message
    assert (
        "experiment.evaluation_budget is 9 in the finished run and 5 in the config; "
        "problem.parameters.dimension is missing in the finished run and 2 in the config"
    ) in message


def test_finished_run_whose_settings_cannot_be_read_is_refused(tmp_path: Path) -> None:
    write(tmp_path, "a.json")
    (run,) = plan(tmp_path)
    finish(run)
    (run.folder / "resolved-config.json").write_text("{")
    with pytest.raises(ConfigurationError, match="no readable resolved-config.json"):
        split_finished([run])
