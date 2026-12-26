import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from samabench.app import run_from_config
from samabench.core.constants import ObjectiveDirection
from tests.helpers import config, make_runner

EXAMPLE = Path(__file__).parents[2] / "examples" / "sphere_random_search.json"


def test_schedule_paths_and_contents(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    out = tmp_path / "out"
    config(p, out, 5, 2)
    s = run_from_config(p)
    assert sorted(x.name for x in (out / "snapshots").iterdir()) == [
        "snapshot-000002.json",
        "snapshot-000004.json",
    ]
    final = json.loads((out / "final.json").read_text())
    snap = json.loads((out / "snapshots" / "snapshot-000002.json").read_text())
    assert (
        final["kind"] == "final"
        and snap["kind"] == "periodic"
        and snap["results_file"] == "evaluations.jsonl"
    )
    assert (
        len((out / "evaluations.jsonl").read_text().splitlines()) == 5
        and s.objective_evaluations == 5
    )


def test_provenance_describes_the_run(tmp_path: Path) -> None:
    out = tmp_path / "out"
    config(tmp_path / "c.json", out)
    run_from_config(tmp_path / "c.json")
    experiment = json.loads((out / "provenance.json").read_text())["experiment"]
    assert experiment["seed"] == 7
    assert experiment["started_utc"] < experiment["ended_utc"]


def test_final_boundary_coexists(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    out = tmp_path / "out"
    config(p, out, 4, 2)
    run_from_config(p)
    assert (out / "snapshots" / "snapshot-000004.json").exists() and (
        out / "final.json"
    ).exists()


def test_disabled_periodic(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    out = tmp_path / "out"
    config(p, out, 3, None)
    run_from_config(p)
    assert not (out / "snapshots").exists() and (out / "final.json").exists()


def test_reruns_write_identical_evaluations(tmp_path: Path) -> None:
    ps = []
    for name in ("a", "b"):
        p = tmp_path / f"{name}.json"
        out = tmp_path / name
        data = json.loads(EXAMPLE.read_text())
        data["experiment"]["output_dir"] = str(out)
        p.write_text(json.dumps(data))
        run_from_config(p)
        ps.append((out / "evaluations.jsonl").read_text())
    assert ps[0] == ps[1]


class FirstCoordinate:
    identity = "first_coordinate"
    objective_direction = ObjectiveDirection.MAXIMIZE

    def evaluate_batch(
        self, candidates: Sequence[Sequence[float]]
    ) -> tuple[float, ...]:
        return tuple(candidate[0] for candidate in candidates)


def test_maximizing_problem_reports_its_largest_objective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, out = make_runner(
        tmp_path / "c.json", FirstCoordinate(), budget=20, batch_size=5
    )
    told: list[float] = []
    monkeypatch.setattr(
        runner.optimizer, "tell", lambda candidates, fitness: told.extend(fitness)
    )
    summary = runner.run()
    lines = (out / "evaluations.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    objectives = [record["objective"] for record in records]
    assert objectives == [record["candidate"][0] for record in records]
    assert told == [record["fitness"] for record in records]
    assert told == [-objective for objective in objectives]
    assert summary.best_objective == max(objectives)
    final = json.loads((out / "final.json").read_text())
    assert final["progress"]["best_measured"]["objective"] == max(objectives)
    assert final["experiment"]["objective_direction"] == "maximize"
