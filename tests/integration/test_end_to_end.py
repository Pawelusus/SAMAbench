import json
from pathlib import Path

from samabench.app import run_from_config
from tests.helpers import config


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


def test_deterministic_sequences(tmp_path: Path) -> None:
    ps = []
    for name in ("a", "b"):
        p = tmp_path / f"{name}.json"
        out = tmp_path / name
        config(p, out, 6, None)
        run_from_config(p)
        ps.append((out / "evaluations.jsonl").read_text())
    assert ps[0] == ps[1]
