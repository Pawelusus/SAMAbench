import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import samabench
from samabench.core.surrogate import SurrogateMetadata
from samabench.errors import OutputError
from samabench.output.atomic import atomic_json
from samabench.runner.provenance import collect_provenance, complete_provenance
from samabench.runner.seeding import ROLES, role_streams

CONFIG = {"experiment": {"seed": 7, "name": "zażółć"}, "schema_version": 1}


def collect(config: dict[str, object] = CONFIG) -> dict[str, Any]:
    return collect_provenance(config, role_streams(7))


def run_python(code: str, **environment: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **environment},
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def test_every_field_is_present() -> None:
    content = collect()
    assert set(content) == {
        "schema",
        "kind",
        "experiment",
        "software",
        "surrogate",
        "hardware",
        "threads",
    }
    experiment = content["experiment"]
    assert set(experiment) == {
        "config_sha256",
        "seed",
        "streams",
        "source",
        "started_utc",
        "ended_utc",
    }
    assert experiment["ended_utc"] is None
    assert set(experiment["source"]) == {"git_commit", "uncommitted_changes"}
    assert set(experiment["streams"]) == set(ROLES)
    for role, stream in role_streams(7).items():
        recorded = experiment["streams"][role]
        assert recorded == {"spawn_key": list(stream.spawn_key), "seed": stream.seed}
    assert set(content["software"]) == {"python", "packages"}
    assert set(content["software"]["python"]) == {"version", "implementation"}
    packages = content["software"]["packages"]
    assert {"samabench", "numpy", "scipy", "scikit-learn"} <= set(packages)
    hardware = {"os", "kernel", "cpu_model", "cpu_count", "gpu"}
    assert set(content["hardware"]) == hardware
    assert content["threads"]["blas"]


def test_surrogate_is_described_by_its_metadata() -> None:
    assert collect()["surrogate"] is None
    metadata = SurrogateMetadata(
        "forest", "small", "2", "numpy", "cpu", "float32", True
    )
    content = collect_provenance(CONFIG, role_streams(7), metadata)
    assert content["surrogate"] == {
        "family": "forest",
        "model_id": "small",
        "revision": "2",
        "backend": "numpy",
        "device": "cpu",
        "precision": "float32",
        "uses_in_context_learning": True,
    }


def test_config_hash_depends_on_content_and_not_on_key_order() -> None:
    def config_hash(config: dict[str, object]) -> str:
        return str(collect(config)["experiment"]["config_sha256"])

    reordered = dict(reversed(CONFIG.items()))
    assert config_hash(reordered) == config_hash(CONFIG)
    assert config_hash({**CONFIG, "schema_version": 2}) != config_hash(CONFIG)


def test_only_thread_settings_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOME_ACCESS_TOKEN", "very-secret-value")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    content = collect()
    assert content["threads"]["OMP_NUM_THREADS"] == "1"
    assert content["threads"]["MKL_NUM_THREADS"] is None
    assert "very-secret-value" not in json.dumps(content)


def test_installed_copy_does_not_report_the_surrounding_repository(
    tmp_path: Path,
) -> None:
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    commit = ["-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x"]
    subprocess.run([*git, *commit], check=True)
    package = Path(samabench.__file__).parent
    shutil.copytree(package, tmp_path / "installed" / "samabench")
    code = """
import json, samabench
from samabench.runner.provenance import collect_provenance
content = collect_provenance({"experiment": {"seed": 1}}, {})
print(json.dumps([samabench.__file__, content["experiment"]["source"]]))
"""
    output = run_python(code, PYTHONPATH=str(tmp_path / "installed"))
    location, source = json.loads(output)
    assert location.startswith(str(tmp_path))
    assert source == {"git_commit": None, "uncommitted_changes": None}


def test_completing_adds_only_the_end_time(tmp_path: Path) -> None:
    before = collect()
    atomic_json(tmp_path / "provenance.json", before)
    complete_provenance(tmp_path)
    after = json.loads((tmp_path / "provenance.json").read_text())
    assert after["experiment"].pop("ended_utc") is not None
    del before["experiment"]["ended_utc"]
    assert after == json.loads(json.dumps(before))


def test_completing_a_missing_file_is_an_output_error(tmp_path: Path) -> None:
    with pytest.raises(OutputError):
        complete_provenance(tmp_path)
