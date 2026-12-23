import json
from pathlib import Path
from typing import Any


def config(
    path: Path, out: Path, iterations: int = 5, interval: int | None = 2
) -> dict[str, Any]:
    d = {
        "schema_version": 1,
        "experiment": {
            "name": "test",
            "seed": 7,
            "iterations": iterations,
            "snapshot_interval": interval,
            "output_dir": str(out),
        },
        "space": {
            "name": "continuous_box",
            "parameters": {"lower": [-1, -1], "upper": [1, 1]},
        },
        "problem": {"name": "sphere", "parameters": {}},
        "optimizer": {"name": "random_search", "parameters": {"batch_size": 1}},
    }
    path.write_text(json.dumps(d))
    return d
