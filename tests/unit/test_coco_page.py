import re
from base64 import b64decode
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from samabench import run_experiment
from samabench.analysis import read_runs
from samabench.batch import compare_coco, export_coco
from samabench.errors import ComparisonError
from tests.helpers import config, named

pytest.importorskip("cocoex", reason="needs samabench[coco]")
cocopp = pytest.importorskip("cocopp", reason="needs samabench[coco]")


def run_bbob(folder: Path, instance: int, *, batch: int, design: int = 1) -> None:
    """Make a short run on function 21 with 2 variables."""
    folder.parent.mkdir(exist_ok=True)
    data = config(folder.parent / "config.json", folder, budget=40)
    del data["space"]
    data["experiment"]["seed"] = batch
    data["initial_design"] = named("uniform", size=design)
    data["optimizer"] = named("random_search", batch_size=batch)
    data["problem"] = named("bbob", function=21, dimension=2, instance=instance)
    run_experiment(data)


def rows_of(page: str) -> list[list[str]]:
    """Read the table with the best values from a page."""
    table = page.split("Best values</h3>")[1].split("</table>")[0]
    rows = re.findall("<tr>(.*?)</tr>", table, re.DOTALL)
    return [re.findall("<t[hd]>(.*?)</t[hd]>", row) for row in rows]


def pictures_of(page: str) -> list[str]:
    """Read the pictures of a page."""
    return [b64decode(data).decode() for data in re.findall(r'base64,([^"]+)"', page)]


def test_page_has_the_numbers_of_all_runs_and_needs_no_other_file(
    tmp_path: Path,
) -> None:
    for instance in (1, 2, 4):
        for batch in (1, 2):
            run_bbob(tmp_path / f"runs/{batch}-{instance}", instance, batch=batch)
        run_bbob(tmp_path / f"more/{instance}", instance, batch=3)
    ((folder, _),) = export_coco(
        read_runs(tmp_path / "more"), tmp_path / "coco"
    ).folders
    other = folder.rename(folder.with_name("R&D"))
    settings = dict(vars(cocopp.genericsettings))

    found = read_runs(tmp_path / "runs")
    result = compare_coco(found, tmp_path / "new/page.html", published=[other])

    assert vars(cocopp.genericsettings) == settings
    assert (result.pictures, result.remarks()) == (1, [])
    page = result.output.read_text(encoding="utf-8")
    head, *rows = rows_of(page)
    assert head == ["Place", "Setup", "Runs", "Instances", *(f"After {n}" for n in (10, 20, 40))]  # fmt: skip
    assert [row[0] for row in rows] == ["1", "2", "3"]
    assert [float(row[-1]) for row in rows] == sorted(float(row[-1]) for row in rows)
    shown = {row[1]: row[2:] for row in rows}
    names = {"random_search(batch_size=1)", "random_search(batch_size=2)"}
    assert shown.keys() == {*names, "R&amp;D (published)"}
    runs = read_runs(tmp_path).runs
    for name, size in zip(sorted(shown), (3, 1, 2), strict=True):
        assert shown[name][:2] == ["3", "1-2, 4"]
        own = [
            run for run in runs if run.setup.optimizer.parameters["batch_size"] == size
        ]
        for column, evaluations in enumerate((10, 20, 40), start=2):
            # With batches of 2, a run ends one evaluation early and keeps its last value.
            median = np.median([run.best_objectives[:evaluations][-1] for run in own])
            assert float(shown[name][column]) == pytest.approx(median, rel=0.006)
    # The picture is wider than COCO makes it, so that the names fit.
    width = re.search(r'viewBox="0 0 ([0-9.]+) ', pictures_of(page)[0])
    assert width and float(width[1]) > 72 * cocopp.genericsettings.figsize[0] + 20
    # COCO's own table has the full names too.
    for name in shown:
        assert f">{name}</th>" in page
    assert not re.findall(r"""(?:src|href)=["'](?!#|data:)[^"']*""", page)
    assert set(re.findall('href="#([^"]+)"', page)) <= set(
        re.findall('id="([^"]+)"', page)
    )


def test_setups_in_a_picture_differ_in_one_part_and_keep_their_colour(
    tmp_path: Path,
) -> None:
    for batch, design in ((1, 1), (1, 2), (2, 2)):
        run_bbob(tmp_path / f"runs/{batch}-{design}", 1, batch=batch, design=design)
    page = tmp_path / "page.html"
    parts = ["optimizer", "initial_design"]
    result = compare_coco(read_runs(tmp_path / "runs"), page, by=parts)
    text = page.read_text(encoding="utf-8")
    assert re.findall('<section id="f21-d2-[0-9]"><h3>(.*?)</h3>', text) == [
        "uniform(size=1)",
        "uniform(size=2)",
        "random_search(batch_size=1)",
        "random_search(batch_size=2)",
    ]
    assert result.pictures == 4
    first, second = (cocopp.genericsettings.line_styles[i]["color"] for i in (0, 1))
    used = [(first in picture, second in picture) for picture in pictures_of(text)]
    assert used == [(True, False), (True, True), (True, True), (False, True)]


def test_what_is_missing_is_named_on_the_page(tmp_path: Path) -> None:
    run_bbob(tmp_path / "runs/1", 1, batch=1)
    other = tmp_path / "other"
    data = config(tmp_path / "config.json", tmp_path / "third", budget=10)
    del data["space"]
    data["problem"] = named("bbob", function=3, dimension=2, instance=1)
    run_experiment(data)
    ((folder, _),) = export_coco(read_runs(tmp_path / "third"), other).folders
    page = tmp_path / "page.html"
    result = compare_coco(read_runs(tmp_path / "runs"), page, published=[folder])
    missing = f"No results:\n   {folder.name} (published): f21, 2 variables"
    assert result.notes == (missing,)
    assert str(result) == f"Wrote 1 picture to {page}\n\n{missing}"
    assert missing in page.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"published": ["none"]}, "none is neither a folder nor the name of one"),
        ({"published": ["two"]}, r"It fits 1/two\.tgz, 2/two\.tgz"),
        ({"published": ["one"]}, r"cannot get 1/one\.tgz: no connection"),
        ({"by": ["surrogate"]}, "all chosen runs have the same surrogate"),
        ({"by": ["colour"]}, "'colour' is none of surrogate, strategy"),
        ({"output": "page.pdf"}, r"has to end in \.html, not page\.pdf"),
    ],
)
def test_what_cannot_be_compared_is_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    message: str,
) -> None:
    def get(name: str) -> str:
        raise OSError("no connection")

    names = ("1/one.tgz", "1/two.tgz", "2/two.tgz")
    archive = SimpleNamespace(
        get=get, find=lambda text: [n for n in names if text in n]
    )
    monkeypatch.setattr(cocopp.archives, "bbob", archive)
    for batch in (1, 2):
        run_bbob(tmp_path / f"runs/{batch}", 1, batch=batch)
    output = tmp_path / options.pop("output", "page.html")
    with pytest.raises(ComparisonError, match=message):
        compare_coco(read_runs(tmp_path / "runs"), output, **options)
    assert not output.exists()
