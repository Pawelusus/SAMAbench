"""Draws finished runs next to published results, as a single page for the browser."""

import re
import warnings
from base64 import b64encode
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from html import escape
from importlib.resources import files
from io import BytesIO, StringIO
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np

from samabench.analysis.runs import FoundRuns, Run
from samabench.analysis.setups import PARTS, differing_parts, label_components
from samabench.analysis.tables import count_text, number_text
from samabench.batch.coco_export import (
    CocoExport,
    export_coco,
    function_numbers,
    ranges_text,
)
from samabench.errors import ComparisonError, ComponentError, IssueCode, OutputError

# COCO's older files have values after 199 and 501 evaluations instead of 200 and 500.
_NEAR = 1.01
# The room to the right of the longest name in a picture, in pixels.
_MARGIN = 20

# A function of COCO and its number of variables.
_Place = tuple[int, int]


@dataclass(frozen=True, slots=True)
class CocoPage:
    """What became of the runs. ``str()`` sums it up as text.

    Args:
        output: The file with the page.
        pictures: How many pictures are on it.
        refused: The folders of the runs with other values than COCO calculates, each with
            the reason.
        notes: What to know about the other runs and the published results.
    """

    output: Path
    pictures: int
    refused: tuple[tuple[Path, str], ...]
    notes: tuple[str, ...]

    def __str__(self) -> str:
        """Say where the page is, and what is not on it."""
        written = f"Wrote {count_text(self.pictures, 'picture')} to {self.output}"
        return "\n\n".join([written, *self.remarks()])

    def remarks(self) -> list[str]:
        """Say what is not on the page, one text for each thing."""
        refused = [f"Refused: {folder}\n   {why}" for folder, why in self.refused]
        return [*self.notes, *refused]


@dataclass(frozen=True, slots=True, eq=False)
class _Entry:
    """One setup or one published result.

    Args:
        path: Its folder or archive, which is how COCO calls it.
        name: Its name on the page.
        parts: The names of the parts in which the setups differ. Empty for a published
            result.
        runs: The runs of the setup. Empty for a published result.
        data: What COCO read, by function and number of variables.
    """

    path: str
    name: str
    parts: Mapping[str, str]
    runs: Sequence[Run]
    data: Mapping[_Place, Any]


@dataclass(frozen=True, slots=True, eq=False)
class _Group:
    """What is in one picture.

    Args:
        title: What the setups have in common.
        names: The name of every entry in the picture.
        styles: A number for each of them, which decides its colour. The same name has the
            same number in every group.
    """

    title: str
    names: Mapping[_Entry, str]
    styles: Sequence[int]


def compare_coco(
    found: FoundRuns,
    output: str | Path,
    *,
    published: Sequence[str | Path] = (),
    by: Sequence[str] = (),
) -> CocoPage:
    """Show finished runs on ``bbob`` next to published results, on a single page.

    For every function, the page has a table with the best values, and COCO's own pictures
    and tables. Everything is inside one file, which needs no other file and no connection
    to the internet.

    Args:
        found: The runs, from ``read_runs`` or ``filter_runs``. Those on other problems are
            left out.
        output: The file, whose name ends in ``.html``. An existing one is replaced.
        published: Names of published results, such as ``lmm-CMA-ES_auger``, which COCO
            downloads, or folders with files of COCO.
        by: Parts of the setup, such as ``surrogate``. For each of them there are pictures
            whose setups differ only in this part. By default, it is the first part in which
            any setups differ.

    Returns:
        How many pictures the page has, and what is not on it.

    Raises:
        ComparisonError: If there is nothing to compare, or a published result cannot be
            read.
        ComponentError: If the packages of COCO are missing.
        OutputError: If the file cannot be written.
    """
    output = Path(output)
    if output.suffix != ".html":
        raise ComparisonError(
            f"the name of the page has to end in .html, not {output.name}"
        )
    with _cocopp_settings(), TemporaryDirectory() as folder:
        archives = [_find_published(name) for name in published]
        export = export_coco(found, Path(folder, "files"))
        setups = [runs[0].setup for _, runs in export.folders]
        if not setups:
            raise ComparisonError("COCO confirms the values of none of the runs")
        parts = differing_parts(setups)
        for part in by:
            if part not in PARTS:
                raise ComparisonError(f"{part!r} is none of {', '.join(PARTS)}")
            if part not in parts:
                raise ComparisonError(f"all chosen runs have the same {part}")
        chosen = tuple(dict.fromkeys(by)) or parts[:1]
        entries, notes = _read(export, archives, parts)
        chapters = [
            _write_chapter(place, entries, chosen, Path(folder))
            for place in sorted({place for one in entries for place in one.data})
        ]
    same = [getattr(setups[0], part).name for part in PARTS if part not in parts]
    pictures = sum(number for *_, number in chapters)
    page = CocoPage(output, pictures, export.refused, (*export.notes, *notes))
    template = files("samabench.batch").joinpath("coco_page.html")
    text = Template(template.read_text(encoding="utf-8")).substitute(
        links="\n".join(links for links, *_ in chapters),
        shared=", ".join(name for name in same if name != "none") or "nothing",
        chapters="\n".join(chapter for _, chapter, _ in chapters),
        notes=escape("\n\n".join(page.remarks()) or "Nothing is missing."),
    )
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise OutputError(
            IssueCode.OUTPUT_ERROR, f"failed to write {output}: {exc}"
        ) from exc
    return page


@contextmanager
def _cocopp_settings() -> Iterator[None]:
    """Prepare ``cocopp`` for problems with few evaluations, and keep it quiet.

    Yields:
        Nothing. Afterwards, the settings of ``cocopp`` and matplotlib are as before.

    Raises:
        ComponentError: If ``cocopp`` is not installed, or cannot download its list of
            published results when it is used for the first time.
    """
    with warnings.catch_warnings(), redirect_stdout(StringIO()):
        warnings.simplefilter("ignore")
        try:
            import matplotlib.pyplot as plt
            from cocopp import genericsettings
            from cocopp.compall import pprldmany
        except (ImportError, OSError) as exc:
            raise ComponentError(
                IssueCode.MISSING_OPTIONAL_DEPENDENCY,
                f"the page needs cocopp, which cannot be imported: {exc}. It belongs to "
                "samabench[coco], and at its first use it needs the internet",
            ) from exc
        modules = [genericsettings.__dict__, pprldmany.__dict__]
        before = [dict(names) for names in modules]
        backend = plt.get_backend()
        genericsettings.isExpensive = True
        genericsettings.number_algorithm_names = False
        genericsettings.foreground_algorithm_list = []
        # COCO would cut long names. The open figure is saved with room for them instead.
        pprldmany.save_figure = pprldmany.close_figure = False
        try:
            with plt.rc_context():
                plt.switch_backend("agg")
                yield
        finally:
            plt.switch_backend(backend)
            for names, former in zip(modules, before, strict=True):
                names.update(former)


def _read(
    export: CocoExport, archives: Sequence[str], parts: Sequence[str]
) -> tuple[list[_Entry], list[str]]:
    """Let COCO read the exported files and the published results.

    Args:
        export: The exported runs.
        archives: The paths of the published results.
        parts: The parts in which the setups differ.

    Returns:
        All entries, and which of them have no results on some function.
    """
    import cocopp

    labels = {
        part: label_components(
            getattr(runs[0].setup, part) for _, runs in export.folders
        )
        for part in parts
    }
    names: dict[str, tuple[str, dict[str, str], Sequence[Run]]] = {}
    for folder, runs in export.folders:
        own = {part: labels[part][getattr(runs[0].setup, part)] for part in parts}
        names[str(folder)] = " · ".join(own.values()), own, runs
    for path in archives:
        name = re.sub(r"\.(tgz|tar\.gz|zip)$", "", Path(path).name)
        names[path] = f"{name} (published)", {}, ()
    places = {function_numbers(run)[:2] for _, runs in export.folders for run in runs}
    found = cocopp.load2(
        list(names), keep=lambda one: (one.funcId, one.dim) in places, flat_list=False
    )
    # Because it is not a flat list, it has a dictionary for every number of variables.
    by_dimension = cast("Mapping[int, Any]", found)
    data: dict[str, dict[_Place, Any]] = {path: {} for path in names}
    for dimension, by_path in by_dimension.items():
        for path, functions in by_path.items():
            for function, results in functions.dictByFunc().items():
                data[path][function, dimension] = results
    entries = [_Entry(path, *names[path], data[path]) for path in names]
    missing = [
        f"   {one.name}: {_title(place)}"
        for one in entries
        for place in sorted(places - one.data.keys())
    ]
    return entries, ["\n".join(["No results:", *missing])] if missing else []


def _find_published(wanted: str | Path) -> str:
    """Find a published result, and download it if necessary.

    Args:
        wanted: Its name or a folder.

    Returns:
        The path to its folder or archive.

    Raises:
        ComparisonError: If no published result has that name, if several have, or if it
            cannot be downloaded.
    """
    import cocopp

    if Path(wanted).is_dir():
        return str(wanted)
    archive = vars(cocopp.archives)["bbob"]
    names = archive.find(str(wanted))
    if len(names) != 1 and wanted not in names:
        several = f" It fits {', '.join(names)}" if names else ""
        raise ComparisonError(
            f"{wanted} is neither a folder nor the name of one published result.{several}"
        )
    try:
        return str(archive.get(wanted if wanted in names else names[0]))
    except (OSError, ValueError) as exc:
        raise ComparisonError(f"cannot get {names[0]}: {exc}") from exc


def _write_chapter(
    place: _Place, entries: Sequence[_Entry], by: Sequence[str], folder: Path
) -> tuple[str, str, int]:
    """Write everything about one function.

    Args:
        place: The function and its number of variables.
        entries: All setups and published results.
        by: The parts for which there are pictures.
        folder: A folder for the files of COCO.

    Returns:
        The links to its sections, the chapter itself, and the number of its pictures.
    """
    here = [one for one in entries if place in one.data]
    budgets = [
        run.budget
        for one in here
        for run in one.runs
        if function_numbers(run)[:2] == place
    ]
    title = _title(place)
    name = f"f{place[0]}-d{place[1]}"
    links = [f"<b>{title}</b>", f'<a href="#{name}">Best values</a>']
    end = f"{np.log10(max(budgets) / place[1]):.2g}"
    chapter = [
        f"<h2>{title}</h2>",
        f"<p>The runs of the setups end after {max(budgets)} evaluations. <b>In the pictures, "
        f"this is at {end}</b> on the horizontal axis, and COCO only simulates what is to "
        "the right of it for them.</p>",
        f'<section id="{name}"><h3>Best values</h3>{_table(place, here, min(budgets))}'
        "</section>",
    ]
    number = 0
    for part in by:
        heading = f"By {part.replace('_', ' ')}"
        links.append(f"<i>{heading}</i>")
        chapter.append(f"<h3>{heading}</h3>")
        for group in _groups(here, part):
            number += 1
            picture, table = _draw(group, place, folder)
            shown = escape(group.title)
            links.append(f'<a href="#{name}-{number}">{shown}</a>')
            chapter.append(
                f'<section id="{name}-{number}"><h3>{shown}</h3>'
                f'<img alt="{title}, {shown}" src="data:image/svg+xml;base64,{picture}">'
                f"<details><summary>COCO's table</summary><div>{table}</div></details>"
                "</section>"
            )
    return "\n".join(links), "\n".join(chapter), number


def _groups(entries: Sequence[_Entry], part: str) -> list[_Group]:
    """Divide setups into groups that differ only in one part.

    Args:
        entries: The setups, and the published results, which are added to every group.
        part: The part.
    """
    groups: dict[str, dict[_Entry, str]] = {}
    for one in entries:
        if one.runs:
            title = " · ".join(name for p, name in one.parts.items() if p != part)
            groups.setdefault(title, {})[one] = one.parts[part]
    published = {one: one.name for one in entries if not one.runs}
    every = [name for names in (*groups.values(), published) for name in names.values()]
    numbers = {name: number for number, name in enumerate(dict.fromkeys(every))}
    return [
        _Group(
            title or "All setups",
            names | published,
            [numbers[name] for name in (*names.values(), *published.values())],
        )
        for title, names in groups.items()
    ]


def _table(place: _Place, entries: Sequence[_Entry], budget: int) -> str:
    """Write a table with the median of the best values after some evaluations.

    Args:
        place: The function and its number of variables.
        entries: The setups and published results that have results on it.
        budget: The smallest budget of the setups.
    """
    # COCO's files have values after 1, 2, 5, 10, 20, 50, ... times the number of variables.
    steps = [place[1] * step * 10**zeros for zeros in range(9) for step in (1, 2, 5)]
    evaluations = [step for step in steps if step <= budget][-3:] or [budget]
    rows = []
    for one in entries:
        (data,) = one.data[place]
        # A row has a number of evaluations and the best distance of each run until then.
        until = [data.funvals[data.funvals[:, 0] <= n * _NEAR][-1] for n in evaluations]
        medians = [float(np.median(row[1:])) for row in until]
        instances = [int(number) for number in data.instancenumbers]
        rows.append((medians, one.name, str(len(instances)), ranges_text(instances)))
    rows.sort(key=lambda row: (row[0][-1], row[1]))
    headings = [
        "Place",
        "Setup",
        "Runs",
        "Instances",
        *(f"After {number}" for number in evaluations),
    ]
    lines = [
        [str(at), *map(escape, texts), *(number_text(value, 3) for value in medians)]
        for at, (medians, *texts) in enumerate(rows, start=1)
    ]
    head = "".join(f"<th>{heading}</th>" for heading in headings)
    body = "\n".join(f"<tr><td>{'</td><td>'.join(line)}</td></tr>" for line in lines)
    return (
        '<p><label>Show only setups with these words: <input type="search"></label></p>'
        f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _draw(group: _Group, place: _Place, folder: Path) -> tuple[str, str]:
    """Let COCO draw a picture and write a table.

    Args:
        group: What is in it.
        place: The function and its number of variables.
        folder: Where COCO writes files that nobody needs.

    Returns:
        The picture as SVG in base64, and the table as HTML.
    """
    import matplotlib.pyplot as plt
    from cocopp import genericsettings
    from cocopp.compall import pprldmany, pptables
    from cocopp.toolsdivers import InputArguments

    data = {one.path: one.data[place] for one in group.names}
    genericsettings.main_input_args = InputArguments(data)
    genericsettings.algorithm_names = dict(enumerate(group.names.values()))
    styles = genericsettings.line_styles
    genericsettings.line_styles = [styles[n % len(styles)] for n in group.styles]
    pprldmany.main(data, order=list(data), outputdir=str(folder), info="one")
    genericsettings.line_styles = styles
    picture = _save_figure()
    plt.close()
    # COCO adds its table to this file, above this line, and takes the names as HTML.
    page = folder / f"{genericsettings.pptables_file_name}.html"
    end = f"<!--pptablesHtml_{place[1]}-->"
    page.write_text(end, encoding="utf-8")
    names = map(escape, group.names.values())
    genericsettings.algorithm_names = dict(enumerate(names))
    pptables.main(data, list(data), str(folder), True, str(folder / "commands.tex"))
    return picture, page.read_text().replace(end, "")


def _save_figure() -> str:
    """Save COCO's open figure, wide enough for the longest name.

    Returns:
        The picture as SVG in base64.
    """
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox

    figure = plt.gcf()
    figure.subplots_adjust(bottom=0.135, right=0.783, top=0.92)
    width, height = figure.get_size_inches() * figure.dpi
    boxes = [text.get_window_extent() for text in plt.gca().texts if text.get_text()]
    # COCO also has texts far outside the figure, which nobody can see.
    right = max([width, *(box.x1 for box in boxes if 0 <= box.x0 <= width)])
    area = Bbox([[0, 0], [right + _MARGIN, height]])
    picture = BytesIO()
    figure.savefig(
        picture,
        format="svg",
        bbox_inches=area.transformed(figure.dpi_scale_trans.inverted()),
    )
    return b64encode(picture.getvalue()).decode()


def _title(place: _Place) -> str:
    """Name a function.

    Args:
        place: The function and its number of variables.
    """
    return f"f{place[0]}, {count_text(place[1], 'variable')}"
