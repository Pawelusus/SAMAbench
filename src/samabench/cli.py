"""Command-line entry point."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from samabench.analysis import FoundRuns, compare, filter_runs, plot, read_runs
from samabench.analysis.comparison import TARGET_RULES
from samabench.analysis.plots import EVALUATION_SCALES, KINDS, VALUE_SCALES
from samabench.analysis.setups import PARTS
from samabench.api import run_experiment
from samabench.batch import (
    calculate_fitness,
    compare_coco,
    export_coco,
    run_experiments,
)
from samabench.batch.plan import find_configs
from samabench.errors import SAMAbenchError

# The options of ``run`` that only many runs have. Those not given have the value None.
_BATCH_OPTIONS = ("seeds", "at_once", "threads", "only", "dry_run")


def main() -> int:
    """Carry out one command, such as ``samabench run config.json``.

    Returns:
        The exit code: 0, or 2 if one of several runs failed or was refused. Any other
        failure ends the program with exit code 2 instead.
    """
    parser = argparse.ArgumentParser(description="Benchmark surrogate-assisted search")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)
    _add_run(commands)
    _add_compare(commands)
    _add_plot(commands)
    _add_calculate_fitness(commands)
    _add_compare_coco(commands)
    _add_export_coco(commands)
    args = parser.parse_args()
    try:
        exit_code: int = args.command(args)
        return exit_code
    except SAMAbenchError as exc:
        lines = [f"{exc.code.value}: {exc}", *getattr(exc, "__notes__", [])]
        parser.exit(2, "\n".join(lines) + "\n")


def _add_run(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command ``run``.

    Args:
        commands: The commands of the program.
    """
    parser = commands.add_parser(
        "run",
        help="run one experiment or many",
        description="Without --output, run one config as it is and print its result. "
        "With --output, run many configs, each in a folder of its own. Finished runs are "
        "skipped, so the same command continues after an interruption.",
    )
    add = parser.add_argument
    text = "a config file, or a folder with config files directly in it"
    add("configs", nargs="+", type=Path, metavar="CONFIG", help=text)
    text = "folder for many runs: <output>/<experiment.name>/seed-<seed>"
    add("--output", type=Path, metavar="FOLDER", help=text)
    text = "seeds for every config, as in 1-10 or 1,3,7-9 (default: the config's own)"
    add("--seeds", type=_seeds, metavar="LIST", help=text)
    add("--at-once", type=int, metavar="N", help="runs at the same time (default: 1)")
    add("--threads", type=int, metavar="N", help="threads for each run (default: 1)")
    text = "only configs with this text in their experiment.name"
    add("--only", metavar="TEXT", help=text)
    text = "check everything and say how many runs would start"
    # Without the default None, it would always look as if it had been given.
    add("--dry-run", action="store_true", default=None, help=text)
    parser.set_defaults(command=_run, parser=parser)


def _run(args: argparse.Namespace) -> int:
    """Run one experiment and print its summary as JSON, or run many.

    Args:
        args: The arguments of the command.

    Returns:
        The exit code.
    """
    options = {
        name: value
        for name in _BATCH_OPTIONS
        if (value := getattr(args, name)) is not None
    }
    if args.output is not None:
        try:
            result = run_experiments(args.configs, output=args.output, **options)
        except KeyboardInterrupt:
            message = (
                "Stopped. The same command continues with the runs that are left.\n"
            )
            args.parser.exit(130, message)
        print(result)
        return 2 if result.failed else 0
    if options:
        names = ", ".join(f"--{name.replace('_', '-')}" for name in options)
        args.parser.error(f"--output is missing; it is needed for {names}")
    configs = find_configs(args.configs)
    if len(configs) > 1:
        args.parser.error(
            f"--output is missing; it is needed for {len(configs)} configs"
        )
    print(json.dumps(asdict(run_experiment(configs[0])), indent=2))
    return 0


def _add_compare(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    """Add the command ``compare``.

    Args:
        commands: The commands of the program.
    """
    parser = commands.add_parser(
        "compare",
        help="compare the results of finished runs",
        description="Print tables that compare setups by the results of their runs, one "
        "problem after another.",
    )
    _add_choice(parser)
    add = parser.add_argument
    text = (
        "compare the values of this part, always in setups that are equal in all other "
    )
    text += "parts; replaces the normal tables"
    add("--by", choices=PARTS, metavar="PART", help=text)
    text = "the result to reach: the median of all setups (default) or the weakest one"
    add("--target", choices=TARGET_RULES, default="median", help=text)
    text = "also show how often every setup wins against every other"
    add("--pairs", action="store_true", help=text)
    text = "also show how long fitting, predicting and evaluating took"
    add("--times", action="store_true", help=text)
    text = (
        "also show how well the surrogates ranked candidates; needs calculate-fitness"
    )
    add("--ranking", action="store_true", help=text)
    text = "also write every table to a LaTeX file in this folder"
    add("--latex", type=Path, metavar="FOLDER", help=text)
    parser.set_defaults(command=_compare)


def _compare(args: argparse.Namespace) -> int:
    """Compare finished runs and print the tables.

    Args:
        args: The arguments of the command.

    Returns:
        The exit code.
    """
    comparison = compare(
        _choose(args),
        by=args.by,
        target=args.target,
        pairs=args.pairs,
        times=args.times,
        ranking=args.ranking,
    )
    print(comparison)
    if args.latex is not None:
        files = comparison.write_latex(args.latex)
        print(f"\n\nLaTeX files written to {args.latex}: {len(files)}")
    return 0


def _add_plot(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    """Add the command ``plot``.

    Args:
        commands: The commands of the program.
    """
    parser = commands.add_parser(
        "plot",
        help="draw the results of finished runs",
        description="Draw a PDF that compares setups by the results of their runs, with "
        "at least one page for each problem, or a heat map of two parts of the setup.",
    )
    _add_choice(parser)
    add = parser.add_argument
    text = "the best value after each evaluation, the final results, how long the runs "
    text += (
        "took, how well the surrogates ranked candidates (needs calculate-fitness), or "
    )
    text += "the average places of two parts of the setup"
    add("--kind", choices=KINDS, required=True, help=text)
    text = "the PDF file; an existing one is replaced"
    add("--output", type=Path, required=True, metavar="FILE", help=text)
    text = (
        "the part whose values are the rows or columns, only for heatmap, which needs "
    )
    text += "both"
    add("--rows", choices=PARTS, metavar="PART", help=text)
    add("--columns", choices=PARTS, metavar="PART", help=text)
    text = "a plot of its own for each value of this part of the setup; can be given "
    text += "several times"
    add(
        "--split", choices=PARTS, action="append", default=[], metavar="PART", help=text
    )
    text = "how many of these plots are on a page at most (default: 1)"
    add("--plots-per-page", type=int, default=1, metavar="N", help=text)
    text = "only the best setup for each value of this part, as in surrogate"
    add("--best", choices=PARTS, metavar="PART", help=text)
    text = "turn the pages, so that they are wider than high"
    add("--landscape", action="store_true", help=text)
    text = "boxes that lie, with their names over them, only for boxes"
    add("--horizontal", action="store_true", help=text)
    text = "shade the middle half of the runs around each line, only for curves"
    add("--bands", action="store_true", help=text)
    text = "the axis with the objective values; auto is logarithmic if all values are "
    text += "above 0 and the largest is at least 100 times the smallest (default: auto)"
    add("--value-scale", choices=VALUE_SCALES, default="auto", help=text)
    text = "the axis with the evaluations, only for curves (default: linear)"
    add("--evaluation-scale", choices=EVALUATION_SCALES, default="linear", help=text)
    text = "show curves only from this evaluation on (default: 1)"
    add("--first-evaluation", type=int, default=1, metavar="N", help=text)
    parser.set_defaults(command=_plot)


def _plot(args: argparse.Namespace) -> int:
    """Draw the results of finished runs and print what to know about the plots.

    Args:
        args: The arguments of the command.

    Returns:
        The exit code.
    """
    notes = plot(
        _choose(args),
        args.kind,
        args.output,
        rows=args.rows,
        columns=args.columns,
        split=args.split,
        plots_per_page=args.plots_per_page,
        best=args.best,
        landscape=args.landscape,
        horizontal=args.horizontal,
        value_scale=args.value_scale,
        evaluation_scale=args.evaluation_scale,
        first_evaluation=args.first_evaluation,
        bands=args.bands,
    )
    print("\n\n".join([*notes, f"Plots written to {args.output}"]))
    return 0


def _add_calculate_fitness(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    """Add the command ``calculate-fitness``.

    Args:
        commands: The commands of the program.
    """
    parser = commands.add_parser(
        "calculate-fitness",
        help="calculate the real values of candidates that were only predicted",
        description="Evaluate every candidate that the surrogate of a finished run "
        "predicted and the run did not evaluate. compare --ranking needs these values. They "
        "can be many more than the evaluations of the run. The same command continues after "
        "an interruption.",
    )
    add = parser.add_argument
    text = "a folder that contains the folders of runs, at any depth"
    add("folders", nargs="+", type=Path, metavar="FOLDER", help=text)
    text = "runs to work on at the same time (default: 1)"
    add("--at-once", type=int, default=1, metavar="N", help=text)
    parser.set_defaults(command=_calculate_fitness, parser=parser)


def _calculate_fitness(args: argparse.Namespace) -> int:
    """Calculate the missing values of finished runs.

    Args:
        args: The arguments of the command.

    Returns:
        The exit code.
    """
    try:
        result = calculate_fitness(*args.folders, at_once=args.at_once)
    except KeyboardInterrupt:
        message = "Stopped. The same command continues with the values that are left.\n"
        args.parser.exit(130, message)
    print(result)
    return 2 if result.failed else 0


def _add_compare_coco(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    """Add the command ``compare-coco``.

    Args:
        commands: The commands of the program.
    """
    parser = commands.add_parser(
        "compare-coco",
        help="show finished runs next to published results of COCO",
        description="Write one page for the browser that compares the finished runs on the "
        "problem bbob with published results, in numbers and in COCO's own plots.",
    )
    _add_choice(parser)
    add = parser.add_argument
    text = "the page, whose name ends in .html; an existing one is replaced"
    add("--output", type=Path, required=True, metavar="FILE", help=text)
    text = (
        "a published result, as in lmm-CMA-ES_auger, which COCO downloads, or a folder "
    )
    text += "with files of COCO; can be given several times"
    add("--published", action="append", default=[], metavar="NAME", help=text)
    text = "plots whose setups differ only in this part; can be given several times "
    text += "(default: the first part in which any differ)"
    add("--by", choices=PARTS, action="append", default=[], metavar="PART", help=text)
    parser.set_defaults(command=_compare_coco)


def _compare_coco(args: argparse.Namespace) -> int:
    """Write the page with finished runs and published results.

    Args:
        args: The arguments of the command.

    Returns:
        The exit code.
    """
    page = compare_coco(
        _choose(args), args.output, published=args.published, by=args.by
    )
    print(page)
    return 2 if page.refused else 0


def _add_export_coco(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    """Add the command ``export-coco``.

    Args:
        commands: The commands of the program.
    """
    parser = commands.add_parser(
        "export-coco",
        help="write finished runs in the format of COCO",
        description="Write the finished runs on the problem bbob in the file format of "
        "COCO, one folder for each setup. COCO's program cocopp compares them with "
        "published results.",
    )
    _add_choice(parser)
    text = "where to write; the folder has to be new or empty"
    parser.add_argument(
        "--output", type=Path, required=True, metavar="FOLDER", help=text
    )
    parser.set_defaults(command=_export_coco)


def _export_coco(args: argparse.Namespace) -> int:
    """Write finished runs in the format of COCO and print what was exported.

    Args:
        args: The arguments of the command.

    Returns:
        The exit code.
    """
    result = export_coco(_choose(args), args.output)
    print(result)
    return 2 if result.refused else 0


def _add_choice(parser: argparse.ArgumentParser) -> None:
    """Add the arguments that choose finished runs.

    Args:
        parser: The command that reads them.
    """
    add = parser.add_argument
    text = "a folder that contains the folders of runs, at any depth"
    add("folders", nargs="+", type=Path, metavar="FOLDER", help=text)
    text = "only some runs, as in surrogate=rbf or archive_management.max_size=30; "
    text += "can be given several times"
    add("--where", action="append", default=[], metavar="PART=VALUE", help=text)


def _choose(args: argparse.Namespace) -> FoundRuns:
    """Read the runs that the arguments choose.

    Args:
        args: The arguments of the command.
    """
    return filter_runs(read_runs(*args.folders), args.where)


def _seeds(text: str) -> list[int]:
    """Read a list of seeds.

    Args:
        text: Numbers and ranges, separated by commas, such as ``1,3,7-9``.

    Raises:
        argparse.ArgumentTypeError: If the text has another form.
    """
    seeds: list[int] = []
    try:
        for part in text.split(","):
            first, dash, last = part.partition("-")
            numbers = range(int(first), int(last if dash else first) + 1)
            if not numbers:
                raise ValueError
            seeds.extend(numbers)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a list of seeds, such as 1-10 or 1,3,7-9"
        ) from None
    return seeds


if __name__ == "__main__":
    raise SystemExit(main())
