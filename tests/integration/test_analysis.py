from pathlib import Path

import pytest

from samabench import cli, run_experiment
from samabench.analysis import read_runs
from tests.helpers import example, named, write_run


def test_files_of_a_real_run_can_be_read(tmp_path: Path) -> None:
    summary = run_experiment(example("sphere_ga_ib_rbf", tmp_path / "run"))
    found = read_runs(tmp_path)
    assert found.unusable == ()
    (run,) = found.runs
    assert (run.seed, run.budget) == (summary.seed, summary.evaluation_budget)
    assert len(run.objectives) == summary.objective_evaluations
    assert run.best_objectives[-1] == summary.best_objective
    assert run.setup.surrogate.parameters["provenance.model_id"] == "cubic"
    assert run.evaluation_seconds is not None and run.evaluation_seconds > 0
    assert run.surrogate_seconds is not None and run.surrogate_seconds.fit > 0
    assert run.conditions["device"] == "cpu"
    assert {"samabench", "numpy", "scipy"} <= set(run.versions)


FINAL_RESULTS = """
1. Final results (lower is better)

   Place    surrogate    Runs    Median    Middle half of the runs
   ---------------------------------------------------------------
       1    svc             1      1.00               1.00 to 1.00
       2    tabicl          1      2.00               2.00 to 2.00


2. Is the first setup really better? (svc against each other one)

   surrogate    Difference    Wins of the first        p    Significant
   --------------------------------------------------------------------
   tabicl            +1.00           100% (1/1)    1.000             no

   With 1 seed and 1 comparison, no difference can be significant.
   Use more seeds.


3. How often"""


def test_compare_prints_and_writes_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("rbf", "svc", "kriging"):
        write_run(tmp_path / "runs" / name, surrogate=named(name))
    write_run(tmp_path / "runs" / "tabicl", [4, 3, 2], surrogate=named("tabicl"))
    (tmp_path / "runs" / "rbf" / "final.json").unlink()
    command = ["samabench", "compare", str(tmp_path / "runs"), "--target", "weakest"]
    options = ["--where", "surrogate=rbf", "--where", "surrogate=svc"]
    options += ["--where", "surrogate=tabicl", "--pairs", "--times"]
    options += ["--latex", str(tmp_path)]
    monkeypatch.setattr("sys.argv", [*command, *options])
    assert cli.main() == 0
    printed = capsys.readouterr().out
    assert printed.startswith("SPHERE\n\nCompared after:    3 evaluations\n")
    assert FINAL_RESULTS in printed
    assert "rule: weakest" in printed
    assert "4. How often does each setup win" in printed
    assert "5. How long did the runs take?" in printed
    assert "NOTES\n\nLeft out: 1 run\n" in printed
    assert "kriging" not in printed
    assert printed.endswith(f"LaTeX files written to {tmp_path}: 5\n")
    assert (tmp_path / "sphere-results.tex").exists()

    monkeypatch.setattr("sys.argv", [*command, "--where", "surrogate=scv"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert "INVALID_COMPARISON: no run has surrogate=scv" in capsys.readouterr().err


def test_compare_by_one_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("rbf", "svc"):
        write_run(tmp_path / "runs" / name, surrogate=named(name))
    command = ["samabench", "compare", str(tmp_path / "runs"), "--by", "surrogate"]
    monkeypatch.setattr("sys.argv", [*command, "--latex", str(tmp_path)])
    assert cli.main() == 0
    printed = capsys.readouterr().out
    assert printed.startswith("BY SURROGATE\n\nCompared:          the values of surr")
    assert "1. Average places by surrogate (1 of 1 group)" in printed
    assert "2. How often does the first win against the second" in printed
    names = {file.name for file in tmp_path.glob("*.tex")}
    assert names == {"by-surrogate-places.tex", "by-surrogate-pairs.tex"}

    monkeypatch.setattr("sys.argv", [*command, "--pairs"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_plot_writes_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    for name in ("rbf", "svc", "other"):
        write_run(tmp_path / "runs" / name, surrogate=named(name))
    (tmp_path / "runs" / "svc" / "final.json").unlink()
    file = tmp_path / "plots" / "sphere.pdf"
    command = ["samabench", "plot", str(tmp_path / "runs"), "--kind", "curves"]
    command += ["--output", str(file), "--where", "surrogate=rbf"]
    command += ["--where", "surrogate=svc", "--split", "surrogate"]
    command += ["--value-scale", "log", "--evaluation-scale", "log", "--bands"]
    command += ["--split", "strategy", "--plots-per-page", "2", "--landscape"]
    command += ["--best", "surrogate", "--first-evaluation", "2"]
    monkeypatch.setattr("sys.argv", command)
    assert cli.main() == 0
    printed = capsys.readouterr().out
    assert printed.startswith("For each value of surrogate, ")
    assert "\n\nLeft out: 1 run\n" in printed
    assert printed.endswith(f"\n\nPlots written to {file}\n")
    assert file.read_bytes().startswith(b"%PDF")


def test_plot_writes_a_heatmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    for surrogate in ("rbf", "svc"):
        for optimizer in ("a", "b"):
            write_run(
                tmp_path / "runs" / surrogate / optimizer,
                surrogate=named(surrogate),
                optimizer=named(optimizer),
            )
    file = tmp_path / "heatmap.pdf"
    command = ["samabench", "plot", str(tmp_path / "runs"), "--kind", "heatmap"]
    command += ["--output", str(file), "--rows", "surrogate", "--columns", "optimizer"]
    monkeypatch.setattr("sys.argv", command)
    assert cli.main() == 0
    assert file.read_bytes().startswith(b"%PDF")


def test_ranking_needs_the_calculated_fitness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    for seed in (1, 2):
        config = example("sphere_ga_ib_rbf", runs / str(seed))
        config["experiment"] |= {"seed": seed, "evaluation_budget": 40}
        run_experiment(config)

    def call(*command: str) -> tuple[int, str]:
        """Type a command and return its exit code and what it printed."""
        monkeypatch.setattr("sys.argv", ["samabench", *command])
        return cli.main(), capsys.readouterr().out

    code, printed = call("compare", str(runs), "--ranking")
    # Each run has four iterations with ten candidates, five of them evaluated.
    assert code == 0 and "leaves out 2 runs, because 40 candidates" in printed
    code, printed = call("calculate-fitness", str(runs), "--at-once", "2")
    assert (code, printed) == (0, "Calculated: 2\n")
    code, printed = call("compare", str(runs), "--ranking")
    assert code == 0 and "3. How well did the surrogates rank" in printed
    assert " of 5 " in printed and "real fitness" not in printed

    file = runs / "2" / "evaluations.jsonl"
    file.write_text(file.read_text().replace('"objective":', '"objective":1', 1))
    (runs / "2" / "calculated-fitness.jsonl").unlink()
    code, printed = call("calculate-fitness", str(runs))
    assert code == 2 and "the problem has changed since the run" in printed

    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    pdf = tmp_path / "ranking.pdf"
    code, _ = call("plot", str(runs), "--kind", "ranking", "--output", str(pdf))
    assert code == 0 and pdf.read_bytes().startswith(b"%PDF")


def test_commands_for_coco_say_what_they_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("cocoex", reason="needs samabench[coco]")
    for instance in (1, 2, 4):
        config = example("bbob_ga_ps_rbf", tmp_path / "runs" / str(instance))
        config["experiment"]["evaluation_budget"] = 60
        config["problem"] = named("bbob", function=21, dimension=2, instance=instance)
        run_experiment(config)
    output = tmp_path / "coco"
    command = ["samabench", "export-coco", str(tmp_path / "runs")]
    command += ["--where", "problem=bbob"]
    monkeypatch.setattr("sys.argv", [*command, "--output", str(output)])
    assert cli.main() == 0
    assert (
        capsys.readouterr().out
        == f"""\
Exported 3 runs to {output}

   Folder                                                 Runs    Functions    Variables    Instances
   --------------------------------------------------------------------------------------------------
   rbf-preselection-all_measurements-genetic_algorithm       3    21           2            1-2, 4

Next: python -m cocopp --expensive -o PAGES {output}/*
"""
    )
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert "INVALID_OUTPUT_CONFIGURATION" in capsys.readouterr().err

    file = tmp_path / "runs" / "1" / "evaluations.jsonl"
    file.write_text(file.read_text().replace('"objective":', '"objective":1', 1))
    monkeypatch.setattr("sys.argv", [*command, "--output", str(tmp_path / "again")])
    assert cli.main() == 2
    printed = capsys.readouterr().out
    assert printed.startswith("Exported 2 runs to")
    refused = f"\n\nRefused: {tmp_path / 'runs' / '1'}\n   evaluation 1 is"
    assert refused in printed

    page = tmp_path / "page.html"
    command[1] = "compare-coco"
    command += ["--published", str(next(output.iterdir())), "--by", "surrogate"]
    monkeypatch.setattr("sys.argv", [*command, "--output", str(page)])
    assert cli.main() == 2
    printed = capsys.readouterr().out
    assert printed.startswith(f"Wrote 1 picture to {page}") and refused in printed
