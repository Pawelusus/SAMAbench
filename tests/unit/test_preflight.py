import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from samabench.config.model import parse_config
from samabench.core.strategy import OptimizerDeclarations
from samabench.core.surrogate import BaseSurrogate
from samabench.errors import ConfigurationError, IssueCode
from samabench.problems.sphere import Sphere
from samabench.runner.build import RunComponents, build_components
from samabench.runner.preflight import check_components
from samabench.strategies.baseline import Baseline
from tests.doubles import MeanICL, ScoringSurrogate
from tests.helpers import WITH_SURROGATE, config


class FixedSpaceSphere(Sphere):
    space_replaceable = False


class Asking(Baseline):
    """Wants a number of candidates per generation."""

    def __init__(self, count: int | None, *, required: bool) -> None:
        self.wanted = count, required

    def ask_count(self, batch_size: int) -> tuple[int | None, bool]:
        return self.wanted


class Picky(Baseline):
    """Refuses every optimizer that does not group its candidates."""

    def check(self, declarations: OptimizerDeclarations) -> None:
        if declarations.group_quota_total is None:
            raise ConfigurationError(IssueCode.INCOMPATIBLE_COMPONENTS, "needs groups")


def check(
    folder: Path,
    sections: dict[str, Any] | None = None,
    model: BaseSurrogate | None = None,
    **swapped: Any,
) -> OptimizerDeclarations:
    """Check a config with a budget of 5, with some sections or components replaced."""
    data = config(folder / "config.json", folder / "out") | (sections or {})
    conf = parse_config(json.dumps(data))
    parts: RunComponents = replace(build_components(conf), **swapped)
    if model is not None:
        assert parts.surrogate is not None
        parts = replace(parts, surrogate=replace(parts.surrogate, model=model))
    return check_components(conf, parts)


def refusal(folder: Path, *args: Any, **swapped: Any) -> str:
    with pytest.raises(ConfigurationError) as caught:
        check(folder, *args, **swapped)
    assert caught.value.code is IssueCode.INCOMPATIBLE_COMPONENTS
    return str(caught.value)


def test_space_needs_the_dimension_of_the_problem(tmp_path: Path) -> None:
    message = refusal(tmp_path, problem=Sphere(3))
    assert "the search space has 2 variables, but the problem 'sphere' has 3" in message


def test_fixed_space_cannot_be_replaced(tmp_path: Path) -> None:
    problem = FixedSpaceSphere(2)
    assert "'sphere' has a fixed search space" in refusal(tmp_path, problem=problem)
    check(tmp_path, {"space": None}, problem=problem)


@pytest.mark.parametrize(
    "problem",
    [
        {"name": "cantilever_beam", "parameters": {}},
        {"name": "sphere", "parameters": {"dimension": 2}},
    ],
)
def test_saved_config_can_run_again(tmp_path: Path, problem: dict[str, Any]) -> None:
    data = config(tmp_path / "config.json", tmp_path / "out")
    data |= {"problem": problem, "space": None}
    saved = build_components(parse_config(json.dumps(data))).resolved_config
    check(tmp_path, json.loads(json.dumps(saved)))


def test_optimizer_has_to_use_the_space_of_the_run(tmp_path: Path) -> None:
    other = build_components(
        parse_config(json.dumps(config(tmp_path / "other.json", tmp_path / "out")))
    )
    message = refusal(tmp_path, optimizer=other.optimizer)
    assert "'random_search' does not use the search space of the run" in message


def test_strategy_with_a_surrogate_needs_its_sections(tmp_path: Path) -> None:
    only_strategy = {"strategy": WITH_SURROGATE["strategy"]}
    message = refusal(tmp_path, only_strategy)
    assert "'individual_based' uses a surrogate" in message
    assert message.endswith(
        ": surrogate, normalization, training_strategy, archive_management"
    )
    message = refusal(tmp_path, WITH_SURROGATE | {"normalization": None})
    assert message.endswith(": normalization")


def test_strategy_without_a_surrogate_refuses_its_sections(tmp_path: Path) -> None:
    left_over = {"normalization": WITH_SURROGATE["normalization"]}
    message = refusal(tmp_path, left_over)
    assert "'baseline' uses no surrogate" in message
    assert message.endswith(": normalization")


@pytest.mark.parametrize(
    "size,accepted", [(2, False), (3, True), (5, True), (6, False)]
)
def test_initial_design_suits_the_optimizer_and_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, accepted: bool
) -> None:
    monkeypatch.setattr(
        "samabench.optimizers.random_search.RandomSearch.minimum_initial_points", 3
    )
    design = {"initial_design": {"name": "uniform", "parameters": {"size": size}}}
    if accepted:
        check(tmp_path, design)
    else:
        assert f"the initial design has {size} candidates" in refusal(tmp_path, design)


def with_surrogate(size: int, rule: str, **parameters: int) -> dict[str, Any]:
    """Describe a run with a surrogate, an initial design and archive management."""
    return WITH_SURROGATE | {
        "initial_design": {"name": "uniform", "parameters": {"size": size}},
        "archive_management": {"name": rule, "parameters": parameters},
    }


def with_scores(size: int) -> dict[str, Any]:
    """Describe a run that suits a surrogate which returns scores."""
    parameters = {
        "screening_factor": 2,
        "selection": "global",
        "evaluations_per_iteration": 1,
    }
    return with_surrogate(size, "all_measurements") | {
        "strategy": {"name": "preselection", "parameters": parameters},
        "normalization": {"features": "unit_cube", "targets": "identity"},
    }


def test_surrogate_needs_a_large_enough_initial_design(tmp_path: Path) -> None:
    check(tmp_path, with_surrogate(3, "all_measurements"))
    message = refusal(tmp_path, with_surrogate(2, "all_measurements"))
    assert "has 2 candidates, but the surrogate 'rbf' needs at least 3" in message


def test_classification_needs_a_good_and_a_bad_measurement(tmp_path: Path) -> None:
    message = refusal(tmp_path, with_scores(1), model=ScoringSurrogate())
    assert "needs at least 2 measurements" in message


def test_archive_management_selects_enough_for_the_surrogate(tmp_path: Path) -> None:
    check(tmp_path, with_surrogate(5, "most_recent", max_size=3))
    message = refusal(tmp_path, with_surrogate(5, "most_recent", max_size=2))
    assert "at most 2 measurements, but the surrogate 'rbf' needs at least 3" in message


def test_archive_management_does_not_select_more_than_the_context_holds(
    tmp_path: Path,
) -> None:
    sections = with_surrogate(5, "all_measurements")
    check(tmp_path, sections, model=MeanICL(capacity=5))
    message = refusal(tmp_path, sections, model=MeanICL(capacity=4))
    assert "can select 5 measurements, but the surrogate" in message
    assert "takes at most 4" in message


@pytest.mark.parametrize(
    "strategy,parameters",
    [
        ("individual_based", {"evaluations_per_iteration": 1}),
        ("generation_based", {"controlled_every": 2}),
    ],
)
def test_strategy_that_needs_fitness_refuses_scores(
    tmp_path: Path, strategy: str, parameters: dict[str, Any]
) -> None:
    chosen = {"strategy": {"name": strategy, "parameters": parameters}}
    message = refusal(tmp_path, with_scores(2) | chosen, model=ScoringSurrogate())
    assert f"the strategy '{strategy}' needs predicted fitness values" in message
    assert "the surrogate 'rbf' only returns scores" in message


def test_fitness_values_are_not_scaled_for_scores(tmp_path: Path) -> None:
    check(tmp_path, with_scores(2), model=ScoringSurrogate())
    scaled = {"normalization": WITH_SURROGATE["normalization"]}
    message = refusal(tmp_path, with_scores(2) | scaled, model=ScoringSurrogate())
    assert "normalization.targets is 'standard', but the surrogate 'rbf'" in message


def test_strategy_gets_the_number_of_candidates_it_wants(tmp_path: Path) -> None:
    declarations = check(tmp_path, strategy=Asking(8, required=True))
    assert declarations == OptimizerDeclarations(1, 8, None)


def test_optimizer_that_cannot_propose_the_wanted_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "samabench.optimizers.random_search.RandomSearch.accepts_ask_count",
        lambda self, count: count == self.batch_size,
    )
    declarations = check(tmp_path, strategy=Asking(8, required=False))
    assert declarations.rows_per_ask == 1
    message = refusal(tmp_path, strategy=Asking(8, required=True))
    assert "'baseline' needs 8 candidates per generation" in message
    assert "'random_search' cannot propose" in message


def test_strategy_can_refuse_an_optimizer(tmp_path: Path) -> None:
    assert refusal(tmp_path, strategy=Picky()) == (
        "the strategy 'baseline' and the optimizer 'random_search' do not fit "
        "together: needs groups"
    )
