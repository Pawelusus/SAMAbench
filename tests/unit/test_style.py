from samabench.analysis.setups import PARTS, Component, Setup
from samabench.analysis.style import choose_looks


def setup(**names: str) -> Setup:
    """Build a setup in which only some parts have a name that matters."""
    return Setup(**{part: Component(names.get(part, "same"), {}) for part in PARTS})


def colors(*surrogates: Component) -> list[str]:
    """Choose the colours of setups that differ only in the surrogate."""
    others = [Component("same", {})] * 5
    setups = [Setup(surrogate, *others) for surrogate in surrogates]
    looks = choose_looks(setups, ["surrogate"])
    return [looks[one].color for one in setups]


def test_surrogate_of_the_library_has_the_same_colour_in_every_plot() -> None:
    rbf, svc, own = (Component(name, {}) for name in ("rbf", "svc", "a_new_one"))
    variant = Component("rbf", {"smoothing": 0.1})
    usual = colors(rbf)[0]
    assert colors(own, rbf, svc)[1] == colors(svc, rbf)[1] == usual
    # Only the first variant can have the usual colour.
    several = colors(variant, svc, own, rbf)
    assert len(set(several)) == 4
    assert usual in (several[0], several[3])


def test_setups_look_different_if_every_part_differs() -> None:
    setups = [
        setup(
            surrogate=surrogate,
            strategy=strategy,
            optimizer=optimizer,
            archive_management=archive,
            training_strategy=training,
            initial_design=design,
        )
        for surrogate in ("rbf", "svc")
        for strategy in "abcd"
        for optimizer in "ab"
        for archive in "abc"
        for training in "ab"
        for design in "ab"
    ]
    assert len(set(choose_looks(setups, PARTS).values())) == len(setups)


def test_every_setup_has_its_own_colour_if_the_surrogate_is_the_same() -> None:
    setups = [setup(strategy=a, optimizer=b) for a in "abc" for b in "ab"]
    looks = choose_looks(setups, ["strategy", "optimizer"])
    assert len({look.color for look in looks.values()}) == 6


def test_looks_start_again_if_a_part_has_more_values() -> None:
    names = [f"{number:02}" for number in range(20)]
    for part in PARTS:
        setups = [
            setup(**{"surrogate": surrogate, part: name})
            for surrogate in ("rbf", "svc")
            for name in names
        ]
        parts = [name for name in PARTS if name in ("surrogate", part)]
        looks = choose_looks(setups, parts)
        assert looks.keys() == set(setups)
        assert 6 <= len({looks[one] for one in setups[:20]}) < 20
