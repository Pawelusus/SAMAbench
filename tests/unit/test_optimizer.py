import pytest

from samabench.core.optimizer import OptimizerBase


class FixedBatch(OptimizerBase):
    batch_size = 4


def test_optimizer_accepts_only_its_batch_size_by_default() -> None:
    assert FixedBatch().accepts_ask_count(4)
    assert not FixedBatch().accepts_ask_count(5)


def test_optimizer_has_no_groups_by_default() -> None:
    assert FixedBatch().group_quota_total is None
    with pytest.raises(NotImplementedError):
        FixedBatch().candidate_groups()
