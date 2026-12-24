import numpy as np
import pytest

from samabench.core.archive_view import ArchiveView


def test_view_cannot_be_changed() -> None:
    view = ArchiveView(np.zeros((2, 2)), np.zeros(2), np.array([1, 2]))
    for array in (view.X, view.fitness, view.evaluation_ids):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 5
