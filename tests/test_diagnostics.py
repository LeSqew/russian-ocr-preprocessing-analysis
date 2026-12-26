import numpy as np
import pytest

from scripts.analyze_errors import topology
from scripts.robustness_test import degrade
from src.core import CONFIG


def test_two_fragments():
    ref = [[[0, 0], [10, 0], [10, 2], [0, 2]]]
    pieces = [[[x, 0], [x + 4, 0], [x + 4, 2], [x, 2]] for x in (0, 6)]
    assert topology(ref, pieces)["possible_splits"] == 1
    assert topology(pieces, ref)["possible_merges"] == 1
    assert topology([], pieces)["isolated_predictions"] == 2


@pytest.mark.parametrize("kind", list(CONFIG["distortions"]))
def test_distortions(kind):
    image = np.random.default_rng(42).integers(0, 255, (128, 192, 3), np.uint8)
    level = CONFIG["distortions"][kind][0]
    a, matrix = degrade(image, kind, level, 42)
    b, _ = degrade(image, kind, level, 42)
    assert np.array_equal(a, b) and not np.array_equal(a, image)
    if kind != "rotation":
        assert a.shape == image.shape and np.array_equal(matrix, np.eye(2, 3))
