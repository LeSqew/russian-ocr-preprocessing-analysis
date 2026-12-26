import zipfile
import numpy as np
import pytest
import cv2
from src.core import load_image, rotate, restore, preprocess, P, Detector


def test_archive(tmp_path):
    path = tmp_path / "тест.zip"
    x = np.full((32, 40, 3), 127, np.uint8)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x.png", cv2.imencode(".png", x)[1].tobytes())
        z.writestr("bad.png", b"not an image")
    assert np.array_equal(x, load_image(f"{path}::x.png"))
    with pytest.raises(ValueError):
        load_image(f"{path}::bad.png")


def test_geometry():
    image = np.zeros((100, 200, 3), np.uint8)
    points = np.array([[[0.0, 0], [200, 0], [200, 100], [0, 100]]])
    for a in [-10, 3, 0]:
        view, m = rotate(image, a)
        p = cv2.transform(points, m)
        assert np.min(p) >= -1e-5 and np.all(p <= np.array(view.shape[1::-1]) + 1e-5)
        assert np.allclose(restore(p, m, image.shape), points, atol=0.001)


def test_methods():
    x = np.random.default_rng(42).integers(0, 256, (90, 55, 3), np.uint8)
    src = x.copy()
    for method in P["methods"]:
        y, m = preprocess(x, method, dict(angle=5, skew_confidence=0))
        assert y.shape == x.shape and np.array_equal(m, np.eye(2, 3))
        if method in ("P03", "P04"):
            assert set(np.unique(y)) == {0, 255}
        if method in ("P00", "P07"):
            assert np.array_equal(y, src)
        assert np.array_equal(x, src)


def test_db():
    prob = np.zeros((80, 80), np.float32)
    prob[20:28, 15:60] = 0.8
    prob[40:48, 15:60] = 0.4
    polygons, scores = Detector.decode(prob, (1.0, 1.0))
    assert scores == [0.8] and np.asarray(polygons).shape == (1, 4, 2)
