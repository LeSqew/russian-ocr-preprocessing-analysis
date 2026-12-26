import json
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest

from scripts.analyze_datasets import annotation_unit, geometry, run
from src.analysis.image_quality import quality


def rotate(image, angle):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(image, matrix, (w, h), borderValue=(255,) * 3)


@pytest.mark.parametrize("angle", [-6.5, 0, 3.2])
def test_correction(angle):
    image = np.full((600, 900, 3), 255, np.uint8)
    for y in range(70, 560, 60):
        cv2.putText(image, "Document quality test 1234", (40, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
    tilted = rotate(image, angle)
    q = quality(tilted)
    assert 0.5 <= q["skew_confidence"] <= 1
    assert q["angle"] == pytest.approx(-angle, abs=0.3)
    assert abs(quality(rotate(tilted, q["angle"]))["angle"]) <= 0.3
    smooth = quality(cv2.GaussianBlur(tilted, (9, 9), 2))
    assert q["sharpness"] > smooth["sharpness"]
    assert q["tenengrad"] > smooth["tenengrad"]


def test_uniform_and_noise():
    white = np.full((40, 1600, 3), 255, np.uint8)
    q = quality(white)
    assert all(np.isfinite(v) for v in q.values())
    assert (q["width"], q["height"], q["aspect"]) == (1600, 40, 40)
    assert q["brightness"] == q["p05"] == q["p95"] == q["median"] == 255
    assert q["dark_density"] == q["contrast"] == q["background"] == q["noise"] == 0
    assert q["overexposed"] == q["empty_space"] == 1
    assert q["skew_confidence"] == 0
    noise = np.random.default_rng(0).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    noisy = quality(noise)
    assert noisy["noise"] > 0 and noisy["skew_confidence"] < 0.5


def test_overlap_clipping_and_line_units():
    assert annotation_unit("YAT", "pseudo") == "line"
    assert annotation_unit("Peter", "manual_word") == "word"
    assert annotation_unit("Other", "unknown") == "unknown"
    rectangles = [[[-1, 1], [6, 1], [6, 3], [-1, 3]],
                  [[4, 1], [8, 1], [8, 3], [4, 3]]]
    page, objects = geometry(rectangles, 10, 10, False)
    assert page["coverage"] == 0.16 and page["union_area"] == 16
    assert "line_height" not in objects
    rectangles[1] = [[4, 5], [8, 5], [8, 8], [4, 8]]
    _, objects = geometry(rectangles, 10, 10, True)
    assert objects["line_gap"] == [2] and objects["line_spacing"] == [4.5]


def test_synthetic_manifests(tmp_path):
    manifests = tmp_path / "data/manifests"
    manifests.mkdir(parents=True)
    cache = tmp_path / "data/cache"
    cache.mkdir()
    png = cv2.imencode(".png", np.full((32, 64, 3), 255, np.uint8))[1].tobytes()
    (tmp_path / "image.png").write_bytes(png)
    with zipfile.ZipFile(tmp_path / "test.zip", "w") as archive:
        archive.writestr("page.png", png)
    rows = []
    labels = []
    for i, path in enumerate(["image.png", "test.zip::page.png", "missing.png"]):
        rows.append(dict(dataset="Peter", sample_id=str(i), image_path=path,
                         group_id="g", document_id="d", annotation_type="line"))
        labels.append(dict(sample_id=str(i), polygons=[[[1, 1], [12, 1], [12, 9], [1, 9]]],
                           texts=["ѣІ"]))
    rows.append({**rows[0], "dataset": "Old", "annotation_type": "page_text"})
    pd.DataFrame(rows).to_csv(manifests / "external_datasets.csv", index=False)
    (cache / "Old.jsonl").write_text('{"sample_id":"0","polygons":[],"texts":["abc"]}', encoding="utf8")
    (cache / "Peter.jsonl").write_text("\n".join(map(json.dumps, labels)), encoding="utf8")
    pd.DataFrame([{**rows[0], "dataset": "YAT", "annotation_type": "pseudo"}]).to_csv(
        manifests / "yat19.csv", index=False)
    (cache / "YAT.jsonl").write_text('{"sample_id":"0","polygons":[]}', encoding="utf8")
    run(tmp_path)
    run(tmp_path, "external")
    folder = tmp_path / "results"
    yat, peter, old = json.loads((folder / "datasets_statistics.json").read_text(encoding="utf8"))
    assert yat["empty_annotations"] == 1 and yat["character_counts"] is None
    assert peter["damaged"] == peter["documents"] == peter["duplicates"] == 1
    assert peter["line_height_median"] == 8
    assert peter["historical_counts"]["ѣ"] == peter["text_length_mean"] == 2
    assert old["objects"] is None and old["text_length_mean"] == 3 and not old["empty_annotations"]
    assert len(pd.read_csv(folder / "datasets_statistics.csv")) == 3
    pages = pd.read_csv(folder / "external_image_quality.csv")
    assert len(pages) == 4 and pages.coverage.iloc[0] == 88 / 2048
    assert pd.isna(pages.coverage.iloc[-1])
    assert pd.read_csv(folder / "yat19_image_quality.csv").coverage.iloc[0] == 0
