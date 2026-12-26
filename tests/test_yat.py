import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import download as yat


def coco():
    return {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 3500, "height": 2401}],
        "annotations": [{"image_id": 1, "area": 3500 * 2401,
                         "segmentation": [[0, 0, 3500, 0, 3500, 2401, 0, 2401]]}],
    }


def test_scale():
    assert yat.scale_polygons(coco(), "a.jpg", 1440, 988) == [
        [[0, 0], [1440, 0], [1440, 988], [0, 988]]
    ]
    with pytest.raises(ValueError, match="Aspect"):
        yat.scale_polygons(coco(), "a.jpg", 988, 1440)
    with pytest.raises(ValueError, match="image"):
        yat.scale_polygons(coco(), "b.jpg", 1440, 988)
    page = coco()
    page["annotations"][0]["segmentation"][0][0] = -1
    with pytest.raises(ValueError, match="bounds"):
        yat.scale_polygons(page, "a.jpg", 1440, 988)


def test_duplicate_names():
    with ZipFile(io.BytesIO(), "w") as archive:
        archive.writestr("one/a.jpg", b"")
        archive.writestr("two/a.jpg", b"")
        with pytest.raises(ValueError, match="Duplicate"):
            yat.members(archive, ".jpg")


def test_subset():
    records = [{"sample_id": f"Y{i:05d}"} for i in range(1, 5001)]
    subset = yat.experiment_ids(records)
    assert subset == yat.experiment_ids(records)
    assert len({r["sample_id"] for r in subset}) == len(subset) == 300
    assert subset[0]["sample_id"] == "Y00913"


def test_resume_and_reuse(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(yat.FILES, "test", (6, hashlib.sha256(b"abcdef").hexdigest()))
    yat.RAW.mkdir(parents=True)
    (yat.RAW / "test.part").write_bytes(b"abc")
    calls = []

    def fake(req, timeout):
        calls.append(req.get_header("Range"))
        response = io.BytesIO(b"def")
        response.status = 206
        response.headers = {"Content-Range": "bytes 3-5/6"}
        return response

    monkeypatch.setattr(yat, "urlopen", fake)
    record = yat.download("test")
    assert record == yat.download("test")
    assert calls == ["bytes=3-"]
    assert (yat.RAW / "test").read_bytes() == b"abcdef"


def test_merge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    yat.write_download_manifest([{"dataset": "YAT"}])
    (results / "external_download.json").write_text('[{"dataset":"Peter"}]')
    yat.write_download_manifest([{"dataset": "YAT"}])
    data = json.loads((results / "download_manifest.json").read_text())
    assert [r["dataset"] for r in data] == ["YAT", "Peter"]


def test_built_data():
    cache = Path("data/cache/YAT.jsonl")
    if not cache.exists():
        pytest.skip("Run scripts/download.py to check the real YAT cache")
    with open("data/manifests/yat19.csv", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    with open("data/splits/yat19_experiments.csv", encoding="utf-8") as stream:
        assert list(csv.DictReader(stream)) == yat.experiment_ids(records)
    assert len(records) == len({r["page_id"] for r in records}) == 5000
    assert len({r["group_id"] for r in records}) == 667
    assert sum(int(r["annotation_count"]) for r in records) == 331775
    with cache.open(encoding="utf-8") as stream:
        for i, (row, line) in enumerate(zip(records, stream, strict=True), 1):
            item = json.loads(line)
            assert item["sample_id"] == row["sample_id"] == f"Y{i:05d}"
            assert len(item["polygons"]) == int(row["annotation_count"])
            w, h = int(row["width"]), int(row["height"])
            assert all(0 <= x <= w and 0 <= y <= h
                       for p in item["polygons"] for x, y in p)
