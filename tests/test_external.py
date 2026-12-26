import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pytest

from scripts import download_external as external
from scripts.download_external import FIELDS, REPOS, split_groups, verify


def test_split_groups():
    rows = [{"group_id": str(i // 4)} for i in range(100)]
    split_groups(rows)
    assert {r["split"] for r in rows} == {"train", "validation", "test"}
    assert len({(r["group_id"], r["split"]) for r in rows}) == 25
    expected = [r["split"] for r in rows]
    split_groups(rows[::-1])
    assert expected == [r["split"] for r in rows]


def test_corruption(tmp_path):
    path = tmp_path / "asset"
    meta = {"size": 3, "lfs": {"sha256": hashlib.sha256(b"abc").hexdigest()}}
    path.write_bytes(b"abc")
    assert verify(path, meta)
    path.write_bytes(b"abd")
    assert verify(path, meta) is None


@pytest.mark.parametrize("status", [200, 206])
def test_resume(tmp_path, monkeypatch, status):
    monkeypatch.setattr(external, "ROOT", tmp_path)
    path = tmp_path / "Peter" / "x"
    path.parent.mkdir()
    path.with_suffix(".part").write_bytes(b"ab")
    info = {"rfilename": "x", "size": 3,
            "blobId": hashlib.sha1(b"blob 3\0abc").hexdigest()}
    calls = []

    def request(url, headers, **kwargs):
        calls.append(headers)
        response = external.requests.Response()
        response.status_code = status
        response.headers["Content-Range"] = "bytes 2-2/3"
        response._content = b"c" if status == 206 else b"abc"
        response._content_consumed = True
        return response

    monkeypatch.setattr(external.requests, "get", request)
    first = external.fetch("Peter", info)
    assert first == external.fetch("Peter", info)
    assert calls == [{"Range": "bytes=2-"}]
    assert path.read_bytes() == b"abc"


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_local_external():
    manifest = Path("data/manifests/external_datasets.csv")
    if not manifest.exists() or not Path("data/cache/Peter.jsonl").exists():
        pytest.skip("Run scripts/download_external.py for local integration test")
    rows = read_csv(manifest)
    assert list(rows[0]) == FIELDS
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert {r["dataset"] for r in rows} == set(REPOS)
    for dataset in REPOS:
        data = Path(f"data/cache/{dataset}.jsonl").read_text(encoding="utf-8")
        labels = [json.loads(line) for line in data.split("\n") if line]
        examples = [r for r in rows if r["dataset"] == dataset]
        for row, ann in zip(examples, labels, strict=True):
            assert re.fullmatch("[PSRO][0-9]{4}", row["sample_id"])
            assert ann["sample_id"] == row["sample_id"]
            path, _, member = row["image_path"].partition("::")
            assert not Path(path).is_absolute() and Path(path).is_file()
            if member:
                with zipfile.ZipFile(path) as archive:
                    assert archive.getinfo(member).file_size
            assert int(row["annotation_count"]) == (len(ann["polygons"]) or len(ann["texts"]))
            if dataset in ("Peter", "School"):
                assert len(ann["polygons"]) == len(ann["texts"]) > 0
                assert all(len(poly) >= 3 for poly in ann["polygons"])
                assert all(0 <= x <= int(row["width"]) and 0 <= y <= int(row["height"])
                           for poly in ann["polygons"] for x, y in poly)
    groups = set()
    for split in ("train", "validation", "test"):
        part = read_csv(f"data/splits/{split}.csv")
        assert part == [{k: r[k] for k in ("sample_id", "group_id")} for r in rows
                        if r["dataset"] == "Peter" and r["split"] == split]
        ids = {r["group_id"] for r in part}
        assert ids and not groups.intersection(ids)
        groups.update(ids)
