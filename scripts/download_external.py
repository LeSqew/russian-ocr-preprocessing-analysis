"""Download pinned HF assets, validate blobs and build external OCR manifests."""
import csv
import hashlib
import json
import random
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path("data/raw/external")
REPOS = {
    "Peter": ("ai-forever/Peter", "f7396bc0d39f208076d0d8af13b4644dc3bdd7f8"),
    "School": ("ai-forever/school_notebooks_RU", "a10cd26104f054dc116a9dbc4a29c34b494eb9ae"),
    "Small": ("Foximaz/russian_ocr_small", "d07bcfb935743ca9c4fed09de4cdf1546fc40099"),
    "Old": ("nevmenandr/russian-old-orthography-ocr", "6f60636b812a7f5b49cd0d2f1ff66e8c59031278"),
}
SMALL = "handwriting/test-00000.parquet"
FIELDS = ("dataset sample_id page_id document_id group_id source image_path width height "
          "image_format annotation_type annotation_count transcription_available split processing_status").split()


def metadata(dataset):
    repo, rev = REPOS[dataset]
    path = ROOT / dataset / (rev + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        r = requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true", timeout=60)
        r.raise_for_status()
        if r.json()["sha"] != rev:
            raise ValueError(repo)
        path.with_suffix(".tmp").write_bytes(r.content)
        path.with_suffix(".tmp").replace(path)
    return {f["rfilename"]: f for f in json.loads(path.read_bytes())["siblings"]}


def verify(path, info):
    if not path.exists() or path.stat().st_size != info["size"]:
        return None
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if "lfs" in info:
        valid = sha == info["lfs"]["sha256"]
    else:
        header = f"blob {info['size']}\0".encode()
        valid = hashlib.sha1(header + path.read_bytes()).hexdigest() == info["blobId"]
    return sha if valid else None


def fetch(dataset, info):
    repo, rev = REPOS[dataset]
    name = info["rfilename"]
    path = ROOT / dataset / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(path) + ".part")
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
    sha = verify(path, info)
    for attempt in range(5):
        if sha:
            break
        try:
            start = part.stat().st_size if part.exists() else 0
            if start < info["size"]:
                headers = {"Range": f"bytes={start}-"} if start else {}
                with requests.get(url, headers=headers, stream=True, timeout=90) as r:
                    r.raise_for_status()
                    if r.status_code == 206 and not r.headers["Content-Range"].startswith(f"bytes {start}-"):
                        raise ValueError("Unexpected range")
                    with part.open("ab" if r.status_code == 206 else "wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            f.write(chunk)
            sha = verify(part, info)
            if not sha:
                if part.stat().st_size >= info["size"]:
                    part.unlink()
                raise ValueError(f"Invalid file: {name}")
            part.replace(path)
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    return dict(dataset=dataset, source=repo, revision=rev, url=url, path=path.as_posix(),
                size_bytes=info["size"], sha256=sha)


def split_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    remaining = {"train": .6 * len(rows), "validation": .2 * len(rows), "test": .2 * len(rows)}
    keys = sorted(groups)
    random.Random(42).shuffle(keys)
    for key in sorted(keys, key=lambda k: -len(groups[k])):
        split = max(remaining, key=remaining.get)
        remaining[split] -= len(groups[key])
        for row in groups[key]:
            row["split"] = split


def sample(dataset, idx, path, raw, kind, polygons, texts, page="", doc=""):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError(path)
    h, w = img.shape
    sid = dict(Peter="P", School="S", Small="R", Old="O")[dataset] + f"{idx:04}"
    fmt = "PNG" if raw.startswith(b"\x89PNG") else "JPEG" if raw.startswith(b"\xff\xd8") else None
    if not fmt:
        raise ValueError(path)
    row = dict(dataset=dataset, sample_id=sid, page_id=page, document_id=doc,
               group_id=f"{dataset}_{doc}" if doc else "", source=REPOS[dataset][0],
               image_path=path, width=w, height=h, image_format=fmt, annotation_type=kind,
               annotation_count=len(polygons) or len(texts), transcription_available=any(texts),
               split="external", processing_status="ok")
    return row, dict(sample_id=sid, polygons=polygons, texts=texts)


def pages(dataset):
    folder = ROOT / dataset
    peter = dataset == "Peter"
    records = {}
    for part in (["train", "val", "test"] if peter else ["test"]):
        data = json.loads((folder / f"annotations_{part}.json").read_bytes())
        labels = defaultdict(list)
        for ann in data["annotations"]:
            if ann["category_id"] == (1 if peter else 0):
                labels[ann["image_id"]].append(ann)
        for img in data["images"]:
            if labels[img["id"]]:
                records[img["file_name"]] = img, labels[img["id"]]
    names = random.Random(42).sample(sorted(records), 240 if peter else 60)
    archive = folder / "images.zip"
    with zipfile.ZipFile(archive) as z:
        members = {Path(n).name: n for n in z.namelist() if not n.startswith("__MACOSX")}
        for idx, name in enumerate(names, 1):
            info, anns = records[name]
            polygons, texts = [], []
            for a in anns:
                xy, = a["segmentation"]
                if len(xy) < 6 or len(xy) % 2:
                    raise ValueError(name)
                polygons.append([xy[i:i+2] for i in range(0, len(xy), 2)])
                texts.append(a.get("attributes", {}).get("translation") or "")
            member = members[name]
            row, cache = sample(dataset, idx, f"{archive.as_posix()}::{member}", z.read(member),
                                "line_polygon" if peter else "word_polygon", polygons, texts,
                                Path(name).stem, name.split("_")[0] if peter else "")
            if (row["width"], row["height"]) != (info["width"], info["height"]):
                raise ValueError(f"Image size mismatch: {name}")
            yield row, cache


def small():
    import pyarrow.parquet as pq
    folder = ROOT / "Small"
    table = pq.read_table(folder / SMALL)
    for idx, pos in enumerate(random.Random(42).sample(range(len(table)), 200), 1):
        raw = table["image"][pos].as_py()["bytes"]
        path = folder / (f"row_{pos}" + (".png" if raw.startswith(b"\x89PNG") else ".jpg"))
        path.write_bytes(raw)
        yield sample("Small", idx, path.as_posix(), raw, "transcription", [], [table["text"][pos].as_py()])


def old(names):
    folder = ROOT / "Old/pages-img-plaintext"
    for idx, name in enumerate(sorted(n for n in names if n.endswith(".png")), 1):
        path = folder / Path(name).name
        text = path.with_name(path.name.replace("_image_", "_text_")).with_suffix(".txt")
        yield sample("Old", idx, path.as_posix(), path.read_bytes(), "page_text", [],
                     [text.read_text(encoding="utf-8-sig")], path.stem)


def save_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main(datasets=("Peter", "Small", "Old", "School")):
    files, rows = [], []
    Path("results").mkdir(exist_ok=True)
    Path("data/cache").mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        m = metadata(dataset)
        names = {"Peter": ["images.zip", "annotations_test.json", "annotations_val.json", "annotations_train.json"],
                 "School": ["images.zip", "annotations_test.json"],
                 "Small": [SMALL], "Old": sorted(k for k in m if k.startswith("pages-img-plaintext/"))}[dataset]
        with ThreadPoolExecutor(6) as pool:
            files.extend(pool.map(lambda n: fetch(dataset, m[n]), names))
        items = small() if dataset == "Small" else old(names) if dataset == "Old" else pages(dataset)
        batch = []
        cache = Path(f"data/cache/{dataset}.jsonl")
        with cache.with_suffix(".tmp").open("w", encoding="utf-8") as f:
            for row, ann in items:
                batch.append(row)
                f.write(json.dumps(ann, ensure_ascii=False) + "\n")
        cache.with_suffix(".tmp").replace(cache)
        if dataset == "Peter":
            split_groups(batch)
            for split in ("train", "validation", "test"):
                save_csv(Path(f"data/splits/{split}.csv"), ["sample_id", "group_id"],
                         [r for r in batch if r["split"] == split])
        rows.extend(batch)
        print(dataset, len(batch), sum(r["annotation_count"] for r in batch), flush=True)
    report = Path("results/external_download.json")
    report.with_suffix(".tmp").write_text(json.dumps(files, indent=2), encoding="utf-8")
    report.with_suffix(".tmp").replace(report)
    save_csv(Path("data/manifests/external_datasets.csv"), FIELDS, rows)


if __name__ == "__main__":
    main()
