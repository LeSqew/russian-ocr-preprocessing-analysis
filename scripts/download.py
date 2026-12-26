"""Из корня проекта: python scripts/download.py [--download-only]."""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np

REPO = "konstantinkozhin/YAT-19"
REV = "df85fc973923d82ee7fcddb76cccb6694a9c8a7a"
RAW = Path("data/raw/YAT")
IMAGES = "images 1440/images 1.zip"
LABELS = "jsons/jsons 1.zip"
META = "metadata.csv"
# Sizes and LFS SHA-256 from the Hugging Face dataset API at REV.
FILES = {
    IMAGES: (2461605598, "85c01d8773561351916321c95d0be32786af76e5ca664835e48b910bf810b3d3"),
    LABELS: (16130078, "0e70c57a8c6f5e15a23630c8c2e8f9c5d536e411aa83dfadd88b5cf26dab2e80"),
    META: (12571075, "8cd845903155be343acd27bd6a94779ef0f9c5b99c13d3a8ce89571aa73dfe98"),
}


def valid(path, size, digest):
    if not path.exists() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download(name):
    size, digest = FILES[name]
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{quote(name)}"
    path = RAW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if not valid(path, size, digest):
        for attempt in range(4):
            offset = part.stat().st_size if part.exists() else 0
            if offset >= size:
                if valid(part, size, digest):
                    break
                part.unlink()
                offset = 0
            try:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with urlopen(Request(url, headers=headers), timeout=90) as response:
                    resume = response.status == 206
                    if resume and not response.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise OSError("Unexpected range")
                    with part.open("ab" if resume else "wb") as out:
                        shutil.copyfileobj(response, out, 1024 * 1024)
                if valid(part, size, digest):
                    break
                raise OSError(f"Size or SHA-256 mismatch: {name}")
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        part.replace(path)
    return dict(dataset="YAT", repo_id=REPO, revision=REV, filename=name,
                url=url, local_path=path.as_posix(), size_bytes=size, sha256=digest,
                downloaded_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())


def write_download_manifest(records):
    path = Path("results/download_manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = path.with_name("external_download.json")
    external = json.loads(extra.read_text("utf-8-sig")) if extra.exists() else []
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records + external, indent=2, ensure_ascii=False), "utf-8")
    tmp.replace(path)


def scale_polygons(coco, filename, width, height):
    image, = coco["images"]
    if image["file_name"] != filename or min(image["width"], image["height"]) <= 0:
        raise ValueError(f"Invalid COCO image: {filename}")
    sx, sy = width / image["width"], height / image["height"]
    if abs(sx / sy - 1) > 0.005:
        raise ValueError(f"Aspect ratio mismatch: {filename}")
    polygons = []
    for ann in coco["annotations"]:
        points, = ann["segmentation"]
        if ann["image_id"] != image["id"] or len(points) != 8 or ann["area"] <= 0:
            raise ValueError(f"Invalid annotation: {filename}")
        polygon = []
        for x, y in zip(points[::2], points[1::2]):
            if not (0 <= x <= image["width"] and 0 <= y <= image["height"]):
                raise ValueError(f"Out of bounds: {filename}")
            polygon.append([round(x * sx, 6), round(y * sy, 6)])
        area = sum(x * v - y * u for (x, y), (u, v) in zip(polygon, polygon[1:] + polygon[:1]))
        if not math.isfinite(area) or area == 0:
            raise ValueError(f"Degenerate polygon: {filename}")
        polygons.append(polygon)
    return polygons


def members(archive, extension):
    names = [n for n in archive.namelist() if n.lower().endswith(extension)]
    mapping = {Path(n).stem: n for n in names}
    if len(mapping) != len(names):
        raise ValueError("Duplicate ZIP member stem")
    return mapping


def rows(images, labels, metadata, cache):
    jpg, js = members(images, ".jpg"), members(labels, ".json")
    if jpg.keys() != js.keys() or len(jpg) != 5000:
        raise ValueError(f"Expected 5000 matching pairs, got {len(jpg)} and {len(js)}")
    for i, stem in enumerate(sorted(jpg), 1):
        sample_id = f"Y{i:05d}"
        filename = Path(jpg[stem]).name
        info = metadata[filename]
        # Reading each member to EOF also verifies ZIP CRC-32.
        data = images.read(jpg[stem])
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            raise ValueError(f"Invalid JPEG: {filename}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unreadable: {filename}")
        height, width = image.shape
        coco = json.loads(labels.read(js[stem]))
        polygons = scale_polygons(coco, filename, width, height)
        cache.write(json.dumps(dict(sample_id=sample_id, polygons=polygons),
                               separators=(",", ":")) + "\n")
        document = info["archive_url"].rsplit("/", 1)[-1]
        yield dict(dataset="YAT", sample_id=sample_id, page_id=stem,
                   document_id=document, group_id=document, source=info["archive_url"],
                   image_path=f"{(RAW / IMAGES).as_posix()}::{jpg[stem]}",
                   width=width, height=height, image_format="JPEG",
                   annotation_type="pseudo", annotation_count=len(polygons),
                   transcription_available=any(a.get("text") for a in coco["annotations"]),
                   split="unassigned", processing_status="ok")


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def experiment_ids(records):
    return [{"sample_id": r["sample_id"]} for r in random.Random(42).sample(records, 300)]


def build():
    cache = Path("data/cache/YAT.jsonl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with (RAW / META).open(encoding="utf-8-sig", newline="") as stream:
        metadata = {row["filename"]: row for row in csv.DictReader(stream)}
    tmp = cache.with_suffix(".tmp")
    with ZipFile(RAW / IMAGES) as images, ZipFile(RAW / LABELS) as labels, \
            tmp.open("w", encoding="utf-8") as out:
        records = list(rows(images, labels, metadata, out))
    tmp.replace(cache)
    write_csv(Path("data/manifests/yat19.csv"), records)
    write_csv(Path("data/splits/yat19_experiments.csv"), experiment_ids(records))
    print(len(records), "pages,", sum(r["annotation_count"] for r in records), "polygons,",
          len({r["document_id"] for r in records}), "documents")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    write_download_manifest([download(name) for name in FILES])
    if not args.download_only:
        build()
