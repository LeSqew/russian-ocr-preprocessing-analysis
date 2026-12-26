"""Build page features and separate descriptive statistics for each annotation type."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import zipfile
import zlib

import cv2
import numpy as np
import pandas as pd
import shapely
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.image_quality import quality


MANIFEST = {"YAT": "yat19", "external": "external_datasets"}
WORKER = threading.local()


def annotation_unit(dataset, annotation_type):
    tokens = set(re.split("[^a-z]+", annotation_type.lower()))
    if tokens & {"word", "words"}:
        return "word"
    if tokens & {"line", "lines", "textline", "textlines"}:
        return "line"
    if dataset == "YAT" and annotation_type == "pseudo":
        return "line"
    if annotation_type in ("transcription", "page_text"):
        return annotation_type
    return "unknown"


def read_image(root, path, stack):
    file, sep, member = path.partition("::")
    file = root / file
    if sep:
        if not hasattr(WORKER, "archives"):
            WORKER.archives = {}
        if file not in WORKER.archives:
            WORKER.archives[file] = stack.enter_context(zipfile.ZipFile(file))
        data = WORKER.archives[file].read(member)
    else:
        data = file.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Cannot decode image")
    return image


def geometry(polygons, width, height, is_line):
    """Clip annotations and count overlaps only once in coverage."""
    bounds = shapely.box(0, 0, width, height)
    shapes = []
    invalid = 0
    for points in polygons:
        try:
            poly = shapely.Polygon(points)
            repaired = not poly.is_valid
            if repaired:
                poly = shapely.make_valid(poly)
            if not bounds.covers(poly):
                poly = poly.intersection(bounds)
            if poly.area > 0:
                shapes.append(poly)
            invalid += int(repaired or poly.is_empty or poly.area == 0)
        except (TypeError, ValueError, shapely.errors.GEOSException):
            invalid += 1
    objects = defaultdict(list)
    lines = []
    for poly in shapes:
        x0, y0, x1, y1 = poly.bounds
        objects["polygon_width"].append(x1 - x0)
        objects["polygon_height"].append(y1 - y0)
        objects["polygon_area"].append(poly.area)
        if is_line:
            objects["line_height"].append(y1 - y0)
            lines.append((y0, y1, x0, x1))
    lines.sort()
    for i, (top, bottom, left, right) in enumerate(lines):
        for y0, y1, x0, x1 in lines[i+1:]:
            if min(right, x1) > max(left, x0):
                objects["line_gap"].append(y0 - bottom)
                objects["line_spacing"].append((y0 + y1 - top - bottom) / 2)
                break
    union = float(shapely.union_all(shapes).area)
    return {
        "object_count": len(shapes), "invalid_polygons": invalid,
        "union_area": union, "coverage": union / (width * height),
    }, objects


def analyze_page(root, row, annotation, stack):
    page = {k: row.get(k, "") for k in (
        "dataset", "sample_id", "page_id", "document_id", "group_id", "annotation_type", "split"
    )}
    page["unit"] = annotation_unit(page["dataset"], page["annotation_type"])
    try:
        image = read_image(root, row["image_path"], stack)
    except (OSError, ValueError, KeyError, EOFError, zlib.error, zipfile.BadZipFile, cv2.error) as exc:
        return {**page, "status": "damaged", "error": type(exc).__name__}, {}, Counter(), None
    page.update(quality(image))
    digest = hashlib.sha256(image).hexdigest()
    page.update(status="ok", error="", blank=page["dynamic_range"] < 10)
    if annotation is None:
        page["status"] = "missing_annotation"
        return page, {}, Counter(), digest
    objects = {}
    if page["unit"] not in ("transcription", "page_text"):
        metrics, objects = geometry(annotation["polygons"], page["width"], page["height"],
                                    page["unit"] == "line")
        page.update(metrics)
    chars = Counter()
    texts = annotation.get("texts")
    if texts is not None:
        objects["text_length"] = [len(t) for t in texts if isinstance(t, str)]
        for text in texts:
            if isinstance(text, str):
                chars.update(text)
        page["text_count"] = len(objects["text_length"])
        page["empty_texts"] = objects["text_length"].count(0)
    page["empty_annotation"] = not page.get("object_count") and not any(texts or [])
    for name, values in objects.items():
        if values:
            page[name + "_mean"] = float(np.mean(values))
    return page, objects, chars, digest


def summarize(rows):
    pages = [r[0] for r in rows]
    resolutions = Counter()
    chars = Counter()
    seen = set()
    values = defaultdict(list)
    for page, objects, counts, digest in rows:
        chars.update(counts)
        if digest is None:
            continue
        w, h = page["width"], page["height"]
        resolutions[f"{w}x{h}"] += 1
        key = (w, h, digest)
        page["duplicate"] = key in seen
        seen.add(key)
        values["megapixels"].append(w * h / 1e6)
        for name, value in page.items():
            if type(value) in (int, float) and not name.endswith("_mean"):
                values[name].append(value)
        for name, items in objects.items():
            values[name].extend(items)
    total_chars = chars.total()
    stats = {
        "dataset": pages[0]["dataset"], "annotation_type": pages[0]["annotation_type"],
        "unit": pages[0]["unit"],
        "pages": len(pages),
        "documents": len({p["document_id"] for p in pages if p["document_id"]}) or None,
        "groups": len({p["group_id"] for p in pages if p["group_id"]}) or None,
        "damaged": sum(p["status"] == "damaged" for p in pages),
        "missing_annotations": sum(p["status"] == "missing_annotation" for p in pages),
        "blank_pages": sum(p.get("blank", False) for p in pages),
        "empty_annotations": sum(p.get("empty_annotation", False) for p in pages),
        "duplicates": sum(resolutions.values()) - len(seen),
        "objects": sum(values["object_count"]) if values["object_count"] else None,
        "invalid_polygons": sum(values["invalid_polygons"]) if values["invalid_polygons"] else None,
        "resolutions": dict(resolutions),
        "texts": sum(values["text_count"]) if values["text_count"] else None,
        "empty_texts": sum(values["empty_texts"]) if values["empty_texts"] else None,
        "character_counts": dict(chars) if values["text_count"] else None,
        "character_frequencies": ({c: n / total_chars for c, n in chars.items()}
                                  if chars else None),
        "historical_counts": ({c: chars[c] for c in "ѢѣІіѲѳѴѵѦѧѪѫѮѯѰѱѠѡѺѻѾѿꙊꙋЪъ"}
                              if values["text_count"] else None),
    }
    for name in ("line_gap", "line_height", "line_spacing", "text_length",
                 "polygon_area", "polygon_width", "polygon_height"):
        values.setdefault(name, [])
    for name, items in values.items():
        stats[name + "_mean"] = float(np.mean(items)) if items else None
        stats[name + "_median"] = float(np.median(items)) if items else None
    return stats


def analyze(root, selection):
    manifest = root / "data/manifests" / (MANIFEST[selection] + ".csv")
    rows = pd.read_csv(manifest, dtype=str, keep_default_na=False).to_dict("records")
    cache = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        with (root / "data/cache" / (dataset + ".jsonl")).open(encoding="utf-8-sig") as file:
            for line in file:
                item = json.loads(line)
                cache[dataset, str(item["sample_id"])] = item
    groups = defaultdict(list)
    pages = []
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=4) as pool:
        def process(row):
            return analyze_page(root, row, cache.get((row["dataset"], row["sample_id"])), stack)

        for result in tqdm(pool.map(process, rows), total=len(rows), desc=selection, mininterval=15):
            page = result[0]
            groups[page["dataset"], page["annotation_type"]].append(result)
            pages.append(page)
    stats = [summarize(group) for group in groups.values()]
    name = "yat19" if selection == "YAT" else "external"
    frame = pd.DataFrame(pages)
    for field in ("sample_id", "group_id", "coverage", *quality(np.zeros((1, 1, 3), np.uint8))):
        if field not in frame:
            frame[field] = None
    frame.to_csv(root / f"results/{name}_image_quality.csv", index=False)
    return stats


def run(root, dataset=None):
    cv2.setNumThreads(1)
    results = root / "results"
    results.mkdir(exist_ok=True)
    path = results / "datasets_statistics.json"
    stats = []
    if dataset and path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        stats = [s for s in previous if (s["dataset"] == "YAT") != (dataset == "YAT")]
    for selection in ([dataset] if dataset else MANIFEST):
        stats.extend(analyze(root, selection))
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame([{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v
                   for k, v in record.items()} for record in stats]).to_csv(
        results / "datasets_statistics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=MANIFEST)
    run(ROOT, parser.parse_args().dataset)
