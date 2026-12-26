"""Full YAT pass or inference on user-supplied images without annotations."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from scripts.run_experiments import measure, run, samples, signature
from scripts.train import FEATURES, WEIGHTS, select
from src.analysis.image_quality import quality
from src.core import Detector, P, cached, load_image, preprocess, restore
from src.evaluation import aggregate


def predict_yat(device="auto", limit=None):
    fixed = json.loads(Path("results/selection.json").read_bytes())["fixed"]
    df = samples("YAT", full=True, limit=limit)
    methods = ["P00", fixed]
    run(df, methods, device)
    table = pd.DataFrame(measure(df, methods))
    pages = pd.read_csv("results/yat19_image_quality.csv").set_index("sample_id").loc[df.index].copy()
    pages["chosen"] = fixed
    policy = joblib.load(WEIGHTS)
    start = perf_counter()
    pages["ml_chosen"] = select(policy["model"].predict(pages[FEATURES]), policy["order"])
    selection_ms = (perf_counter() - start) * 1000 / len(pages)
    pages["status"] = "ok"
    summary = {
        "pages": len(pages),
        "errors": 0,
        "method": fixed,
        "annotation_source": "PP-OCRv6 pseudo",
    }
    for method, label in zip(methods, ["baseline", "processed"]):
        part = table[table.method == method].set_index("sample_id")
        assert part.index.equals(df.index)
        summary[label] = aggregate(part)
        pages = pages.join(part.drop(columns=["chosen", "split", "dataset"]).add_prefix(label + "_"))
        with Path(f"results/yat19_predictions_{label}.jsonl").open("w", encoding="utf8") as f:
            for sid in part.index:
                record = cached(sid, method)
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
    # Reuse detections whenever the selector chooses one of the two complete runs.
    parts = []
    for method, group in pages.groupby("ml_chosen"):
        if method in methods:
            selected = table[(table.method == method) & table.sample_id.isin(group.index)].copy()
        else:
            run(df.loc[group.index], [method], device)
            selected = pd.DataFrame(measure(df.loc[group.index], [method]))
        parts.append(selected)
    adaptive = pd.concat(parts, ignore_index=True)
    adaptive["method"] = "P09"
    adaptive["preprocessing_time_ms"] += selection_ms
    assert len(adaptive) == adaptive.sample_id.nunique() == len(pages)
    summary["adaptive"] = aggregate(adaptive)
    summary["adaptive_methods"] = pages.ml_chosen.value_counts().to_dict()
    summary["selection_ms_per_page"] = selection_ms
    table = pd.concat([table, adaptive], ignore_index=True)
    pages.to_csv("results/yat19_page_results.csv")
    runs = pd.read_csv("results/runs.csv")
    pd.concat([runs[runs.split != "full"], table], ignore_index=True).to_csv(
        "results/runs.csv", index=False
    )
    Path("results/yat19_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)


def paths(source: Path):
    formats = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
    if source.is_dir():
        return [str(p) for p in sorted(source.rglob("*")) if p.suffix.lower() in formats]
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            return [f"{source}::{n}" for n in z.namelist() if Path(n).suffix.lower() in formats]
    return [str(source)]


def predict_files(args):
    items = paths(args.input)
    if args.pages:
        selected = set(args.pages.read_text(encoding="utf-8-sig").splitlines())
        items = [s for s in items if Path(s.split("::")[-1]).name in selected or s in selected]
    if not items:
        raise ValueError("Список изображений пуст")
    auto = args.method == "auto"
    policy = joblib.load(WEIGHTS) if auto else None
    sig = (
        signature()
        + args.method
        + args.device
        + (hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() if auto else "")
    )
    args.output.mkdir(exist_ok=True, parents=True)
    model = None
    failures = []
    for source in tqdm(items[: args.limit]):
        file = Path(source.split("::")[0])
        key = hashlib.sha256(f"{sig}:{source}:{file.stat().st_mtime_ns}".encode()).hexdigest()[:16]
        target = args.output / (key + ".json")
        overlay = target.with_suffix(".jpg")
        if args.resume and target.exists() and (not args.visualize or overlay.exists()):
            continue
        try:
            if model is None:
                model = Detector(args.device)
            image = load_image(source)
            start = perf_counter()
            q = quality(image)
            method = args.method
            if auto:
                scores = policy["model"].predict(pd.DataFrame([q])[FEATURES])
                method = str(select(scores, policy["order"])[0])
            view, matrix = preprocess(image, method, q)
            pred, confidence = model.detect(view)
            boxes = restore(pred, matrix, image.shape)
            record = {
                "source": source,
                "status": "ok",
                "method": method,
                "quality": q,
                "affine": matrix.tolist(),
                "polygons": boxes,
                "scores": confidence,
                "total_ms": (perf_counter() - start) * 1000,
            }
            if args.visualize:
                cv2.polylines(image, [np.int32(p) for p in boxes], True, (255, 0, 0), 2)
                cv2.imencode(".jpg", image)[1].tofile(overlay)
            target.write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")
        except Exception as exc:
            failures.append({"source": source, "status": "failed", "error": str(exc)})
    if failures:
        pd.DataFrame(failures).to_csv(args.output / "failed.csv", index=False)
        raise RuntimeError(f"Ошибок: {len(failures)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", type=Path, help="Нет пути: весь YAT")
    parser.add_argument("--method", choices=P["methods"] + ["auto"], default="auto")
    parser.add_argument("--pages", type=Path, help="Имена файлов по одному на строке")
    parser.add_argument("--device", choices=["auto", "cpu", "dml"], default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("examples/predictions"))
    args = parser.parse_args()
    if args.input:
        predict_files(args)
    else:
        predict_yat(args.device, args.limit)
