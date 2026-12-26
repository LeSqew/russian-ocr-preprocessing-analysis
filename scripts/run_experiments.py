"""Run fixed methods. Cache raw detections independently from metric tables."""

import argparse
import hashlib
import json
import logging
from functools import lru_cache
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import pandas as pd
from tqdm import tqdm

from src.core import (
    CONFIG,
    Detector,
    P,
    cache_path,
    cached,
    load_image,
    preprocess,
    references,
    restore,
)
from src.evaluation import score


def signature():
    h = hashlib.sha256(json.dumps([CONFIG["detector"], P], sort_keys=True).encode())
    for file in ("src/core.py", "src/analysis/image_quality.py"):
        if Path(file).exists():
            h.update(Path(file).read_bytes())
    return h.hexdigest()


def samples(dataset, full=False, limit=None):
    target = dataset == "YAT"
    name = "yat19" if target else "external_datasets"
    df = pd.read_csv(f"data/manifests/{name}.csv").query("dataset==@dataset").set_index("sample_id")
    if not df.index.is_unique or df.empty:
        raise ValueError(dataset)
    quality = pd.read_csv(
        "results/" + ("yat19" if target else "external") + "_image_quality.csv"
    ).set_index("sample_id")
    df = df.join(quality.drop(columns=quality.columns.intersection(df.columns)), validate="one_to_one")
    if full:
        df["split"] = "full"
    elif target:
        ids = pd.read_csv("data/splits/yat19_experiments.csv").sample_id
        rest = df.drop(ids)
        hard = {}
        for feature, largest in [
            ("contrast", False),
            ("angle", True),
            ("background", True),
            ("sharpness", False),
            ("dark_density", True),
            ("dark_density", False),
        ]:
            series = rest[feature].abs().drop(list(hard))
            for idx in series.sort_values(ascending=not largest).head(8).index:
                hard[idx] = feature + ("_high" if largest else "_low")
        pd.Series(hard, name="criterion").to_csv("data/splits/hard.csv", index_label="sample_id")
        df = df.loc[list(ids) + list(hard)]
        df["split"] = "random"
        df.loc[list(hard), "split"] = "hard"
    if limit:
        df = df.groupby("split").head(limit)
    if df.angle.isna().any():
        raise ValueError("Отсутствуют признаки страниц")
    return df


def bounded_map(pool, fn, items, buffer=4):
    queue = deque()
    for item in items:
        queue.append(pool.submit(fn, item))
        if len(queue) >= buffer:
            yield queue.popleft().result()
    for future in queue:
        yield future.result()


def run(df, methods, device="auto", resume=True):
    """Three stages overlap: decode/preprocess, serialized DirectML, postprocess."""
    detector = None
    sig = signature()
    errors = []
    read = lru_cache(maxsize=2)(load_image)

    def jobs():
        for sid, q in df.iterrows():
            for method in methods:
                key = hashlib.sha256(
                    f"{sig}:{q.image_path}:{q.get('sha256','')}:{q.angle}:{q.skew_confidence}:{device}".encode()
                ).hexdigest()
                path = cache_path(sid, method)
                if resume and path.exists() and cached(sid, method)["signature"] == key:
                    continue
                yield sid, q, method, key

    def prepare(job):
        sid, q, method, key = job
        try:
            image = read(q.image_path)
            start = perf_counter()
            view, m = preprocess(image, method, q)
            return (
                view,
                image.shape,
                m,
                {
                    "sample_id": sid,
                    "method": method,
                    "signature": key,
                    "preprocessing_time_ms": (perf_counter() - start) * 1000,
                    "affine": m.tolist(),
                },
            )
        except Exception as exc:
            errors.append({"sample_id": sid, "method": method, "error": str(exc)})
            logging.getLogger(__name__).exception("Ошибка подготовки %s", sid)

    def finish(out, shape, m, row, elapsed):
        t = perf_counter()
        pred, scores = Detector.decode(*out)
        polygons = restore(pred, m, shape)
        row.update(
            polygons=polygons,
            scores=scores,
            inference_time_ms=elapsed + (perf_counter() - t) * 1000,
            backend=detector.backend,
        )
        path = cache_path(row["sample_id"], row["method"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(row, separators=(",", ":")), encoding="utf8")
        temp.replace(path)

    with ThreadPoolExecutor(2) as pre, ThreadPoolExecutor(2) as post:
        pending = deque()
        for item in tqdm(bounded_map(pre, prepare, jobs()), desc="DB", mininterval=20):
            if item is None:
                continue
            view, shape, m, row = item
            if detector is None:
                detector = Detector(device)
            t = perf_counter()
            out = detector.forward(view)
            pending.append(post.submit(finish, out, shape, m, row, (perf_counter() - t) * 1000))
            if len(pending) >= 6:
                pending.popleft().result()
        for future in pending:
            future.result()
    if errors:
        pd.DataFrame(errors).to_csv("results/failed_pages.csv", index=False)
        raise RuntimeError("Ошибки обработки: см. results/failed_pages.csv")


def measure(df, methods):
    dataset = df.dataset.iloc[0]
    refs = references(dataset)
    for sid, q in tqdm(df.iterrows(), total=len(df), desc="IoU", mininterval=20):
        for method in methods:
            r = cached(sid, method)
            yield dict(
                sample_id=sid,
                dataset=dataset,
                split=q.split,
                method=method,
                chosen=method,
                annotation_level="line",
                annotation_source="PP-OCRv6 pseudo" if dataset == "YAT" else "Digital Peter",
                preprocessing_time_ms=r["preprocessing_time_ms"],
                inference_time_ms=r["inference_time_ms"],
                **score(refs[sid], r["polygons"]),
            )


def experiment(dataset, device="auto", limit=None):
    df = samples(dataset, limit=limit)
    run(df, P["methods"], device)
    result = pd.DataFrame(measure(df, P["methods"]))
    result.to_csv(f"data/cache/{dataset}_runs.csv", index=False)
    print(result.groupby(["split", "method"]).f1_50.mean())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["YAT", "Peter", "both"], default="both")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.baseline:
        run(samples("YAT", True, args.limit), ["P00"], args.device)
    else:
        for dataset in ["Peter", "YAT"] if args.dataset == "both" else [args.dataset]:
            experiment(dataset, args.device, args.limit)
