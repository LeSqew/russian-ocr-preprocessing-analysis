"""Paired perturbations of held-out Peter pages; no transformations accumulate."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from scripts.run_experiments import samples, signature
from src.analysis.image_quality import quality
from src.core import CONFIG, Detector, load_image, preprocess, references, restore, rotate
from src.evaluation import aggregate, score

REPAIR = {
    "blur": "P06",
    "noise": "P05",
    "contrast": "P02",
    "brightness": "P02",
    "jpeg": "P05",
    "rotation": "P07",
    "shadow": "P04",
}


def degrade(image, kind, level, seed):
    affine = np.eye(2, 3)
    if kind == "rotation":
        return rotate(image, level)
    if kind == "blur":
        view = cv2.GaussianBlur(image, (0, 0), level)
    elif kind == "jpeg":
        view = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, level])[1], 1)
    elif kind == "noise":
        view = (
            image + np.random.default_rng(seed).standard_normal(image.shape, dtype=np.float32) * level
        )
    elif kind == "brightness":
        view = image.astype(np.float32) + level
    elif kind == "contrast":
        view = 128 + (image.astype(np.float32) - 128) * level
    elif kind == "shadow":
        view = image * np.linspace(1 - level, 1, image.shape[1], dtype=np.float32)[None, :, None]
    else:
        raise ValueError(kind)
    return np.clip(view, 0, 255).astype("uint8"), affine


def robustness(device="auto", limit=None):
    test = samples("Peter").query("split=='test'").sample(frac=1, random_state=42).head(limit or 20)
    refs = references("Peter")
    detector = None
    rows = []
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + json.dumps(CONFIG).encode()
        + signature().encode()
        + device.encode()
    ).hexdigest()
    root = Path("data/cache/robust") / fingerprint[:12]
    root.mkdir(exist_ok=True, parents=True)
    for sid, page in tqdm(test.iterrows(), total=len(test), mininterval=15):
        path = root / f"{sid}.json"
        if path.exists():
            rows.extend(json.loads(path.read_bytes()))
            continue
        if detector is None:
            detector = Detector(device)
        image = load_image(page.image_path)
        part = []
        for kind, levels in CONFIG["distortions"].items():
            for level in levels:
                seed = int(hashlib.sha256((sid + "42").encode()).hexdigest()[:8], 16)
                view, m = degrade(image, kind, level, seed)
                q = quality(view) if kind == "rotation" else {}
                for method in ["P00", REPAIR[kind]]:
                    t = perf_counter()
                    inp, a = preprocess(view, method, q)
                    pred, _ = detector.detect(inp)
                    mat = a @ np.vstack([m, [0, 0, 1]])
                    pred = restore(pred, mat, image.shape)
                    part.append(
                        dict(
                            sample_id=sid,
                            distortion=kind,
                            level=level,
                            method=method,
                            time_ms=(perf_counter() - t) * 1000,
                            **score(refs[sid], pred),
                        )
                    )
        path.write_text(json.dumps(part), encoding="utf8")
        rows.extend(part)
    df = pd.DataFrame(rows)
    df.to_csv("results/robustness_pages.csv", index=False)
    clean = pd.read_csv("data/cache/Peter_runs.csv")
    clean = clean[clean.sample_id.isin(test.index) & (clean.method == "P00")]
    assert len(clean) == len(test)
    out = []
    for (kind, level, method), g in df.groupby(["distortion", "level", "method"]):
        s = aggregate(g)
        out.append(
            dict(
                distortion=kind,
                level=level,
                method=method,
                **s,
                clean_f1=aggregate(clean)["f1_50"],
                clean_recall=aggregate(clean)["recall_50"],
            )
        )
    pd.DataFrame(out).to_csv("results/robustness_experiments.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int)
    robustness(**vars(parser.parse_args()))
