"""Cross-check exported artifacts without using the detector."""

import json
import re
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from docx import Document

from scripts.train import FEATURES, METHODS, WEIGHTS, select


def audit():
    root = Path("results")
    metrics = pd.read_csv(root / "metrics.csv")
    runs = pd.read_csv(root / "runs.csv")
    manifest = pd.read_csv("data/manifests/yat19.csv").set_index("sample_id")
    pages = pd.read_csv(root / "yat19_page_results.csv").set_index("sample_id")
    summary = json.loads((root / "yat19_summary.json").read_bytes())
    assert len(manifest) == len(pages) == summary["pages"] == 5000
    assert manifest.index.is_unique and manifest.index.equals(pages.index)
    assert summary["errors"] == 0 and pages.status.eq("ok").all()
    assert pages.baseline_reference_objects.eq(manifest.annotation_count).all()
    for label in ["baseline", "processed"]:
        with (root / f"yat19_predictions_{label}.jsonl").open(encoding="utf8") as f:
            for (sid, row), line in zip(pages.iterrows(), f, strict=True):
                record = json.loads(line)
                assert record["sample_id"] == sid
                assert (
                    len(record["polygons"])
                    == len(record["scores"])
                    == row[label + "_predicted_objects"]
                )
                if record["polygons"]:
                    a = np.asarray(record["polygons"])
                    assert (a >= 0).all() and (a <= [row.width, row.height]).all()
                    assert (np.asarray(record["scores"]) <= 1).all()
        full = metrics[
            (metrics.split == "full")
            & (metrics.method == ("P00" if label == "baseline" else summary["method"]))
        ]
        assert np.isclose(full.f1_50.item(), summary[label]["f1_50"])
    assert not runs.duplicated(["dataset", "split", "method", "sample_id"]).any()
    for row in metrics.itertuples():
        group = runs[
            (runs.dataset == row.dataset) & (runs.split == row.split) & (runs.method == row.method)
        ]
        assert len(group) == row.pages
        for threshold in [50, 75]:
            tp = int(group[f"true_positive_{threshold}"].sum())
            denominator = group.reference_objects.sum() + group.predicted_objects.sum()
            assert np.isclose(
                getattr(row, f"f1_{threshold}"), 2 * tp / denominator if denominator else 1
            )
    ext = pd.read_csv("data/manifests/external_datasets.csv")
    peter = ext[ext.dataset == "Peter"]
    assert peter.groupby("group_id").split.nunique().max() == 1
    training = pd.read_csv(root / "ml_training_dataset.csv")
    assert set(training.sample_id) == set(peter[peter.split == "train"].sample_id)
    model = joblib.load(WEIGHTS)
    assert list(model["model"].feature_names_in_) == FEATURES
    q = pd.read_csv(root / "external_image_quality.csv").set_index("sample_id")
    test = runs[(runs.split == "test") & (runs.method == "P09")]
    chosen = select(model["model"].predict(q.loc[test.sample_id, FEATURES]), model["order"])
    assert (chosen == test.chosen).all()
    assert set(METHODS) <= set(metrics.method)
    assert len(pd.read_csv(root / "robustness_experiments.csv")) == 28
    assert len(pd.read_csv(root / "error_analysis.csv")) >= 10
    doc = Document("report/report.docx")
    body = "\n".join(
        [p.text for p in doc.paragraphs]
        + [cell.text for t in doc.tables for row in t.rows for cell in row.cells]
    )
    assert "YAT" in body and "Peter" in body and Path("report/report.pdf").stat().st_size > 10000
    import pymupdf
    from pptx import Presentation

    slides = Presentation("report/defense.pptx").slides
    assert len(slides) == 8
    deck = " ".join(shape.text for slide in slides for shape in slide.shapes if shape.has_text_frame)
    with pymupdf.open("report/report.pdf") as pdf:
        assert 18 <= len(pdf) <= 25
        pdf_text = " ".join(page.get_text() for page in pdf)
    for r in metrics.query("split=='full' or (split=='test' and method in ['P00','P09'])").itertuples():
        token = f"{r.f1_50:.3f}".replace(".", ",")
        assert token in body and token in pdf_text, token
        assert f"{r.f1_50:.4f}".replace(".", ",") in deck
    for path in ["README.md", "FINAL_SUMMARY.md"]:
        md = Path(path).read_text(encoding="utf8")
        for row in metrics.query(
            "split=='full' or (split=='test' and method in ['P00','P09'])"
        ).itertuples():
            assert f"{row.f1_50:.4f}" in md
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf8").split("\0")
    forbidden = re.compile(
        r"(?:^|/)(?:\.env|data/(?:cache|raw)|private/|examples/)|\.(?:onnx|zip|jsonl|pem)$"
    )
    secret = re.compile(
        rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
    )
    for path in filter(bool, files):
        assert not forbidden.search(path), path
        file = Path(path)
        assert file.stat().st_size < 12_000_000, path
        assert not secret.search(file.read_bytes()), path
    print(
        "OK:",
        len(pages),
        "YAT;",
        len(ext),
        "external;",
        len(metrics),
        "metrics;",
        len(files) - 1,
        "tracked",
    )


if __name__ == "__main__":
    audit()
