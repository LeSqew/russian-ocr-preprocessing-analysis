"""Offline integration check: new cache, same original ZIP members and settings."""

import os
from pathlib import Path
import shutil
import tempfile

import pandas as pd

from scripts.run_pipeline import smoke


def main():
    source = Path.cwd()
    before = pd.read_csv("data/cache/smoke.csv")
    work = source / "private"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        sandbox = Path(tmp)
        shutil.copytree("configs", sandbox / "configs")
        for folder in ["data/cache", "data/manifests", "data/splits", "results", "weights"]:
            (sandbox / folder).mkdir(parents=True)
        for file in [
            "weights/det.onnx",
            "results/yat19_image_quality.csv",
            "results/external_image_quality.csv",
            "data/splits/yat19_experiments.csv",
            "data/cache/YAT.jsonl",
            "data/cache/Peter.jsonl",
        ]:
            shutil.copyfile(file, sandbox / file)
        for file in Path("data/manifests").glob("*.csv"):
            manifest = pd.read_csv(file)
            manifest.image_path = manifest.image_path.map(lambda loc: str(source) + "/" + loc)
            manifest.to_csv(sandbox / file, index=False)
        try:
            os.chdir(sandbox)
            smoke(2, "auto")
            after = pd.read_csv("data/cache/smoke.csv")
        finally:
            os.chdir(source)
    keys = ["dataset", "split", "sample_id", "method"]
    fields = [
        "reference_objects",
        "predicted_objects",
        "true_positive_50",
        "true_positive_75",
        "f1_50",
        "f1_75",
    ]
    pd.testing.assert_frame_equal(
        before.set_index(keys)[fields].sort_index(),
        after.set_index(keys)[fields].sort_index(),
        check_exact=True,
    )
    print(f"Verified {len(after)} rows, {after.sample_id.nunique()} real pages")


if __name__ == "__main__":
    main()
