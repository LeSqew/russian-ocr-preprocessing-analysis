from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest


def test_cli():
    result = subprocess.run(
        [sys.executable, "scripts/run_pipeline.py", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0 and "--smoke-test" in result.stdout


def test_offline_resume(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from scripts import run_experiments as r

    path = tmp_path / "test.png"
    cv2.imencode(".png", np.ones((32, 32, 3), np.uint8))[1].tofile(path)

    class Mock:
        backend = "test"

        def __init__(self, device):
            pass

        def forward(self, image):
            return (image,)

        @staticmethod
        def decode(image):
            return [], []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(r, "Detector", Mock)
    monkeypatch.setattr(r, "signature", lambda: "v1")
    df = pd.DataFrame([dict(image_path=str(path), angle=0, skew_confidence=0)], index=["demo"])
    r.run(df, ["P00"])
    monkeypatch.setattr(r, "Detector", lambda _: pytest.fail("Повторный инференс"))
    r.run(df, ["P00"])


def test_processed_ids():
    if not Path("results/yat19_page_results.csv").exists():
        pytest.skip("Нужен полный прогон")
    ids = pd.read_csv("data/manifests/yat19.csv").sample_id
    pages = pd.read_csv("results/yat19_page_results.csv")
    assert ids.nunique() == len(pages) == 5000
    assert set(ids) == set(pages.sample_id) and pages.status.eq("ok").all()
