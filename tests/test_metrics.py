import json

import pandas as pd
import pytest

from scripts.evaluate import FEATURES, FIELDS, evaluate
from src.evaluation import aggregate, match, score


def box(x, w=10):
    return [[x, 0], [x + w, 0], [x + w, 10], [x, 10]]


def test_empty_and_duplicate():
    assert score([], [])["f1_50"] == 1
    assert score([], [box(0)])["f1_50"] == 0
    assert score([box(0)], [])["f1_50"] == 0
    result = score([box(0)], [box(0)] * 2)
    assert result["false_positive_50"] == 1
    assert result["f1_75"] == pytest.approx(2 / 3)
    assert len(result) == 15
    json.dumps(result, allow_nan=False)


def test_assignment_maximizes_cardinality_then_iou():
    refs = [box(0), box(3)]
    preds = [box(0), box(-3)]
    assert [(i, j) for i, j, _ in match(refs, preds)] == [(0, 1), (1, 0)]
    assert match(refs, preds, .75) == [(0, 0, 1.)]
    assert match(refs, refs[::-1]) == [(0, 1, 1.), (1, 0, 1.)]
    assert score(refs, preds)["true_positive_75"] == 1


def test_actual_polygons_and_thresholds():
    triangle = [[0, 0], [10, 0], [0, 10]]
    assert match([triangle], [box(0)]) == [(0, 0, .5)]
    assert not match([triangle], [[[10, 10], [10, 0], [0, 10]]])
    assert score([box(0)], [box(0, 7.5)])["f1_75"] == 1
    assert match([triangle, box(20), []], [box(20)]) == [(1, 0, 1.)]
    assert not match([[[0, 0], [1, 0], [2, 0]]], [box(0)])


def test_pooled():
    df = pd.DataFrame([score([box(0)], [box(0, 5)]),
                       score([box(0), box(20)], [box(0), box(20), box(40)])])
    m = aggregate(df)
    assert m["f1_50"] == pytest.approx(6 / 7)
    assert m["mean_iou"] == pytest.approx(2.5 / 3)
    assert m["count_mae"] == .5
    assert m["count_rmse"] == pytest.approx(.5 ** .5)
    json.dumps(m, allow_nan=False)


def test_reports(tmp_path):
    runs = []
    for dataset, prefix in [("Peter", "external"), ("YAT", "yat19")]:
        quality = []
        for i in range(4):
            page = f"00{i}"
            quality.append(dict(dataset=dataset, sample_id=page, group_id=str(i // 2),
                                **{k: i for k in FEATURES}))
            for method in ["P00", "P01"]:
                ok = (dataset == "YAT") == (method == "P01")
                runs.append(dict(dataset=dataset, method=method, sample_id=page, split="test",
                                 preprocessing_time_ms=1, inference_time_ms=2,
                                 **score([box(0)], [box(0)] if ok else [])))
        if dataset == "Peter":
            quality.append({**quality[0], "dataset": "School"})
        pd.DataFrame(quality).assign(noise=0).to_csv(
            tmp_path / f"{prefix}_image_quality.csv", index=False)
    pd.DataFrame(runs).to_csv(tmp_path / "runs.csv", index=False)
    evaluate(tmp_path, repeats=50)
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert list(metrics) == FIELDS
    assert (metrics.total_time_ms == 3).all()
    effects = pd.read_csv(tmp_path / "preprocessing_effects.csv").set_index("dataset")
    assert effects.loc["YAT", "delta_f1"] == 1
    assert effects.loc["Peter", "degraded_share"] == 1
    groups = pd.read_csv(tmp_path / "quality_groups.csv")
    assert groups[groups.feature == "noise"].pages.tolist() == [4] * 4
    assert set(pd.read_csv(tmp_path / "correlations.csv").target) == {
        "f1_50", "recall_50", "delta_f1_50", "delta_recall_50"}
    stats = json.loads((tmp_path / "statistical_analysis.json").read_text())
    assert len(stats["comparisons"]) == 2
    for row in stats["comparisons"]:
        assert row["paired_groups"] == 2
        assert row["ci_low"] == row["ci_high"] == row["delta_f1_50"]
