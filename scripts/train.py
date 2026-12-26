"""Train exclusively on Peter train. Freeze the active comparator on validation."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from src.core import CONFIG, P
from src.evaluation import aggregate

T = CONFIG["training"]
FEATURES = T["features"]
METHODS = P["methods"]
WEIGHTS = Path("weights/preprocessing_selector.joblib")


def select(prediction, order):
    """Choose cheapest among methods within 0.002 predicted F1 of best."""
    eligible = prediction >= prediction.max(axis=1, keepdims=True) - T["tolerance"]
    indices = [METHODS.index(method) for method in order]
    return np.asarray(order)[eligible[:, indices].argmax(axis=1)]


def fit(x, y):
    return RandomForestRegressor(
        n_estimators=T["trees"], min_samples_leaf=T["min_leaf"], random_state=CONFIG["seed"], n_jobs=1
    ).fit(x[FEATURES], y[METHODS])


def train():
    peter = pd.read_csv("data/cache/Peter_runs.csv")
    yat = pd.read_csv("data/cache/YAT_runs.csv")
    data = pd.concat([peter, yat], ignore_index=True)
    q = pd.concat([pd.read_csv(f"results/{name}_image_quality.csv") for name in ("external", "yat19")])
    q = q.set_index("sample_id")
    targets = data.pivot(index="sample_id", columns="method", values="f1_50")[METHODS]
    meta = data.drop_duplicates("sample_id").set_index("sample_id")[["dataset", "split"]]
    frame = meta.join(q[FEATURES + ["group_id"]]).join(targets)
    if frame[METHODS + FEATURES].isna().any().any():
        raise ValueError("Неполная матрица эксперимента")
    ext = frame[frame.dataset == "Peter"]
    assert ext.group_id.notna().all() and ext.groupby("group_id").split.nunique().max() == 1
    assert set(ext.split) == {"train", "validation", "test"}
    tr = ext[ext.split == "train"]
    tr.to_csv("results/ml_training_dataset.csv")
    model = fit(tr, tr)
    val = peter[peter.split == "validation"]
    costs = val.groupby("method").preprocessing_time_ms.mean().sort_values()
    order = ["P00"] + [m for m in costs.index if m != "P00"]
    scores = {m: aggregate(val[val.method == m])["f1_50"] for m in order[1:]}
    fixed = next(m for m in order[1:] if scores[m] >= max(scores.values()) - T["tolerance"])
    policy = {
        "fixed": fixed,
        "order": order,
        "validation": scores,
        "contrast": float(tr.contrast.quantile(0.25)),
        "brightness": float(tr.brightness.quantile(0.25)),
        "features": FEATURES,
        "methods": METHODS,
    }
    WEIGHTS.parent.mkdir(exist_ok=True)
    joblib.dump(dict(model=model, **policy), WEIGHTS, compress=3)
    Path("results/selection.json").write_text(json.dumps(policy, indent=2), encoding="utf8")
    print(policy)
    pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_}).sort_values(
        "importance", ascending=False
    ).to_csv("results/ml_feature_importance.csv", index=False)
    summary = []
    tables = [data]
    for (dataset, split), part in frame.groupby(["dataset", "split"]):
        original = data[(data.dataset == dataset) & (data.split == split)].set_index(
            ["sample_id", "chosen"], drop=False
        )
        start = perf_counter()
        prediction = model.predict(part[FEATURES])
        chosen = select(prediction, order)
        time_ms = 1000 * (perf_counter() - start) / len(part)
        y = part[METHODS].to_numpy()
        errors = prediction - y
        choices = {
            "P09": chosen,
            "Fixed": [fixed] * len(part),
            "Rule": np.where(
                (part.contrast < policy["contrast"]) | (part.brightness < policy["brightness"]),
                "P02",
                "P00",
            ),
            "Oracle": np.array(METHODS)[y.argmax(axis=1)],
        }
        for name, methods in choices.items():
            table = original.loc[list(zip(part.index, methods))].reset_index(drop=True)
            table["method"] = name
            if name == "P09":
                table["preprocessing_time_ms"] += time_ms
            tables.append(table)
        group = tables[-4:] + [original[original.method == m] for m in ("P00", "P02")]
        stats = {g.method.iloc[0]: aggregate(g) for g in group}
        for g in group:
            name = g.method.iloc[0]
            s = stats[name]
            row = dict(
                dataset=dataset,
                split=split,
                method=name,
                **s,
                delta_baseline=s["f1_50"] - stats["P00"]["f1_50"],
                delta_fixed=s["f1_50"] - stats["Fixed"]["f1_50"],
                total_time_ms=(g.preprocessing_time_ms + g.inference_time_ms).mean(),
            )
            if name == "P09":
                row.update(
                    mae=np.abs(errors).mean(),
                    rmse=np.sqrt((errors**2).mean()),
                    r2=r2_score(y, prediction, multioutput="variance_weighted") if len(y) > 2 else None,
                    selection_ms=time_ms,
                )
            summary.append(row)
    pd.DataFrame(summary).to_csv("results/ml_metrics.csv", index=False)
    pd.concat(tables).to_csv("results/runs.csv", index=False)


if __name__ == "__main__":
    train()
