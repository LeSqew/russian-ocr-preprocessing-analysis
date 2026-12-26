"""Build separate YAT and Peter detection reports from cached runs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import aggregate, score

KEYS = ["dataset", "split", "method"]
FEATURES = ["brightness", "contrast", "local_contrast", "sharpness", "noise",
            "angle", "background", "dark_density", "coverage"]
TIMES = ["preprocessing_time_ms", "inference_time_ms"]
COUNTS = ["true_positive_50", "reference_objects", "predicted_objects"]
FIELDS = """experiment_id dataset sample_type annotation_source annotation_level
preprocessing method model split pages reference_objects predicted_objects true_positive_50
false_positive_50 false_negative_50 precision_50 recall_50 f1_50 precision_75 recall_75
f1_75 mean_iou count_mae count_rmse delta_f1 preprocessing_time_ms inference_time_ms
 total_time_ms true_positive_75 false_positive_75 false_negative_75 count_bias macro_f1_50 macro_f1_75""".split()


def load(folder):
    runs = pd.read_csv(folder / "runs.csv", dtype={"sample_id": str}, keep_default_na=False)
    if runs.empty or runs.duplicated(KEYS + ["sample_id"]).any():
        raise ValueError("Expected one run per dataset/split/method/sample_id")
    for name in [*score([], []), *TIMES]:
        runs[name] = pd.to_numeric(runs[name], errors="raise")
        if not np.isfinite(runs[name]).all() or (runs[name] < 0).any():
            raise ValueError(f"Invalid values: {name}")
    runs["total_time_ms"] = runs[TIMES].sum(axis=1)
    parts = []
    for dataset, group in runs.groupby("dataset"):
        prefix = {"YAT": "yat19", "Peter": "external"}[dataset]
        quality = pd.read_csv(folder / f"{prefix}_image_quality.csv",
                              dtype={"sample_id": str, "group_id": str},
                              keep_default_na=False,
                              usecols=lambda k: k in ("dataset", "sample_id", "group_id", *FEATURES))
        if "dataset" in quality:
            quality = quality.loc[quality.dataset == dataset].drop(columns="dataset")
        merged = group.drop(columns=["group_id", *FEATURES], errors="ignore").merge(
            quality, how="left", on="sample_id", validate="many_to_one")
        if merged.group_id.isna().any() or merged.group_id.eq("").any():
            raise ValueError(f"Missing quality record or group_id for {dataset}")
        for feature in FEATURES:
            merged[feature] = pd.to_numeric(merged[feature], errors="coerce").replace(
                [np.inf, -np.inf], np.nan)
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)


def summary(group):
    out = aggregate(group)
    out["macro_f1_50"] = group.f1_50.mean()
    out["macro_f1_75"] = group.f1_75.mean()
    for name in [*TIMES, "total_time_ms"]:
        out[name] = group[name].mean()
        out[f"median_{name}"] = group[name].median()
        out[f"p95_{name}"] = group[name].quantile(.95)
    return out


def metadata(group, dataset, split, method):
    defaults = dict(experiment_id=f"{dataset}_{split}_{method}", sample_type=split,
                    annotation_source="YAT pseudo-labels" if dataset == "YAT" else "Peter",
                    annotation_level="polygon", preprocessing=method, model="PP-OCRv4 mobile ONNX")
    for name in defaults:
        if name in group and group[name].nunique() == 1 and str(group[name].iloc[0]):
            defaults[name] = group[name].iloc[0]
    return defaults


def effects(a, b):
    left, right = aggregate(a), aggregate(b)
    delta = b.f1_50 - a.f1_50
    out = {"pages": len(a), "improved_share": (delta > 0).mean(),
           "degraded_share": (delta < 0).mean(), "unchanged_share": (delta == 0).mean()}
    for key, metric in (("precision", "precision_50"), ("recall", "recall_50"),
                        ("f1", "f1_50"), ("iou", "mean_iou"),
                        ("fp", "false_positive_50"), ("fn", "false_negative_50")):
        out[f"delta_{key}"] = right[metric] - left[metric]
    for name in [*TIMES, "total_time_ms"]:
        out[f"delta_{name}"] = b[name].mean() - a[name].mean()
    return out


def quartiles(subset):
    pages = subset.drop_duplicates("sample_id").set_index("sample_id")
    bins = {}
    for name in FEATURES:
        x = pages[name].dropna()
        if x.empty:
            continue
        if x.nunique() == 1:
            bins[name] = pd.Series(1, index=x.index)
        else:
            bins[name] = pd.qcut(x, 4, labels=False, duplicates="drop") + 1
    return bins


def micro(counts):
    tp, n, m = counts.T
    return np.divide(2. * tp, n + m, out=np.ones_like(tp, dtype=float), where=n + m > 0)


def paired(base, other, repeats, seed):
    ids = base.index.intersection(other.index).sort_values()
    if not len(ids):
        return None
    a, b = base.loc[ids], other.loc[ids]
    if not a.reference_objects.equals(b.reference_objects):
        raise ValueError("Reference counts differ for paired pages")
    groups = a.group_id
    counts = np.column_stack([x[COUNTS].groupby(groups).sum().to_numpy() for x in (a, b)])
    delta = b.f1_50 - a.f1_50
    d = delta.groupby(groups).mean().to_numpy().round(12)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats)
    batch = max(1, 250000 // len(counts))
    for start in range(0, repeats, batch):
        size = min(batch, repeats - start)
        sample = counts[rng.integers(len(counts), size=(size, len(counts)))].sum(axis=1)
        draws[start:start + size] = micro(sample[:, 3:]) - micro(sample[:, :3])
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(baseline="P00", paired_images=len(ids), paired_groups=len(counts),
                baseline_only=len(base) - len(ids), method_only=len(other) - len(ids),
                delta_f1_50=float(micro(counts[:, 3:].sum(axis=0)) -
                                  micro(counts[:, :3].sum(axis=0))),
                ci_low=lo, ci_high=hi, wilcoxon_p=p,
                improved=int((delta > 0).sum()), unchanged=int((delta == 0).sum()),
                degraded=int((delta < 0).sum()))


def evaluate(folder, repeats=2000, seed=42):
    data = load(folder)
    metrics, comparisons, associations, groups, changes = [], [], [], [], []
    for (dataset, split), subset in data.groupby(KEYS[:2]):
        base = subset[subset.method == "P00"].set_index("sample_id")
        bins = quartiles(subset)
        for method, group in subset.groupby("method"):
            key = dict(dataset=dataset, split=split, method=method)
            indexed = group.set_index("sample_id")
            common = base.index.intersection(indexed.index)
            effect = effects(base.loc[common], indexed.loc[common]) if len(common) else {}
            metrics.append({**key, **metadata(group, dataset, split, method), **summary(group),
                            "pages": len(group), "delta_f1": effect.get("delta_f1", np.nan)})
            if method != "P00":
                result = paired(base, indexed, repeats, seed)
                if result:
                    comparisons.append({**key, **result})
                    changes.append({**key, "baseline": "P00", **effect})
            aligned = base.reindex(indexed.index)
            targets = {"f1_50": indexed.f1_50, "recall_50": indexed.recall_50,
                       "delta_f1_50": indexed.f1_50 - aligned.f1_50,
                       "delta_recall_50": indexed.recall_50 - aligned.recall_50}
            for feature in FEATURES:
                x = indexed[feature]
                if feature in bins:
                    for number, part in indexed.groupby(bins[feature]):
                        ids = part.index.intersection(common)
                        diff = np.nan
                        if len(ids):
                            diff = (micro(part.loc[ids, COUNTS].sum().to_numpy()) -
                                    micro(base.loc[ids, COUNTS].sum().to_numpy())).item()
                        groups.append({**key, "feature": feature, "quartile": int(number),
                                       "minimum": part[feature].min(), "maximum": part[feature].max(),
                                       "pages": len(part), **aggregate(part), "paired_pages": len(ids),
                                       "delta_f1": diff})
                for target, y in targets.items():
                    valid = np.isfinite(x) & y.notna()
                    rho = p = np.nan
                    if valid.sum() >= 3 and min(x[valid].nunique(), y[valid].nunique()) > 1:
                        rho, p = spearmanr(x[valid], y[valid])
                    associations.append({**key, "feature": feature, "target": target,
                                         "n": valid.sum(), "spearman_rho": rho, "p_value": p})
    stats = pd.DataFrame(comparisons, columns=KEYS + [
        "baseline", "paired_images", "paired_groups", "baseline_only", "method_only",
        "delta_f1_50", "ci_low", "ci_high", "wilcoxon_p", "improved", "unchanged", "degraded"])
    stats["holm_p"] = np.nan
    for _, part in stats.groupby(KEYS[:2]):
        p = part.wilcoxon_p.sort_values()
        stats.loc[p.index, "holm_p"] = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    effect_columns = KEYS + ["baseline", *effects(data.iloc[:1], data.iloc[:1])]
    for name, table in [("metrics", pd.DataFrame(metrics, columns=FIELDS)),
                        ("preprocessing_effects", pd.DataFrame(changes, columns=effect_columns)),
                        ("quality_groups", pd.DataFrame(groups)),
                        ("correlations", pd.DataFrame(associations))]:
        table.to_csv(folder / f"{name}.csv", index=False)
    report = dict(seed=seed, bootstrap_repeats=repeats, resampling_unit="group_id",
                  confidence_level=.95, metric="micro_f1_50", baseline="P00",
                  comparisons=stats.to_dict("records"))
    (folder / "statistical_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    evaluate(args.results, args.bootstrap, args.seed)
