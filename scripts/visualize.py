"""Графики эксперимента. Запуск из корня: python -m scripts.visualize."""
from pathlib import Path
import math

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("results")
FIG = RESULTS / "figures"
LABELS = {
    "brightness": "Яркость", "contrast": "Контраст", "sharpness": "Резкость",
    "noise": "Шум", "angle": "Угол, °", "background": "Неоднородность фона",
    "dark_density": "Доля тёмных пикселей", "width": "Ширина, пикс.",
    "height": "Высота, пикс.", "coverage": "Покрытие",
    "local_contrast": "Локальный контраст", "f1_50": "F1 P00", "aspect": "Отношение сторон",
    "blur": "Размытие", "gaussian_blur": "Гауссово размытие",
    "gaussian_noise": "Гауссов шум", "jpeg": "Сжатие JPEG",
    "rotation": "Поворот", "rotate": "Поворот", "skew": "Наклон",
    "shadow": "Тень", "darkening": "Затемнение", "dark": "Затемнение",
    "low_contrast": "Снижение контраста", "downscale": "Уменьшение разрешения",
    "illumination": "Освещение", "uneven": "Неравномерное освещение",
}
FEATURES = ["brightness", "contrast", "sharpness", "noise", "angle", "background",
            "dark_density", "width", "height", "coverage"]
SPLITS = dict(test="тест", validation="валидация", train="обучение",
              hard="сложная", random="случайная", full="полная")
BLUE, GOLD = "#176695", "#c46319"


def read(path):
    return pd.read_csv(path, dtype={"sample_id": str}, keep_default_na=False)


def pages():
    parts = []
    for name, prefix in [("yat19", "yat19"), ("external_datasets", "external")]:
        manifest = read(Path("data/manifests") / f"{name}.csv")
        quality = read(RESULTS / f"{prefix}_image_quality.csv")
        parts.append(manifest[["dataset", "sample_id", "image_path", "annotation_count"]]
                     .merge(quality.drop(columns=["split", "annotation_count"], errors="ignore"),
                            on=["dataset", "sample_id"],
                            validate="one_to_one", how="left"))
    data = pd.concat(parts, ignore_index=True)
    for key in FEATURES + ["annotation_count", "skew_confidence"]:
        if key not in data:
            continue
        data[key] = pd.to_numeric(data[key], errors="coerce")
    return data


def grid(n, cols=2, size=(5, 3.1)):
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                             figsize=(size[0]*cols, size[1]*rows))
    for ax in axes.flat[n:]:
        ax.remove()
    return fig, axes.flat[:n]


def save(fig, name, title):
    fig.suptitle(title, fontsize=14)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def overview(data):
    from src.core import references
    groups = list(data.groupby("dataset"))
    fig, (a, b) = grid(2, size=(6, 3.6))
    names = [k for k, _ in groups]
    for ax, values, title in [(a, [len(g) for _, g in groups], "Число страниц"),
                              (b, [g.annotation_count.sum() for _, g in groups],
                               "Число аннотаций по манифесту")]:
        ax.bar_label(ax.barh(names, values, color=BLUE))
        ax.margins(x=.25)
        ax.set_title(title)
    save(fig, "volumes", "Объёмы наборов данных • YAT: автоматическая разметка")
    fig, axes = grid(len(groups))
    for ax, (name, g) in zip(axes, groups):
        ax.scatter(g.width, g.height, alpha=.4, s=12, color=BLUE)
        ax.set(title=name, xlabel=LABELS["width"], ylabel=LABELS["height"])
    save(fig, "resolutions", "Разрешения страниц")
    for name in ("YAT", "Peter"):
        g = data[data.dataset == name]
        title = "YAT • автоматическая разметка" if name == "YAT" else "Peter • контроль"
        refs = references(name)
        areas = [cv2.contourArea(np.asarray(p, np.float32))
                 for sid in g.sample_id for p in refs.get(sid, []) if len(p) >= 3]
        fig, (a, b) = grid(2)
        a.hist(g.annotation_count.dropna(), bins=35, color=BLUE)
        a.set(xlabel="Областей на странице", ylabel="Страниц")
        b.hist(np.log10(1 + np.asarray(areas)), bins=45, color=GOLD)
        b.set(xlabel="log₁₀(1 + площадь полигона, пикс.²)", ylabel="Областей")
        save(fig, f"regions_{name}", title)
        del refs
    for feature in ("brightness", "contrast", "sharpness", "angle"):
        fig, axes = grid(len(groups))
        for ax, (name, g) in zip(axes, groups):
            ax.hist(g[feature].dropna(), bins=40, color=BLUE)
            ax.set(title=name, xlabel=LABELS[feature], ylabel="Страниц")
        save(fig, feature, "Распределение признака: " + LABELS[feature])


def quantiles(runs, features):
    """Квартили по страницам; сравнение на пересечении методов."""
    ids = runs.groupby("sample_id").method.nunique()
    common = runs[runs.sample_id.isin(ids.index[ids == runs.method.nunique()])]
    unique = common.drop_duplicates("sample_id").set_index("sample_id")
    rows = {}
    for key in features:
        values = unique[key].dropna()
        if values.empty:
            continue
        cuts = values.quantile([.25, .5, .75]).to_numpy()
        bins = pd.Series(np.searchsorted(cuts, values), index=values.index)
        for i, subset in common.groupby(common.sample_id.map(bins)):
            counts = subset.groupby("method")[["true_positive_50", "reference_objects",
                                               "predicted_objects"]].sum()
            den = counts.reference_objects + counts.predicted_objects
            label = f"{LABELS[key]} · Q{int(i)+1} (n={subset.sample_id.nunique()})"
            rows[label] = (2*counts.true_positive_50 / den).where(den > 0, 1.)
    return pd.DataFrame(rows).T


def heat(table, name, title, correlation=False):
    fig, ax = plt.subplots(figsize=(max(7, .72*len(table.columns)+3), .34*len(table)+2.4),
                           layout="constrained")
    image = ax.imshow(table, aspect="auto", cmap="RdBu_r" if correlation else "Blues",
                      vmin=-1 if correlation else 0, vmax=1)
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(table)), table.index)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > .6 else "#152431")
    fig.colorbar(image, ax=ax, shrink=.7)
    save(fig, name, title)


def comparisons(data, runs, metrics):
    for (dataset, split), group in metrics.groupby(["dataset", "split"]):
        tag = f"{dataset}_{split}"
        source = "YAT • согласованность с авторазметкой" if dataset == "YAT" else "Peter • детекция"
        title = f"{source} • {SPLITS.get(split, split)}"
        m = group.set_index("method").sort_index()
        fig, (a, b) = grid(2, size=(5.6, 5))
        a.bar_label(a.barh(m.index, m.f1_50, color=BLUE), fmt="%.3f", padding=2)
        a.set(xlim=(0, 1.15), xlabel="F1")
        y = np.arange(len(m))
        b.barh(y-.2, m.precision_50, .4, color=BLUE, label="Точность")
        b.barh(y+.2, m.recall_50, .4, color=GOLD, label="Полнота")
        b.set_yticks(y, m.index)
        b.set_xlim(0, 1)
        b.legend(loc="upper center", bbox_to_anchor=(.5, 1.12), ncol=2)
        save(fig, "scores_"+tag, title+" • IoU ≥ 0,50")
        fig, (a,) = grid(1, size=(7, 5))
        a.barh(m.index, m.preprocessing_time_ms, color=GOLD, label="Предобработка")
        a.barh(m.index, m.inference_time_ms, left=m.preprocessing_time_ms,
               color=BLUE, label="Детектор")
        a.legend(loc="upper center", bbox_to_anchor=(.5, 1.12), ncol=2)
        a.set_xlabel("Среднее время на страницу, мс")
        save(fig, "times_"+tag, title)
        if {"Fixed", "P09"} <= set(m.index):
            fig, (a,) = grid(1, size=(6, 4))
            for method, offset, color in [("Fixed", -.19, BLUE), ("P09", .19, GOLD)]:
                vals = m.loc[method, ["precision_50", "recall_50", "f1_50"]]
                a.bar_label(a.bar(np.arange(3)+offset, vals, .38, color=color,
                                  label="Фиксированный" if method == "Fixed" else "ML (P09)"),
                            fmt="%.3f")
            a.set_xticks(range(3), ["Точность", "Полнота", "F1"])
            a.set_ylim(0, 1.13)
            a.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncol=2)
            save(fig, "fixed_ml_"+tag, title+" • IoU ≥ 0,50")
        if split in ("train", "validation"):
            continue
        r = runs[(runs.dataset == dataset) & (runs.split == split)].merge(
            data[["dataset", "sample_id", *FEATURES]], on=["dataset", "sample_id"],
            validate="many_to_one", how="left")
        base = r[r.method == "P00"][FEATURES+["f1_50"]]
        heat(base.corr(method="spearman").rename(index=LABELS, columns=LABELS),
             "correlation_"+tag, title+"\nКорреляции Спирмена")
        table = quantiles(r, FEATURES)
        if not table.empty:
            heat(table, "quantiles_"+tag, title+"\nМикро-F1 по квартилям • IoU ≥ 0,50")
        else:
            print(f"{tag}: нет общих страниц с признаками для сравнения по квартилям")


def other():
    m = read(RESULTS / "ml_feature_importance.csv").sort_values("importance")
    fig, (ax,) = grid(1, size=(7, max(4, .32*len(m))))
    ax.barh(m.feature.replace(LABELS), m.importance, color=BLUE)
    ax.set_xlabel("Важность")
    save(fig, "ml_importance", "Важность признаков селектора P09")
    distortions = read(RESULTS / "robustness_experiments.csv")
    for key, title in [("f1_50", "F1"), ("recall_50", "Полнота")]:
        fig, axes = grid(distortions.distortion.nunique())
        handles = {}
        styles = {name: (plt.cm.tab20(i % 20), "os^Dx"[i % 5])
                   for i, name in enumerate(sorted(distortions.method.unique()))}
        units = {"blur": "σ, пикс.", "noise": "σ, уровни яркости", "rotation": "Поворот, °",
                 "shadow": "Максимальное затемнение, доля", "brightness": "Прибавка, уровни яркости",
                 "contrast": "Коэффициент", "jpeg": "Качество JPEG"}
        for ax, (name, group) in zip(axes, distortions.groupby("distortion")):
            clean = group["clean_f1" if key=="f1_50" else "clean_recall"].iloc[0]
            handles["Без искажений"] = ax.axhline(clean,ls="--",lw=1.1,color="0.35")
            for method, part in group.sort_values("level").groupby("method"):
                color, marker = styles[method]
                handles[method], = ax.plot(part.level, part[key], color=color, marker=marker)
            ax.set(title=LABELS.get(name, name), xlabel=units.get(name,"Интенсивность"), ylabel=title,
                   xticks=sorted(group.level.unique()),ylim=(-.01, max(clean,distortions[key].max())*1.15))
            ax.grid(alpha=.2)
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=4)
        save(fig, "robustness_"+key, f"{title} при искажениях • IoU ≥ 0,50")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = pages()
    overview(data)
    comparisons(data, read(RESULTS / "runs.csv"), read(RESULTS / "metrics.csv"))
    other()


if __name__ == "__main__":
    main()
