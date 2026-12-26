"""Локальные примеры и контактные листы. Запуск: python -m scripts.analyze_errors."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont

from scripts.visualize import RESULTS, pages, read
from src.core import Detector, cached, load_image, preprocess, references
from src.evaluation import match, _polygons

OUT = Path("examples")
GREEN, BLUE, RED, ORANGE = "#009344", "#005fff", "#e00021", "#ff9000"
FONT = findfont("DejaVu Sans")
KEY = ["dataset", "split", "sample_id"]
SOURCE = {"YAT": "Согласованность с автоматической разметкой",
          "Peter": "Контроль Peter", "other": "Без оценки"}
CASES = {
    "CLAHE": ("Локальный контраст мог усилить слабые штрихи.",
              "Сравнить с P00 на других страницах сходного контраста."),
    "Наклон": ("Выравнивание могло уменьшить слияние наклонных строк.",
               "Проверить угол, уверенность и рамки соседних строк."),
    "Оцу": ("Глобальный порог мог удалить тонкие штрихи или объединить строки.",
            "Проверить адаптивный порог и вариант без бинаризации."),
    "F1 без изменений": ("Детектор мог быть устойчив к смене представления.",
                         "Сравнить геометрию рамок и время обработки."),
    "Селектор ML": ("Выбранная обработка могла лучше сохранить границы строк.",
                    "Сравнить с Fixed на независимых документах."),
    "Тёмная страница": ("Низкая яркость может затруднять выделение штрихов.",
                        "Проверить локальную коррекцию контраста и усиление шума."),
    "Неоднородный фон": ("Перепады фона могут создавать ложные границы.",
                         "Проверить выравнивание освещения."),
    "Низкая резкость": ("Возможно размытие или малое количество текста.",
                        "Проверить исходное разрешение и ореолы после повышения резкости."),
    "Расхождения": ("Разделение строк детектором и в разметке может различаться.",
                    "Вручную проверить разбиение строк и полноту разметки."),
    "Современная рукопись": ("Связные штрихи могут объединять соседние строки.",
                             "Для оценки вручную разметить строки."),
    "Печать": ("Интервалы между словами могут влиять на дробление строк.",
               "Проверить границы строк вручную до количественной оценки."),
}


def select(data, runs):
    runs = runs[((runs.dataset == "YAT") & runs.split.isin(["random","hard"])) |
                ((runs.dataset == "Peter") & (runs.split == "test"))]
    base = runs[runs.method == "P00"].merge(
        data, on=["dataset", "sample_id"], validate="many_to_one")
    base["errors"] = base.false_negative_50 + base.false_positive_50
    base["priority"] = base.split.map({"test": 0, "random": 1, "hard": 2, "full": 3})
    base = base.sort_values(["priority", "sample_id"])
    pairs = runs.loc[runs.method != "P00", KEY+["method", "chosen", "f1_50"]].merge(
        base.drop(columns=["method", "chosen"]), on=KEY, suffixes=("", "_before"),
        validate="many_to_one")
    pairs["delta"] = pairs.f1_50 - pairs.f1_50_before
    pairs = pairs[pairs.reference_objects > 0].sort_values(["priority", "sample_id"])
    used, selected = set(), []

    def take(case, candidates, by, ascending=False):
        for row in candidates.sort_values(by, ascending=ascending, kind="stable").itertuples():
            key = (row.dataset, row.sample_id)
            if key not in used:
                used.add(key)
                selected.append((case, row))
                return True
        return False

    for case, method, sign in [("Наклон", "P07", 1), ("Селектор ML", "P09", 1),
                               ("CLAHE", "P02", 1), ("Оцу", "P03", -1),
                               ("F1 без изменений", "P01", 0)]:
        part = pairs[pairs.method == method]
        if sign:
            part = part[part.delta * sign > 1e-10]
        else:
            part = part[part.delta.abs() < 1e-10]
        if case == "Наклон":
            part = part[part.angle.abs() > 0]
        if not take(case, part, "delta" if sign else "reference_objects", sign < 0):
            print(f"Нет подходящей страницы: {case}")
    for case, method, key in [("Тёмная страница", "P02", "brightness"),
                              ("Неоднородный фон", "P04", "background"),
                              ("Низкая резкость", "P06", "sharpness")]:
        if not take(case, pairs[pairs.method == method].dropna(subset=[key]),
                    key, key != "background"):
            print(f"Нет подходящей страницы: {case}")
    for dataset in ("YAT", "Peter"):
        take("Расхождения", pairs[(pairs.dataset == dataset) & (pairs.errors > 0)
                                  & (pairs.method == "P02")], "errors")
    while len(selected) < 10:
        candidates = pairs[(pairs.errors > 0) & (pairs.chosen != "P00")]
        if not take("Расхождения", candidates, "errors"):
            break
    for case, names in [("Современная рукопись", ["School", "Small"]), ("Печать", ["Old"])]:
        part = data[data.dataset.isin(names)].dropna(subset=["width"]).copy()
        if "blank" in part:
            part = part[~part.blank.astype(str).str.lower().eq("true")]
        if not take(case, part.assign(method="P02", chosen="P02", split=""), "height"):
            print(f"Нет подходящей страницы: {case}")
    yat = base[(base.dataset == "YAT") & (base.errors > 0)]
    review = yat.drop_duplicates("sample_id").nlargest(30, "errors")
    return selected, review


def overlay(image, ref, pred, size, matrix=None):
    """Рисуем после масштабирования, чтобы тонкие линии оставались видимыми."""
    h, w = image.shape[:2]
    scale = min(size[0]/w, size[1]/h)
    dims = (max(1, round(w*scale)), max(1, round(h*scale)))
    panel = Image.fromarray(cv2.resize(image, dims, interpolation=cv2.INTER_AREA)[:, :, ::-1])
    draw = ImageDraw.Draw(panel)

    def outline(p, color, thickness):
        a = np.asarray(p, dtype=float)
        if matrix is not None:
            a = a @ matrix[:, :2].T + matrix[:, 2]
        xy = list(map(tuple, np.rint(a*scale).astype(int).tolist()))
        if xy:
            draw.line(xy+[xy[0]], fill=color, width=thickness)

    pairs = [] if ref is None else match(ref, pred, threshold=.5)
    ri, pi = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
    if ref is not None:
        for i, p in enumerate(ref):
            outline(p, GREEN, 4)
            if i not in ri:
                outline(p, ORANGE, 2)
    for j, p in enumerate(pred):
        outline(p, BLUE if j in pi else RED if ref is not None else "#8c29b9", 2)
    if ref is None:
        return panel, f"Областей: {len(pred)}"
    tp = len(pairs)
    return panel, f"TP {tp}   FP {len(pred)-tp}   FN {len(ref)-tp}"


def tile(canvas, pos, size, panel, text):
    x, y = pos
    canvas.paste(panel, (x+(size[0]-panel.width)//2, y+40+(size[1]-panel.height)//2))
    ImageDraw.Draw(canvas).text((x+size[0]//2, y+20), text, fill="#142538",
                                font=ImageFont.truetype(FONT, 21), anchor="mm")


def example(index, case, row, ref, detector):
    image = load_image(row.image_path)
    q = row._asdict()
    if row.chosen in ("P07", "P08b") and pd.isna(q.get("skew_confidence")):
        from src.analysis.image_quality import quality
        q.update(quality(image))
    processed, affine = preprocess(image, row.chosen, q)
    canvas = Image.new("RGB", (1800, 2120), "white")
    size = (890, 960)
    stats = []
    for col, (img, method, matrix) in enumerate([(image, "P00", None),
                                                 (processed, row.chosen, affine)]):
        raw, _ = overlay(img, None, [], size)
        title = "До: P00" if col == 0 else f"После: {row.method} ({method})"
        tile(canvas, (900*col, 0), size, raw, title)
        if ref is None:
            pred, _ = detector.detect(img)
            matrix = None
        else:
            pred = cached(row.sample_id, method)["polygons"]
        marked, counts = overlay(img, ref, pred, size, matrix)
        stats.append(counts)
        tile(canvas, (900*col, 1000), size, marked, counts)
    source = SOURCE.get(row.dataset, SOURCE["other"])
    legend = ("Зелёный: разметка    Синий: совпадение    Красный: FP    Оранжевый: FN"
              if ref is not None else "Фиолетовый: предсказания детектора")
    tile_text = ImageDraw.Draw(canvas)
    for y, text in [(2030, f"{row.dataset} • {source} • {case}"), (2080, legend)]:
        tile_text.text((900, y), text, fill="#142538", anchor="mm", font=ImageFont.truetype(FONT, 26))
    path = OUT / f"case_{index:02}.png"
    canvas.save(path, dpi=(300, 300))
    change = f"До: {stats[0]}; после: {stats[1]}"
    if ref is not None:
        change += f"; F1: {row.f1_50_before:.4f} → {row.f1_50:.4f} (Δ {row.delta:+.4f})"
    hypothesis, recommendation = CASES[case]
    return dict(dataset=row.dataset, split=row.split, sample_id=row.sample_id, case=case,
                evaluation=source, method=row.method, chosen=row.chosen, changes=change,
                hypothesis=hypothesis, recommendation=recommendation, example=path.as_posix())


def contacts(review, refs):
    size = (790, 920)
    for start in range(0, len(review), 6):
        canvas = Image.new("RGB", (2400, 2020), "white")
        for i, row in enumerate(review.iloc[start:start+6].itertuples()):
            pred = cached(row.sample_id, "P00")["polygons"]
            panel, counts = overlay(load_image(row.image_path), refs[row.sample_id], pred, size)
            tile(canvas, (i%3*800, i//3*970), size, panel, f"{row.sample_id} • {counts}")
        ImageDraw.Draw(canvas).text(
            (1200, 1970), "YAT • P00 • зелёный: авторазметка, синий: совпадение, красный: FP, оранжевый: FN",
            font=ImageFont.truetype(FONT, 28), fill="#142538", anchor="mm")
        canvas.save(OUT / f"yat_contact_{start//6+1:02}.png", dpi=(300, 300))


def topology(ref, pred):
    """Flag candidates for review; counts are deliberately independent of TP/FP/FN."""
    a,b=_polygons(ref),_polygons(pred)
    i,j=shapely.STRtree(b).query(a)
    intersection=shapely.area(shapely.intersection(a[i],b[j]))
    x,y=shapely.area(a)[i],shapely.area(b)[j]
    good=(intersection>0)&(intersection>=.60*np.minimum(x,y))
    pieces=i[good & (x>y)]
    joined=j[good & (x<y)]
    return dict(possible_splits=int((np.bincount(pieces)>=2).sum()),
                possible_merges=int((np.bincount(joined)>=2).sum()),
                isolated_predictions=len(b)-len(np.unique(j[intersection>0])),
                isolated_references=len(a)-len(np.unique(i[intersection>0])))


def main():
    OUT.mkdir(exist_ok=True)
    runs=read(RESULTS / "runs.csv")
    selected, review = select(pages(), runs)
    report = []
    candidates=[]
    detector = None
    for dataset in ("YAT", "Peter", "other"):
        refs = references(dataset) if dataset != "other" else None
        if dataset == "YAT":
            contacts(review, refs)
        if refs is not None:
            part=runs[(runs.dataset==dataset)&runs.split.isin(["random","test"])
                      &runs.method.isin(["P00","Fixed","P09"])]
            for r in part.itertuples():
                counts=topology(refs[r.sample_id],cached(r.sample_id,r.chosen)["polygons"])
                candidates.append(dict(sample_id=r.sample_id,dataset=dataset,method=r.method,**counts))
        for case, row in selected:
            if (row.dataset if row.dataset in ("YAT", "Peter") else "other") != dataset:
                continue
            if refs is None and detector is None:
                detector = Detector("auto")
            ref = refs[row.sample_id] if refs is not None else None
            report.append(example(len(report)+1, case, row, ref, detector))
        del refs
    pd.DataFrame(report).to_csv(RESULTS / "error_analysis.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(candidates).to_csv(RESULTS / "overlap_diagnostics.csv",index=False)
    if len(review) < 30 or len(report) < 10:
        raise RuntimeError(f"Недостаточно примеров: {len(report)}; страниц YAT: {len(review)}")


if __name__ == "__main__":
    main()
