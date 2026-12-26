"""Editable, image-free defense deck using the published experiment tables."""

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

INK, TEAL, ORANGE, MUTED, LIGHT = "102D3C", "00796F", "C15233", "465D6B", "E8F2F0"


def number(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def box(slide, x, y, w, h, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, *map(Inches, [x, y, w, h]))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color)
    shape.line.fill.background()
    shape.shadow.inherit = False


def text(slide, x, y, w, h, content, size=18, color=INK, bold=False):
    shape = slide.shapes.add_textbox(*map(Inches, [x, y, w, h]))
    frame = shape.text_frame
    frame.auto_size = None
    frame.margin_top = frame.margin_bottom = frame.margin_left = frame.margin_right = 0
    frame.word_wrap = True
    p = frame.paragraphs[0]
    p.text = content
    p.font.name = "Arial"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = RGBColor.from_string(color)


def page(deck, title, source):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    box(s, 0.68, 0.38, 0.34, 0.08, ORANGE)
    text(
        s,
        1.14,
        0.31,
        11,
        0.35,
        "СФУ     /     ПРИКЛАДНОЙ ИСКУССТВЕННЫЙ ИНТЕЛЛЕКТ     /     2026",
        12,
        TEAL,
        True,
    )
    text(s, 0.68, 0.85, 12, 0.82, title, 30, INK, True)
    box(s, 0.68, 6.82, 11.9, 0.02, LIGHT)
    text(s, 0.68, 6.95, 11, 0.32, source, 12, MUTED)
    text(s, 12, 6.91, 0.7, 0.34, f"{len(deck.slides):02}", 15, TEAL, True)
    return s


def note(s, description):
    box(s, 0.68, 5.54, 11.93, 0.98, LIGHT)
    text(s, 0.91, 5.68, 11.43, 0.8, description, 17, INK)


def items(s, rows):
    for i, (key, value) in enumerate(rows):
        y = 1.86 + i * 1.19
        text(s, 0.7, y, 3.35, 0.9, key, 21, TEAL, True)
        text(s, 4.08, y, 8.35, 1.11, value, 18)


def bars(s, rows):
    for i, (label, value, color) in enumerate(rows):
        y = 1.87 + i * 0.57
        text(s, 0.7, y, 3.45, 0.48, label, 17)
        width = value * 19
        box(s, 4.2, y + 0.05, width, 0.26, color)
        text(s, 4.39 + width, y - 0.025, 1.45, 0.45, number(value, 4), 17, color, True)


def main():
    data = pd.read_csv("results/metrics.csv").set_index(["dataset", "split", "method"])
    policy = json.loads(Path("results/selection.json").read_bytes())
    fixed = policy["fixed"]
    assert fixed == "P06", "Пересмотрите названия вариантов в презентации"
    test = data.loc[("Peter", "test"), :]
    full = data.loc[("YAT", "full"), :]
    ml = pd.read_csv("results/ml_metrics.csv").query("split=='test' and method=='P09'").iloc[0]
    summary = json.loads(Path("results/yat19_summary.json").read_bytes())
    noise = pd.read_csv("results/robustness_experiments.csv").set_index(
        ["distortion", "level", "method"]
    )
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    deck.core_properties.author = "Проект по прикладному ИИ"
    s = page(
        deck,
        "Обнаружение строк в русскоязычных документах",
        "Красноярск     /     Исследование OCR и HTR",
    )
    text(s, 0.69, 1.95, 11.9, 1.9, "Стоит ли менять изображение\nперед поиском строк?", 40, TEAL, True)
    text(
        s,
        0.72,
        4.02,
        11.45,
        1.2,
        "Сравнение предобработки на исторических рукописях и проверка переноса на архивные сканы XIX века.",
        23,
    )
    note(s, "7 наборов в обзоре   •   5 600 изображений   •   10 вариантов входа   •   1 детектор")
    s = page(
        deck, "Две разные задачи оценки", "Источники: Digital Peter, YAT-19 и реестры данных проекта"
    )
    items(
        s,
        [
            (
                "Digital Peter",
                "240 страниц, 3 519 полигонов строк. Делим по сериям: 144 для обучения, 48 для выбора метода, 48 для проверки.",
            ),
            (
                "YAT-19",
                "5 000 страниц из 667 дел. Сопоставляем результат с 331 775 автоматическими областями PP-OCRv6.",
            ),
            (
                "Другие данные",
                "60 школьных фотографий, 200 фрагментов рукописей, 100 страниц дореформенной печати. Измеряем признаки и изучаем тексты.",
            ),
        ],
    )
    note(
        s,
        "Слова и транскрипции страниц не позволяют оценить локализацию строк. Для YAT-19 измеряем согласованность двух детекторов.",
    )
    s = page(
        deck, "Что менялось в эксперименте", "Воспроизведение: configs/experiment.yaml и METRICS.md"
    )
    items(
        s,
        [
            (
                "Вход",
                "Оригинал, серый, CLAHE, два порога, медианный фильтр, резкость, наклон и две комбинации.",
            ),
            (
                "Детектор",
                "PP-OCRv4 Mobile, вход 960 × 960, порог карты 0,30, уверенности 0,50. После поворота возвращаем координаты в систему оригинала.",
            ),
            (
                "Оценка",
                "Взаимно однозначное сопоставление полигонов по IoU ≥ 0,50 и 0,75. Суммируем TP, FP и FN по всем страницам выборки.",
            ),
        ],
    )
    note(
        s,
        "F1 = 2TP / (2TP + FP + FN). Если модель разделила строку, ей засчитывается не более одного совпадения.",
    )
    s = page(
        deck,
        "Digital Peter: результат на 48 контрольных страницах",
        "Микро-F1 при IoU ≥ 0,50   /   results/metrics.csv",
    )
    bars(
        s,
        [
            (name, test.at[m, "f1_50"], color)
            for name, m, color in [
                ("Оригинал", "P00", INK),
                ("Резкость", "P06", TEAL),
                ("Коррекция наклона", "P07", MUTED),
                ("CLAHE", "P02", MUTED),
                ("Оцу", "P03", ORANGE),
                ("Адаптивный порог", "P04", ORANGE),
            ]
        ],
    )
    note(
        s,
        f"На validation выбрано повышение резкости (F1 = {number(policy['validation'][fixed], 4)}). На тесте оно изменило F1 на {number(test.at[fixed, 'delta_f1'], 4)}. Слабое место — дробление длинных строк.",
    )
    s = page(
        deck,
        "При каких искажениях помогает обработка",
        "20 контрольных страниц Peter   /   results/robustness_experiments.csv",
    )
    pairs = []
    for title, d, l, m, desc in [
        ("Контраст ×0,25", "contrast", 0.25, "P02", "CLAHE"),
        ("Шум σ = 45", "noise", 45, "P05", "Медианный фильтр"),
        ("Поворот −5°", "rotation", -5, "P07", "Коррекция наклона"),
    ]:
        a, b = [noise.loc[(d, l, k), "f1_50"] for k in ("P00", m)]
        pairs.append(
            (title, f"{desc}: F1 на искажённом входе {number(a, 4)} → {number(b, 4)} после обработки.")
        )
    items(s, pairs)
    note(
        s,
        f"Без искусственных искажений F1 = {number(noise.clean_f1.iloc[0], 4)}. При повороте +2° выравнивание снижало F1. Важны сила и направление искажения.",
    )
    s = page(
        deck,
        "Что выбрал случайный лес",
        "Тест Peter   /   results/ml_metrics.csv и results/ml_feature_importance.csv",
    )
    bars(
        s,
        [
            (name, test.at[m, "f1_50"], color)
            for name, m, color in [
                ("Правило", "Rule", MUTED),
                ("Фиксированный", "Fixed", INK),
                ("Случайный лес", "P09", TEAL),
                ("Oracle", "Oracle", ORANGE),
            ]
        ],
    )
    text(
        s,
        0.7,
        4.31,
        11.85,
        1.1,
        f"160 деревьев прогнозируют F1 каждого варианта по 11 признакам. MAE = {number(ml.mae)}, R² = {number(ml.r2)}. На всех 48 страницах выбран один метод.",
        18,
    )
    note(
        s,
        "Выигрыша перед фиксированной резкостью нет. Oracle выбирает максимум постраничного F1 по известной разметке и служит только ориентиром.",
    )
    s = page(
        deck,
        "Перенос на 5 000 страниц YAT-19",
        "Согласованность с авторазметкой   /   results/yat19_summary.json",
    )
    for i, (method, label, color) in enumerate(
        [("P00", "Исходные сканы", INK), (fixed, "После повышения резкости", TEAL)]
    ):
        x = 0.7 + i * 6
        text(s, x, 2, 5.75, 0.6, label, 21, color, True)
        text(s, x, 2.65, 5.8, 1.2, number(full.at[method, "f1_50"], 4), 52, color, True)
        text(s, x, 3.85, 5.85, 0.8, f"Совпало {int(full.at[method, 'true_positive_50'])} областей", 19)
    note(
        s,
        f"Селектор выбрал резкость на {summary['adaptive_methods'].get(fixed, 0)} страницах. Для оценки реальной точности нужна независимая ручная разметка YAT-19.",
    )
    s = page(
        deck, "Практические выводы", "Материалы: report/report.pdf, results/visual_review.md, README.md"
    )
    items(
        s,
        [
            (
                "Сохранить оригинал",
                "Использовать цветной скан как контроль. На Peter обе бинаризации резко снизили полноту.",
            ),
            (
                "Проверять перенос",
                "Усиление резкости помогло на Peter. На новом архиве сначала проверить случайную выборку и страницы с плотными записями.",
            ),
            (
                "Изучать ошибки",
                "Проверить надписи вне целевой рукописи, различия между половинами разворота и разрывы длинных строк.",
            ),
        ],
    )
    note(
        s,
        "Следующий эксперимент: разметить небольшой независимый набор страниц YAT-19 и сравнить целый разворот с раздельной обработкой его половин.",
    )
    deck.save("report/defense.pptx")


if __name__ == "__main__":
    main()
