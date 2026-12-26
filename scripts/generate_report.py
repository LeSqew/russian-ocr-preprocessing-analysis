"""Сборка отчёта и проверка пагинации в Microsoft Word (Windows)."""
import argparse
import json
import math
import re
import shutil
from pathlib import Path

import pandas as pd
import pymupdf
import yaml
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
RESULTS = ROOT / "results"
WORK = ROOT / "private/report"
TITLE = ("Анализ русскоязычных OCR/HTR-датасетов и исследование влияния методов "
         "предобработки изображений на качество обнаружения текстовых строк")
FONT = "Times New Roman"
CONFIG = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text("utf8"))
METHODS = CONFIG["preprocessing"]["methods"]
CODES = METHODS + ["Fixed", "Rule", "P09", "Oracle"]
KEYS = ["dataset", "split", "method"]
FEATURES = dict(brightness="яркость", contrast="контраст", local_contrast="локальный контраст",
                sharpness="резкость", noise="шум", angle="угол", background="неоднородность фона",
                dark_density="доля тёмных пикселей", width="ширина", height="высота",
                aspect="отношение сторон")


def xml(parent, tag, **attrs):
    el = OxmlElement("w:" + tag)
    for key, value in attrs.items():
        el.set(qn("w:" + key), str(value))
    parent.append(el)
    return el


def field(p, code):
    xml(p.add_run()._r, "fldChar", fldCharType="begin")
    xml(p.add_run()._r, "instrText").text = code
    xml(p.add_run()._r, "fldChar", fldCharType="separate")
    xml(p.add_run()._r, "fldChar", fldCharType="end")


def num(x, digits=3):
    if not math.isfinite(x):
        raise ValueError("Неопределённая величина в отчёте")
    return f"{x:.{digits}f}".replace(".", ",")


def read_json(name):
    return json.loads((RESULTS / f"{name}.json").read_text("utf-8-sig"))


def manifest(name, size):
    df = pd.read_csv(ROOT / f"data/manifests/{name}.csv")
    if len(df) != size or not df.processing_status.eq("ok").all() or not df.sample_id.is_unique:
        raise ValueError(f"Неполный или неоднозначный реестр {name}")
    return df


def metrics():
    df = pd.read_csv(RESULTS / "metrics.csv")
    cols = ["precision_50", "recall_50", "f1_50", "f1_75", "mean_iou"]
    for col in cols:
        if not df[col].between(0, 1).all():
            raise ValueError(f"Недопустимое значение {col}")
    if not df.pages.gt(0).all():
        raise ValueError("Нет страниц")
    return df.set_index(KEYS, verify_integrity=True).sort_index()


class Report:
    def __init__(self, draft):
        self.df = None if draft else metrics()
        self.external = manifest("external_datasets", 600)
        self.peter = self.external.query("dataset == 'Peter'")
        self.yat = manifest("yat19", 5000)
        if (self.peter.group_id.isna().any() or
                self.peter.groupby("group_id").split.nunique().max() != 1):
            raise ValueError("Нарушено разбиение по сериям Peter")
        if not draft:
            self.load_results()
        team_file = REPORT / "team.yaml"
        if not team_file.exists():
            team_file = REPORT / "team.example.yaml"
        self.team = yaml.safe_load(team_file.read_text("utf8"))
        self.students = list(zip(*(self.team[k] for k in
                                   ["members", "student_record_numbers", "contributions"]), strict=True))
        if len(self.students) not in (2, 3):
            raise ValueError("В команде должно быть два или три участника")
        self.doc = doc = Document()
        self.tables = self.figures = 0
        doc.core_properties.author = doc.core_properties.last_modified_by = ""
        doc.core_properties.title = TITLE
        doc.core_properties.comments = ""
        section = doc.sections[0]
        section.page_width, section.page_height = Mm(210), Mm(297)
        section.left_margin, section.right_margin = Mm(30), Mm(10)
        section.top_margin = section.bottom_margin = Mm(20)
        section.footer_distance = Mm(10)
        section.different_first_page_header_footer = True
        for name in ["Normal", "Heading 1", "Heading 2", "Footer"]:
            style = doc.styles[name]
            style.font.name, style.font.size = FONT, Pt(14)
            style.font.color.rgb = RGBColor(0, 0, 0)
            fonts = style.element.rPr.rFonts
            for attr in list(fonts.attrib):
                if "theme" in attr.lower():
                    del fonts.attrib[attr]
            fmt = style.paragraph_format
            fmt.space_before = fmt.space_after = Pt(0)
            fmt.line_spacing = 1.5
            fmt.first_line_indent = Mm(12.5)
            fmt.alignment = Align.JUSTIFY
        footer = section.footer.paragraphs[0]
        footer.paragraph_format.first_line_indent = Pt(0)
        footer.paragraph_format.line_spacing = 1
        footer.alignment = Align.CENTER
        field(footer, "PAGE")
        if draft:
            section.header.paragraphs[0].text = "ЧЕРНОВИК • предварительные данные"

    def load_results(self):
        self.policy = read_json("selection")
        self.fixed = self.policy["fixed"]
        self.summary = read_json("yat19_summary")
        if (self.fixed not in METHODS[1:] or self.summary["method"] != self.fixed or
                self.summary["pages"] != len(self.yat) or self.summary["errors"]):
            raise ValueError("Проверить итоговый прогон YAT и выбор Fixed")
        self.runs = pd.read_csv(RESULTS / "runs.csv")
        if self.runs.duplicated(KEYS + ["sample_id"]).any():
            raise ValueError("Повторные измерения страниц")
        expected = {("Peter", split): set(group.sample_id)
                    for split, group in self.peter.groupby("split")}
        for split, filename in [("random", "yat19_experiments"), ("hard", "hard")]:
            expected["YAT", split] = set(pd.read_csv(ROOT / f"data/splits/{filename}.csv").sample_id)
        expected["YAT", "full"] = set(self.yat.sample_id)
        if (expected["YAT", "random"] & expected["YAT", "hard"] or
                not (expected["YAT", "random"] | expected["YAT", "hard"]) <= expected["YAT", "full"]):
            raise ValueError("Проверить подвыборки YAT")
        groups = self.runs.groupby(KEYS)
        for pair, ids in expected.items():
            codes = ["P00", self.fixed, "P09"] if pair == ("YAT", "full") else CODES
            for code in codes:
                key = (*pair, code)
                part = groups.get_group(key)
                r = self.df.loc[key]
                if set(part.sample_id) != ids or len(ids) != r.pages:
                    raise ValueError(f"Несогласованный состав выборки {key}")
                if code == "Fixed" and not part.chosen.eq(self.fixed).all():
                    raise ValueError(f"Неверный код Fixed: {key}")
                for col in ("reference_objects", "predicted_objects", "true_positive_50"):
                    if part[col].sum() != r[col]:
                        raise ValueError(f"Устаревшие метрики {key}: {col}")
        self.df["macro"] = groups.f1_50.mean()
        self.test = self.df.loc[("Peter", "test"), :].loc[CODES]
        self.full = self.df.loc[("YAT", "full"), :].loc[["P00", self.fixed, "P09"]]
        self.statistics = read_json("statistical_analysis")
        self.paired = pd.DataFrame(self.statistics["comparisons"]).set_index(KEYS, verify_integrity=True)
        for ds, split, code in [("Peter", "test", "P09"), ("Peter", "test", "Fixed"),
                                ("YAT", "full", self.fixed)]:
            r = self.paired.loc[(ds, split, code)]
            m = self.df.loc[(ds, split, code)]
            if r.paired_images != m.pages or not math.isclose(r.delta_f1_50, m.delta_f1, abs_tol=1e-10):
                raise ValueError(f"Проверить парное сравнение {ds} {code}")

    def text(self, text, align=None, before=0, after=0, bold=False, spacing=1.5):
        p = self.doc.add_paragraph()
        p.add_run(text).bold = bold
        fmt = p.paragraph_format
        if align is not None:
            fmt.first_line_indent = Pt(0)
            p.alignment = align
        fmt.space_before, fmt.space_after = Pt(before), Pt(after)
        fmt.line_spacing = spacing
        return p

    def cover(self):
        t = self.team
        self.text("Министерство науки и высшего образования РФ\n"
                  "Федеральное государственное автономное\n"
                  "образовательное учреждение высшего образования\n"
                  f"«{t['university'].upper()}»", Align.CENTER, spacing=1)
        self.text(f"{t['institute']}\n{t['department']}", Align.CENTER, before=14)
        self.text("ОТЧЕТ О ВЫПОЛНЕНИИ ПРОЕКТА", Align.CENTER, before=58, bold=True)
        self.text(f"по дисциплине «{t['discipline']}»", Align.CENTER)
        self.text(TITLE.replace("текстовых строк", "текстовых\u00a0строк"), Align.CENTER,
                  before=22, after=60, bold=True)
        rows = [["Преподаватель", "", "__________", t["teacher"]]]
        rows.extend(["Студент", f"{t['group']}, {record}", "__________", name]
                    for name, record, _ in self.students)
        rows.append(["", "группа, № зачётной книжки", "подпись, дата", "инициалы, фамилия"])
        self.grid(rows, [36, 52, 34, 48], cover=True)
        self.text(f"{t['city']} {t['year']}", Align.CENTER, before=120 if len(rows) == 4 else 90)

    def grid(self, rows, widths, cover=False):
        assert sum(widths) == 170
        table = self.doc.add_table(rows=0, cols=len(widths))
        table.autofit = False
        if not cover:
            table.style = "Table Grid"
        for col, width in zip(table.columns, widths):
            col.width = Mm(width)
        for i, values in enumerate(rows):
            row = table.add_row()
            xml(row._tr.get_or_add_trPr(), "cantSplit")
            for j, (cell, value) in enumerate(zip(row.cells, values, strict=True)):
                cell.width = Mm(widths[j])
                p = cell.paragraphs[0]
                left = (i or cover) and (j == 0 or (len(widths) <= 3 and not cover))
                p.alignment = Align.LEFT if left else Align.CENTER
                fmt = p.paragraph_format
                fmt.first_line_indent, fmt.line_spacing = Pt(0), 1
                fmt.space_before = Pt(9 if cover else 2)
                fmt.space_after = Pt(2)
                fmt.keep_with_next = i < len(rows) - 1
                run = p.add_run(str(value))
                run.font.size = Pt((10 if i == len(rows)-1 else 14) if cover else 12)
                run.bold = not cover and i == 0

    def table(self, intro, title, rows, widths):
        self.tables += 1
        self.text(intro.format(self.tables), after=14).paragraph_format.keep_with_next = True
        self.text(f"Таблица {self.tables} – {title}", Align.LEFT).paragraph_format.keep_with_next = True
        self.grid(rows, widths)

    def figure(self, intro, title, path, width=150):
        self.figures += 1
        self.text(intro.format(self.figures), after=14).paragraph_format.keep_with_next = True
        p = self.text("", Align.CENTER, spacing=1)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Mm(width))
        self.text(f"Рисунок {self.figures} – {title}", Align.CENTER, after=14)

    def contents(self, headings):
        self.text("СОДЕРЖАНИЕ", Align.CENTER, after=22, bold=True).paragraph_format.page_break_before = True
        for i, (level, title) in enumerate(headings):
            p = self.text(title + "\t", Align.LEFT)
            fmt = p.paragraph_format
            fmt.left_indent = Mm(5 * (level-1))
            fmt.tab_stops.add_tab_stop(Mm(169), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            field(p, f"PAGEREF part{i} \\h")

    def heading(self, i, level, title):
        p = self.doc.add_paragraph(style=f"Heading {level}")
        fmt = p.paragraph_format
        fmt.page_break_before = level == 1
        fmt.space_after = Pt(22)
        if level == 2:
            fmt.space_before = Pt(22)
        special = not title[0].isdigit()
        if special:
            fmt.first_line_indent = Pt(0)
        p.alignment = Align.CENTER if special else Align.LEFT
        xml(p._p, "bookmarkStart", id=i, name=f"part{i}")
        p.add_run(title.upper() if special else title).bold = True
        xml(p._p, "bookmarkEnd", id=i)

    def sources(self):
        raw = (REPORT / "sources.md").read_text("utf8")
        date = re.search(r"Дата обращения: ([\d.]{10})", raw)[1]
        for i, name, url in re.findall(r"^(\d+)\. \[(.+?)\]\((\S+)\) —", raw, re.M):
            p = self.text(f"{i} {name.rstrip('.')}. – URL: {url} (дата обращения: {date}).")
            p.paragraph_format.keep_together = True

    def block(self, key):
        if key == "sources":
            self.sources()
        elif key == "environment":
            env = json.loads((ROOT / "results/environment.json").read_text("utf8"))
            pilot = pd.read_csv(ROOT / "results/pilot.csv")
            self.text(f"Вычислительная среда: {env['os'].split('-')[0]} {env['os'].split('-')[1]}, "
                      f"Python {env['python']}, {env['cpu'].split(' with')[0]}, "
                      f"{num(env['ram_gib'], 2)} ГиБ оперативной памяти, {env['gpu'].split(',')[0]}. "
                      f"В пилотном запуске на первых {len(pilot)} изображениях YAT-19 "
                      f"({', '.join(pilot.backend.unique())}) медиана времени детекции составила "
                      f"{num(pilot.ms.median(), 2)} мс. Последовательный отбор первых файлов "
                      "ограничивает применимость этого замера.")
        elif key in ("external", "splits"):
            ext, peter = self.external, self.peter
            if key == "external":
                quality = pd.read_csv(RESULTS / "external_image_quality.csv")
                if not quality.status.eq("ok").all() or set(quality.sample_id) != set(ext.sample_id):
                    raise ValueError("Проверить внешний анализ")
                rows = [["Набор", "Число", "Ширина, пикс.", "Высота, пикс.", "Контраст"]]
                for name, group in ext.groupby("dataset"):
                    rows.append([name, len(group), num(group.width.median(), 1), num(group.height.median(), 1),
                                 num(quality.loc[quality.dataset == name, "contrast"].mean(), 2)])
                self.table("В таблице {} приведены медианы размеров и средний контраст "
                           f"для {len(ext)} изображений четырёх выборок.",
                           "Характеристики внешних выборок", rows, [27, 23, 43, 42, 35])
                words = ext.loc[ext.dataset == "School", "annotation_count"].sum()
                self.text(f"В Peter учтено {int(peter.annotation_count.sum())} полигонов строк, "
                          f"в School – {int(words)} "
                          "полигонов слов. Для Old и Small доступен текст без построчных координат. "
                          "Поэтому контроль локализации проведён на Peter.", before=16)
            else:
                counts = peter.split.value_counts()
                self.text(f"Для {len(peter)} страниц Peter построено собственное разбиение. "
                          f"По первой части имени выделено серий: {peter.group_id.nunique()}. "
                          f"Целые серии распределены между обучением ({counts['train']} стр.), "
                          f"проверкой ({counts['validation']} стр.) и тестом ({counts['test']} стр.). "
                          "Это материал одного автора. Перенос между почерками не проверяется. "
                          "При диагностике до основной серии был виден результат одной тестовой "
                          "страницы. После диагностики параметры не менялись.")
        elif key == "yat_profile":
            y = self.yat
            quality = pd.read_csv(RESULTS / "yat19_image_quality.csv")
            if not quality.status.eq("ok").all() or set(quality.sample_id) != set(y.sample_id):
                raise ValueError("Проверить анализ YAT")
            self.text(f"В реестре пакета {len(y)} изображений из {y.group_id.nunique()} групп "
                      f"и {int(y.annotation_count.sum())} автоматически выделенных областей. "
                      f"Медиана числа областей на листе равна {num(y.annotation_count.median(), 1)}. "
                      f"Медиана доли листа, покрытой объединением полигонов, – "
                      f"{num(100 * quality.coverage.median(), 1)} %. "
                      "Для переноса полигонов из COCO на скан коэффициенты масштаба по ширине "
                      "и высоте вычисляются отдельно.")
        elif key == "yat_distribution":
            y = self.yat
            q = pd.read_csv(RESULTS / "yat19_image_quality.csv")
            self.figure("На рисунке {} видно, что несколько листов содержат значительно больше "
                        "областей, чем основная часть пакета.",
                        "Число и размеры областей автоматической разметки YAT-19",
                        RESULTS / "figures/regions_YAT.png", 165)
            self.text(f"На одном листе встречается от {int(y.annotation_count.min())} до "
                      f"{int(y.annotation_count.max())} областей. Половина наблюдений лежит между "
                      f"{int(y.annotation_count.quantile(.25))} и {int(y.annotation_count.quantile(.75))}. "
                      "Короткие отметки в графах ведомости и длинные рукописные записи получают "
                      "одинаковый вес при подсчёте объектов. Поэтому разворот с большим числом "
                      "мелких записей сильнее влияет на общую метрику, чем обложка с одной надписью.")
            self.text(f"Медиана яркости сканов равна {num(q.brightness.median(),1)} по шкале 0–255. "
                      f"Среднее стандартное отклонение яркости – {num(q.contrast.mean(),2)}. "
                      "Тёмная рамка сканера может увеличить это отклонение даже при слабом "
                      "контрасте штрихов. Для оценки состояния записей дополнительно измерены "
                      "локальный контраст и неоднородность фона.")
        elif key == "team":
            self.table("В таблице {} предусмотрена запись вклада каждого участника.",
                       "Индивидуальный вклад", [["Участник", "Выполненная работа"]]
                       + [[name, work] for name, _, work in self.students], [48, 122])
        elif key == "datasets":
            self.table("В таблице {} единица наблюдения указана отдельно для каждого корпуса.",
                       "Русскоязычные ресурсы для OCR и HTR", [
                           ["Корпус", "Материал", "Доступная разметка"],
                           ["YAT-19 [2]", "Рукописи XIX века", "Машинные области строк"],
                           ["Digital Peter [4]", "Рукописи Петра I", "Полигоны, транскрипции"],
                           ["School Notebooks RU [13]", "Записи в тетрадях", "Полигоны COCO"],
                           ["Russian OCR Small [12]", "Фрагменты разных типов", "Текст изображения"],
                           ["Russian Old Orthography OCR [11]", "Дореформенная печать", "Текст страницы или книги"],
                           ["HWR200 [6]", "Современные рукописи", "Связанные снимки текста"],
                           ["IDP-forms [7]", "Поля бланков", "Текст блока"],
                       ], [54, 53, 63])
        elif key == "methods":
            self.table("В таблице {} приведены десять входных вариантов для одного детектора.",
                       "Преобразования страницы", [
                           ["Код", "Операция", "Проверяемый эффект"],
                           ["P00", "Исходник", "База для парных сравнений"],
                           ["P01", "Градации серого", "Потеря цветового контраста"],
                           ["P02", "CLAHE", "Усиление бледных штрихов"],
                           ["P03", "Порог Оцу", "Отделение фона по всей странице"],
                           ["P04", "Локальный порог", "Компенсация теней"],
                           ["P05", "Медианный фильтр", "Подавление отдельных точек"],
                           ["P06", "Нерезкая маска", "Усиление границ"],
                           ["P07", "Коррекция наклона", "Выравнивание строк"],
                           ["P08", "CLAHE, медиана", "Подавление усиленного шума"],
                           ["P08b", "Поворот, CLAHE", "Совместное действие двух операций"],
                       ], [20, 57, 93])
        elif key == "distortion_results" and (RESULTS / "robustness_experiments.csv").exists():
            self.distortion_results()
        elif self.df is None:
            self.text(f"[Черновик: ожидаются данные — {key}]", Align.CENTER, before=18)
        elif key in ("Peter", "YAT"):
            self.comparison(key)
        elif key in ("distortion_results", "model_results", "yat_subsets", "correlations",
                     "errors", "advice", "conclusion"):
            getattr(self, key)()
        else:
            raise ValueError(f"Не подключён источник данных: {key}")

    def distortion_results(self):
        data = pd.read_csv(RESULTS / "robustness_experiments.csv")
        names = dict(blur="Размытие, σ", noise="Шум, σ", contrast="Контраст, множитель",
                     brightness="Яркость, прибавка", jpeg="Качество JPEG",
                     rotation="Поворот, градусы", shadow="Тень, доля")
        if (len(data) != 28 or data.count_images.nunique() != 1 or data.clean_f1.nunique() != 1
                or not data.f1_50.between(0, 1).all()):
            raise ValueError("Неполная проверка искажений")
        clean = data.clean_f1.iloc[0]
        rows = [["Искажение", "Метод", "Уровень 1: F1", "Уровень 2: F1"]]
        results = []
        for kind, levels in CONFIG["distortions"].items():
            part = data[data.distortion == kind]
            repair, = set(part.method) - {"P00"}
            row = [names[kind], repair]
            for level in levels:
                values = part[part.level == level].set_index("method", verify_integrity=True)
                raw, fixed = values.loc[["P00", repair], "f1_50"]
                row.append(f"{str(level).replace('.', ',')}: {num(raw)} → {num(fixed)}")
                results.append((raw, fixed, kind, level))
            rows.append(row)
        self.table("В таблице {} после значения параметра показан микро-F1 до и после "
                   f"коррекции. На тех же {int(data.count_images.iloc[0])} страницах Peter "
                   f"без искажений P00 дал {num(clean)}.",
                   "Устойчивость на части теста Peter", rows, [46, 22, 51, 51])
        raw, fixed, kind, level = min(results, key=lambda x: x[0])
        self.text(f"Минимум F1 до коррекции: {num(raw)} ({names[kind].lower()}, "
                  f"{str(level).replace('.', ',')}). Разность с исходным уровнем составила "
                  f"{num(raw-clean, 4)}, эффект коррекции на этом искажении – {num(fixed-raw, 4)}. "
                  f"Из {len(results)} условий рост после коррекции отмечен в "
                  f"{sum(b > a for a, b, *_ in results)}. Условия проверялись на одних страницах, "
                  "поэтому это число не оценивает вероятность улучшения на новом документе.", before=16)

    def comparison(self, dataset):
        peter = dataset == "Peter"
        df = self.test if peter else self.full
        subject = "детекции на Peter" if peter else "согласованности с псевдоразметкой YAT-19"
        rows = [["Метод", "Точность", "Полнота", "F1 (0,50)", "F1 (0,75)", "IoU", "MAE"]]
        for code, r in df.iterrows():
            rows.append([code, num(r.precision_50), num(r.recall_50), num(r.f1_50),
                         num(r.f1_75), num(r.mean_iou), num(r.count_mae, 2)])
        self.table("В таблице {} приведены показатели " + subject + ".",
                   f"{dataset}: {int(df.pages.iloc[0])} стр.", rows, [21, 27, 26, 27, 27, 21, 21])
        code, split = ("P09", "test") if peter else (self.fixed, "full")
        pair = self.paired.loc[(dataset, split, code)]
        self.text(f"Для {code} относительно P00 разность микро-F1 равна {num(pair.delta_f1_50, 5)}. "
                  f"По страницам: рост – {pair.improved}, снижение – {pair.degraded}, "
                  f"без изменений – {pair.unchanged}. На {pair.paired_groups} группах "
                  f"95%-й интервал разности составил [{num(pair.ci_low, 5)}; {num(pair.ci_high, 5)}].",
                  before=16)
        if peter:
            best = df.loc[METHODS, "f1_50"].idxmax()
            self.text(f"Среди отдельных вариантов максимум на тесте достигнут у {best} "
                      f"({num(df.at[best, 'f1_50'], 4)}). Для Fixed по validation выбран "
                      f"{self.fixed} (F1 {num(self.policy['validation'][self.fixed], 4)}). "
                      f"На тесте разность P09 и Fixed равна "
                      f"{num(df.at['P09', 'f1_50'] - df.at['Fixed', 'f1_50'], 5)}.")
            p = pair.holm_p
            self.text(f"Для интервала выполнено {self.statistics['bootstrap_repeats']} парных "
                      "бутстреп-повторов с выбором целых серий. Критерий Уилкоксона для средних "
                      "постраничных разностей по сериям с поправкой Холма по сравнениям теста "
                      f"дал p {'< 0,0001' if p < .0001 else '= ' + num(p, 4)}. Он проверяет сдвиг "
                      "групповых разностей, тогда как интервал построен по суммарным счётчикам.")
        else:
            a, b = df.loc["P00"], df.loc[self.fixed]
            self.text(f"Из {int(a.reference_objects)} псевдометок при пороге 0,50 совпали "
                      f"{int(a.true_positive_50)} для P00 и {int(b.true_positive_50)} для "
                      f"{self.fixed}. Среднее время обработки с детекцией составило соответственно "
                      f"{num(a.total_time_ms, 2)} и {num(b.total_time_ms, 2)} мс на страницу. "
                      f"Селектор выбрал {self.fixed} для {self.summary['adaptive_methods'].get(self.fixed, 0)} "
                      "страниц. При совпадении обработки использованы сохранённые предсказания.")

    def model_results(self):
        ml = pd.read_csv(RESULTS / "ml_metrics.csv").set_index(KEYS, verify_integrity=True)
        r = ml.loc[("Peter", "test", "P09")]
        importance = pd.read_csv(RESULTS / "ml_feature_importance.csv").nlargest(2, "importance")
        top = ", ".join(f"{FEATURES[x.feature]} ({num(x.importance)})" for x in importance.itertuples())
        counts = self.runs.query("dataset == 'Peter' and split == 'test' and method == 'P09'").chosen.value_counts()
        self.text(f"При прогнозировании десяти значений F1 средняя абсолютная ошибка равна "
                  f"{num(r.mae)}, среднеквадратическая – {num(r.rmse)}, R² = {num(r.r2)}. Наибольшие значения "
                  f"важности в лесе: {top}. Это характеристика разбиений деревьев. Из неё нельзя "
                  "заключить, что изменение данного признака улучшит детекцию.")
        self.text(f"P09 выбрал {self.fixed} на {counts.get(self.fixed, 0)} страницах из {counts.sum()}. "
                  f"Средний постраничный F1 у P09 составил {num(self.test.at['P09', 'macro'], 4)}, "
                  f"у Oracle – {num(self.test.at['Oracle', 'macro'], 4)}. Разрыв показывает резерв "
                  "при выборе из тех же десяти вариантов с одинаковым весом каждой страницы.")
        self.figure("На рисунке {} разделены затраты на подготовку входа и детекцию.",
                    "Среднее время на тесте Peter", RESULTS / "figures/times_Peter_test.png", 137)
        self.text(f"Пакетный выбор P09 занял в среднем {num(r.selection_ms, 4)} мс на страницу. "
                  "Он включён во время предобработки. Чтение файлов и расчёт признаков исключены. "
                  "Время Oracle соответствует выбранным вариантам без затрат на их полный перебор.")

    def yat_subsets(self):
        rows = [["Выборка", "Страниц", "P00", "Fixed", "Rule", "P09", "Oracle"]]
        for split, label in [("random", "Случайная"), ("hard", "Трудная")]:
            part = self.df.loc[("YAT", split), :]
            rows.append([label, int(part.at["P00", "pages"]),
                         *[num(part.at[m, "f1_50"], 4) for m in rows[0][2:]]])
        self.table("В таблице {} сопоставлен микро-F1 относительно автоматических областей "
                   f"на двух подвыборках YAT-19. Fixed соответствует {self.fixed}.",
                   "Согласованность при IoU ≥ 0,50", rows, [33, 26, 22, 22, 22, 22, 23])
        random = self.df.loc[("YAT", "random", "P09")]
        hard = self.df.loc[("YAT", "hard", "P09")]
        self.text(f"Разность P09 и P00 составила {num(random.delta_f1, 5)} на случайных страницах "
                  f"и {num(hard.delta_f1, 5)} на трудных. На второй выборке состав дефектов "
                  "зависит от порядка отбора, поэтому оценки нельзя усреднять.", before=16)
        self.figure("На рисунке {} показано, как соотносятся точность и полнота совпадений "
                    "для двух способов выбора на случайной подвыборке.",
                    "Fixed и P09 на случайных страницах YAT-19",
                    RESULTS / "figures/fixed_ml_YAT_random.png", 118)

    def correlations(self):
        corr = pd.read_csv(RESULTS / "correlations.csv")
        quartiles = pd.read_csv(RESULTS / "quality_groups.csv")
        for ds, split, method, subject in [("Peter", "test", "P09", "тесте Peter"),
                                          ("YAT", "full", self.fixed, "полном пакете YAT-19")]:
            part = corr[(corr.dataset == ds) & (corr.split == split) &
                        corr.feature.isin(FEATURES)].dropna(subset=["spearman_rho"])
            findings = []
            for code, target, label in [("P00", "f1_50", "F1 исходника"),
                                        (method, "delta_f1_50", f"разностью {method} и P00")]:
                group = part[(part.method == code) & (part.target == target)]
                if group.empty:
                    findings.append(f"для связи с {label} нет определённых коэффициентов")
                    continue
                row = group.loc[group.spearman_rho.abs().idxmax()]
                findings.append(f"с {label} – {FEATURES[row.feature]} "
                                f"(ρ = {num(row.spearman_rho)}, n = {int(row.n)})")
            self.text(f"На {subject} наибольшие по модулю ранговые корреляции Спирмена: "
                      + "; ".join(findings) + ".")
            if ds == "Peter":
                q = quartiles.query("dataset == 'Peter' and split == 'test' and "
                                    "feature == 'contrast' and method == 'P09'").sort_values("quartile")
                if len(q) >= 2:
                    self.text("В крайних группах контраста разность микро-F1 P09 и P00 составила "
                              f"{num(q.iloc[0].delta_f1, 4)} при низком и {num(q.iloc[-1].delta_f1, 4)} "
                              "при высоком контрасте.")
        groups=quartiles.query("split=='full' and feature=='sharpness' and method=='P06'").sort_values("quartile")
        self.text("В нижней четверти YAT-19 по дисперсии лапласиана изменение F1 от P06 составило "
                  f"{num(groups.iloc[0].delta_f1,4)}, в верхней – {num(groups.iloc[-1].delta_f1,4)}. "
                  "Такая связь не доказывает причинность: на признак влияет и плотность штрихов.")

    def errors(self):
        cases = pd.read_csv(RESULTS / "error_analysis.csv")
        chosen = cases[cases.dataset.isin(["Peter", "YAT"])].drop_duplicates("case").head(4)
        if chosen.empty:
            raise ValueError("Нет примеров анализа ошибок")
        indexed = self.runs.set_index(KEYS + ["sample_id"], verify_integrity=True)
        rows = [["Код", "Признак отбора", "Метод", "FP", "FN", "F1"]]
        for item in chosen.itertuples():
            a, b = [indexed.loc[(item.dataset, item.split, code, item.sample_id)]
                    for code in ("P00", item.method)]
            rows.append([item.sample_id, item.case, item.chosen,
                         f"{int(a.false_positive_50)} → {int(b.false_positive_50)}",
                         f"{int(a.false_negative_50)} → {int(b.false_negative_50)}",
                         f"{num(a.f1_50)} → {num(b.f1_50)}"])
        self.table("В таблице {} для отдельных страниц показаны изменения от P00 к фактически "
                   "применённой обработке. В YAT счётчики обозначают расхождения с псевдометками.",
                   "Целевой разбор отдельных страниц", rows, [22, 43, 22, 22, 22, 39])
        self.text("На Y01168 после порога Оцу визуально исчез почти весь бледный текст. "
                  "На Y03023 CLAHE выделил и штрихи, и фактуру бумаги; совпали все пять областей. "
                  "Из 348 экспериментальных страниц ИИ-ассистент просмотрел 30 с наибольшей суммой "
                  "FP и FN. На разворотах встречаются короткие рамки внутри одной длинной записи, "
                  "на Y00054 обнаружены надписи на цветовой шкале. Это наблюдения по миниатюрам, "
                  "без независимой экспертной разметки.", before=16)
        self.text("На P0001 в Digital Peter видны надписи за пределами целевого рукописного "
                  "фрагмента. Их обнаружение снижает формальную точность. Вложенные фрагменты "
                  "и неполное покрытие страницы разметкой могут давать похожие значения F1.")

    def advice(self):
        a, b = self.test.loc["P00"], self.test.loc["P09"]
        self.text(f"На тесте Peter число пропусков для P00 и P09 равно {int(a.false_negative_50)} "
                  f"и {int(b.false_negative_50)}, число лишних областей – {int(a.false_positive_50)} "
                  f"и {int(b.false_positive_50)}. При подготовке материала для ручной вычитки "
                  "стоит отдельно оценивать стоимость поиска пропущенной строки и удаления лишней рамки.")
        self.text("Перед применением на другом фонде следует отобрать документы с разной "
                  "плотностью письма и разметить все строки, включая слабые пометки на полях. "
                  "Проверку лучше проводить по целым делам, сохраняя исходники для повторной обработки.")

    def conclusion(self):
        self.text(f"В обзоре сопоставлены семь русскоязычных наборов. Программно изучены "
                  f"{len(self.external)} внешних изображений и {len(self.yat)} страниц YAT-19. "
                  f"Из внешних выборок для контроля строк использован Digital Peter: "
                  f"{len(self.peter)} страниц, включая {int(self.test.at['P00', 'pages'])} тестовых.")
        self.text(f"Микро-F1 при пороге 0,50 на тесте Peter составил "
                  f"{num(self.test.at['P00', 'f1_50'], 4)} для исходника, "
                  f"{num(self.test.at['Fixed', 'f1_50'], 4)} для фиксированной обработки "
                  f"{self.fixed}, {num(self.test.at['Rule', 'f1_50'], 4)} для простого правила и "
                  f"{num(self.test.at['P09', 'f1_50'], 4)} для случайного леса.")
        for code in ["Fixed"]:
            r = self.paired.loc[("Peter", "test", code)]
            interpretation = ("интервал целиком выше нуля; метод стоит проверить на новых почерках"
                              if r.ci_low > 0 else
                              "интервал целиком ниже нуля; для этих условий предпочтителен исходник"
                              if r.ci_high < 0 else
                              "интервал включает ноль; устойчивое преимущество обработки не установлено")
            self.text(f"{code} относительно P00: разность {num(r.delta_f1_50, 5)}, "
                      f"95%-й интервал [{num(r.ci_low, 5)}; {num(r.ci_high, 5)}]. "
                       f"Полученный {interpretation}.")
        self.text("Преимущество адаптивной обработки не подтвердилось. На тесте лес всегда "
                  "выбирал повышение резкости. Небольшая выборка и слабая предсказуемость "
                  "постраничных различий могли привести к предпочтению одного варианта. "
                  "При переносе на YAT-19 у 3215 страниц хотя бы один признак выходил за "
                  "диапазон обучения, что дополнительно ограничивает применение модели.")
        self.text("Снижение контраста и сильное размытие в контролируемом опыте ухудшали "
                  "локализацию. Умеренный шум не дал ожидаемого снижения. Выигрыш от CLAHE "
                  "и исправления наклона зависел от силы искажения. На тесте Peter обе "
                  "бинаризации не улучшили F1 ни на одной странице; подтверждения пользы "
                  "бинаризации для других типов документов по этому тесту нет.")
        y = self.full.loc[self.fixed]
        a = self.full.loc["P00"]
        self.text(f"На полном пакете YAT-19 применение {self.fixed} дало изменение микро-F1 "
                  f"согласованности с PP-OCRv6 на {num(y.delta_f1, 5)}. При IoU ≥ 0,75 "
                  f"направление эффекта изменилось: F1 вырос с {num(a.f1_75,4)} до "
                  f"{num(y.f1_75,4)}. При основном пороге интервал разности включает ноль. Для вывода о качестве "
                  "детекции на этом материале требуется независимая построчная разметка. "
                  "По данным эксперимента нельзя судить и о точности чтения символов.")

    def build(self, path):
        lines = [l.strip() for l in (REPORT / "content.md").read_text("utf8").splitlines() if l.strip()]
        heads = [(len(l.split()[0]), l.split(" ", 1)[1]) for l in lines if l.startswith("#")]
        self.cover()
        self.contents(heads)
        i = 0
        for line in lines:
            if line.startswith("#"):
                self.heading(i, *heads[i])
                i += 1
            elif line.startswith("@"):
                self.block(line[1:])
            else:
                self.text(line, before=16 if self.doc._element.body[-2].tag == qn("w:tbl") else 0)
        self.doc.save(path)
        return heads


def render(path):
    from win32com.client import DispatchEx
    word = DispatchEx("Word.Application")
    try:
        word.Visible = False
        word.DisplayAlerts = 0
        word.AutomationSecurity = 3
        doc = word.Documents.Open(str(path), AddToRecentFiles=False)
        try:
            doc.RemovePersonalInformation = True
            for _ in range(2):
                doc.Repaginate()
                doc.Fields.Update()
            doc.Save()
            doc.ExportAsFixedFormat(str(path.with_suffix(".pdf")), 17, IncludeDocProps=False,
                                    CreateBookmarks=1)
        finally:
            doc.Close(False)
    finally:
        word.Quit()


def verify(path, headings, draft):
    with pymupdf.open(path.with_suffix(".pdf")) as pdf:
        pages = [p.get_text().strip() for p in pdf]
        (WORK / "pages.txt").write_text("\n".join(f"{i}: {len(t)} {t[:65]!r} … {t[-48:]!r}"
                                                  for i, t in enumerate(pages, 1)), "utf8")
        if not draft and not 18 <= len(pdf) <= 25:
            raise ValueError(f"Число страниц: {len(pdf)}")
        for i, page in enumerate(pdf, 1):
            assert math.isclose(page.rect.width, 595, abs_tol=1)
            assert math.isclose(page.rect.height, 842, abs_tol=1)
            nums = [w[4] for w in page.get_text("words") if w[1] > 790 and 292 < w[0] < 337]
            if (i == 1 and "1" in nums) or (i > 1 and str(i) not in nums):
                raise ValueError(f"Ошибка номера страницы {i}")
        refs = re.findall(r"\.{2,}\s*(\d+)", pages[1])
        if len(refs) != len(headings):
            raise ValueError(f"В содержании {len(refs)} номеров из {len(headings)}")
        for ref, (_, title) in zip(refs, headings):
            if "".join(title.lower().split()) not in "".join(pages[int(ref)-1].lower().split()):
                raise ValueError(f"Содержание: {title}, стр. {ref}")
        print(f"{len(pdf)} pages, {len(refs)} references OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true", help="Черновик без итоговых сравнений")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / ("draft.docx" if args.draft else "report.docx")
    heads = Report(args.draft).build(path)
    render(path)
    verify(path, heads, args.draft)
    if not args.draft:
        for item in [path, path.with_suffix(".pdf")]:
            shutil.copyfile(item, REPORT / item.name)


if __name__ == "__main__":
    main()
