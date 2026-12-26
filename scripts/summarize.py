"""Render the measured values used by the short research summary and README."""

import json
from pathlib import Path

import pandas as pd


def publish():
    folder = Path("results")
    metrics = pd.read_csv(folder / "metrics.csv")
    info = json.loads((folder / "selection.json").read_bytes())
    pages = pd.read_csv(folder / "yat19_page_results.csv")
    test = metrics.query("dataset=='Peter' and split=='test'").set_index("method")
    random = metrics.query("dataset=='YAT' and split=='random'").set_index("method")
    full = metrics.query("dataset=='YAT' and split=='full'").set_index("method")
    ml = pd.read_csv(folder / "ml_metrics.csv").query("split=='test' and method=='P09'").iloc[0]
    selected = info["fixed"]
    records = []
    for name, table in [("Peter test", test), ("YAT random", random), ("YAT full", full)]:
        for method, r in table.iterrows():
            if name == "YAT random" and method not in ("P00", "P02", "Fixed", "P09", "Rule", "Oracle"):
                continue
            if method == "Fixed" and name == "Peter test":
                continue
            records.append(
                {
                    "Выборка": name,
                    "Метод": method,
                    "Страниц": r.pages,
                    "P@50": r.precision_50,
                    "R@50": r.recall_50,
                    "F1@50": r.f1_50,
                    "F1@75": r.f1_75,
                    "ΔF1@50": r.delta_f1,
                    "мс/стр.": round(r.total_time_ms, 2),
                }
            )
    table = pd.DataFrame(records).to_markdown(index=False, floatfmt=".4f")
    rows = f"""## Результаты измерений

На validation Digital Peter выбран **{selected}** (micro-F1@50 {info["validation"][selected]:.4f}).
На test изменение относительно оригинала составило {test.loc[selected, "delta_f1"]:+.4f}.
Выбор случайного леса дал {ml.f1_50:.4f} ({ml.delta_fixed:+.4f} к фиксированному методу).
На всём пакете YAT изменение согласованности составило {full.loc[selected, "delta_f1"]:+.4f}.
Значения Δ даны в абсолютных единицах F1. Строки YAT random входят в YAT full.

{table}
"""
    readme = Path("README.md")
    readme.write_text(
        readme.read_text(encoding="utf8").split("## Результаты измерений")[0].rstrip() + "\n\n" + rows,
        encoding="utf8",
    )
    shift = pd.read_csv(folder / "robustness_experiments.csv")
    shift["change"] = shift.f1_50 - shift.clean_f1
    worst = shift[shift.method == "P00"].nsmallest(1, "change").iloc[0]
    choices = (
        pd.read_csv(folder / "runs.csv").query("method=='P09' and split=='test'").chosen.value_counts()
    )
    environment = json.loads((folder / "environment.json").read_bytes())
    effects = pd.read_csv(folder / "preprocessing_effects.csv")
    effect = effects.query("split=='test' and method==@selected").iloc[0]
    text = f"""# Результаты исследования

В [обзоре](results/datasets_overview.csv) семь наборов. Исследованы {len(pages)} страниц YAT-19,
240 Digital Peter, 60 School Notebooks RU, 200 фрагментов Russian OCR Small и 100 страниц
Russian Old Orthography OCR. HWR200 и IDP-forms рассмотрены по публикациям.
Отчёт: [DOCX](report/report.docx), [PDF](report/report.pdf). Методика и команды: [README](README.md).
Защита: [PPTX](report/defense.pptx), [PDF](report/defense.pdf). Рабочий каталог `russian-ocr-preprocessing-analysis`.
Репозиторий готов локально. GitHub CLI отсутствует, публичного URL нет. В team.yaml требуются данные команды и подтверждённый вклад.

{rows}

### Интерпретация

* Модель PP-OCRv4 Mobile локализует также фрагменты и надписи вне целевой рукописи.
  В Peter на P0001 это заметно выше и ниже основного фрагмента. На контрольной выборке
  {selected} улучшил F1 на {effect.improved_share:.1%} страниц, ухудшил на {effect.degraded_share:.1%}.
* Случайный лес обучен только на 144 страницах Peter. На 48 тестовых страницах прогноз F1:
  MAE {ml.mae:.4f}, RMSE {ml.rmse:.4f}, R² {ml.r2:.4f}. Выборы: {choices.to_dict()}.
  Oracle использует ответы тестовых страниц и недоступен на практике.
* Из 14 контролируемых изменений на 20 тестовых страницах максимальное снижение F1
  вызвало {worst.distortion} (параметр {worst.level:g}): {worst.clean_f1:.4f} → {worst.f1_50:.4f}.
  См. [отдельный эксперимент](results/robustness_experiments.csv).
* В YAT нет проверенных транскрипций, все 331 775 полигонов получены автоматически.
  Внешняя оценка ограничена одним автором. Геометрия слов School и вырезки Small не дают
  оснований для сравнения F1 строк с Peter. Зависимости по группам не доказывают причинность.

### Воспроизведение

Зафиксированный запуск: признаки внешних данных 25,91 с, YAT 217,02 с;
сравнение Peter 174,56 с, YAT 209,97 с; искажения 150,09 с; обучение с экспортом 0,59 с;
полная обработка 606,54 с с учётом 696 сохранённых результатов. Ошибок на YAT: 0.
38 тестов пройдены. Из чистого кэша воспроизведено 100 сочетаний без расхождений по TP и F1.
На YAT F1@75 вырос с 0,0966 до 0,1019, при IoU 0,50 интервал изменения F1 включает ноль.
Методы: оригинал, серый, CLAHE, Оцу, адаптивный порог, медианный фильтр, резкость,
выравнивание и две комбинации CLAHE. Визуальный разбор: [30 страниц](results/visual_review.md).

{environment["os"]}, {environment["cpu"]}, {environment["ram_gib"]} ГиБ, {environment["gpu"]}.
ONNX Runtime {environment["ort"]}, DirectML. Параметры и seed 42 в `configs/experiment.yaml`.
Команды из корня проекта после установки `requirements.txt`:

```text
python scripts/run_pipeline.py --resume
python -m pytest -q
python -m scripts.audit
```
"""
    Path("FINAL_SUMMARY.md").write_text(text, encoding="utf8")


if __name__ == "__main__":
    publish()
