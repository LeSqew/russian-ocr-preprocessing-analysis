# Детекция текстовых строк на русскоязычных документах

Проект по прикладному ИИ, СФУ, 2026. Исследуем, как контраст, резкость, наклон и фон связаны с локализацией строк и можно ли выбирать обработку до запуска детектора. Содержание строк не распознаём.

## Данные

| Набор | Единица и назначение |
|---|---|
| [YAT-19](https://huggingface.co/datasets/konstantinkozhin/YAT-19) | Целевой домен XIX века. Только `images 1440/images 1.zip`, `jsons/jsons 1.zip` и `metadata.csv`. |
| [Digital Peter](https://huggingface.co/datasets/ai-forever/Peter) | 240 страниц рукописей, 3 519 полигонов строк. Независимая от детектора разметка. |
| [School Notebooks RU](https://huggingface.co/datasets/ai-forever/school_notebooks_RU) | 60 фотографий, 9 458 областей слов; геометрия и статистика. |
| [Russian OCR Small](https://huggingface.co/datasets/Foximaz/russian_ocr_small) | 200 рукописных фрагментов с текстом. |
| [Russian Old Orthography OCR](https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr) | 100 пар PNG и TXT, дореформенная печать. |
| [HWR200](https://huggingface.co/datasets/AntiplagiatCompany/HWR200), [IDP-forms](https://github.com/ai-forever/htr_datasets/tree/main/IDP-forms) | Только обзор. |

В COCO YAT поля `images` задают исходные размеры, `annotations` содержат `segmentation`, `bbox`, `score`. Координаты пересчитываются отдельно по обеим осям. Совпадение с автоматическими областями PP-OCRv6 измеряет **согласованность**. Реальная строка без псевдометки может учитываться как ложное обнаружение. Транскрипции YAT не оценивались.

В [обзоре](results/datasets_overview.csv) приведены лицензии, [сравнение](results/datasets_comparison.md) объясняет выбор корпусов. [Внешние выборки](EXTERNAL.md) и [контрольные суммы](results/download_manifest.json) позволяют восстановить состав данных. В репозитории нет сканов и исходных текстов.

## Протокол

Используем [PP-OCRv4 Mobile](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_detection.html) (PaddleOCR, Apache-2.0). [Экспорт RapidOCR v3.10.0](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx) загружается автоматически с проверкой SHA-256. ONNX Runtime получает BGR, масштабированный с сохранением пропорций до 960 пикселей по длинной стороне, с дополнением до квадрата. Порог карты 0,30, средняя вероятность внутри контура ≥ 0,50. Ориентированный прямоугольник расширяется по отношению площади к периметру. Результат может включать части строк, надписи на полях, печати. Дробление и слияние влияют на [полигональные метрики](METRICS.md).

`P00` — оригинал, `P01` — серый, `P02` — CLAHE, `P03` — Оцу, `P04` — адаптивный гауссов порог, `P05` — медианный фильтр, `P06` — нерезкое маскирование, `P07` — коррекция наклона, `P08` — CLAHE с медианным фильтром, `P08b` — поворот и CLAHE. При повороте холст расширяется, вершины возвращаются по обратной матрице. [Конфигурация](configs/experiment.yaml) фиксирует seed, пороги и параметры.

Digital Peter разделён по сериям страниц (144/48/48). Это собственное разбиение; автор один. На train случайный лес из 160 деревьев обучается предсказывать десять постраничных F1 по [признакам изображения](QUALITY.md). При разнице прогнозов до 0,002 предпочтение имеет P00, далее менее затратный метод. Фиксированный активный метод выбирается по micro-F1 на validation с тем же допуском. `Rule` включает CLAHE при яркости или контрасте ниже первого квартиля train. `P09` — выбор леса. `Oracle` использует известные ответы и ограничивает сверху средний постраничный F1, для micro-F1 это ориентир. Время выбора P09 измерено пакетно, извлечение признаков и чтение с диска во время детекции не входят.

## Воспроизведение

Проверено в Windows 10 x64, Python 3.12, 16 ГБ ОЗУ. Желательно 20 ГБ свободного места. Для PDF нужен установленный Microsoft Word. На других ОС предусмотрен CPU через ONNX Runtime; там полный запуск не проверялся. Команды выполняются из корня. В Windows PowerShell можно обойтись без активации:

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python scripts/run_pipeline.py --device auto --resume
```

Альтернатива с установленным Python: `python -m venv .venv`, активация окружения, `python -m pip install -r requirements.txt`. При наличии DirectML `auto` выбирает адаптер 0, иначе CPU. Для явного выбора используйте `--device cpu` или `--device dml`.

```bash
python scripts/run_pipeline.py --stage download
python scripts/run_pipeline.py --stage analyze
python scripts/run_pipeline.py --stage experiments --smoke-test --limit 2
python -m scripts.check_reproduction
python scripts/run_pipeline.py --stage experiments
python scripts/run_pipeline.py --stage robustness
python -m scripts.train
python scripts/run_pipeline.py --stage predict
python scripts/run_pipeline.py --stage evaluate
python scripts/run_pipeline.py --stage report
python -m scripts.audit
```

`quality` объединён с `analyze`. Отладочный запуск ограничивает число страниц каждой части для детекции, проверяет повторное использование предсказаний и пишет `data/cache/smoke.csv`. Без явного `--stage experiments` он также подготавливает данные и признаки. Прерванный запуск продолжайте с `--resume`. Изменённые параметры модели и преобразований меняют ключ кэша. Для воспроизведения используйте закреплённые ревизии; при замене исходных файлов очистите соответствующий локальный кэш.

Для своих изображений, каталога или ZIP:

```bash
python -m scripts.predict page.jpg --method P02 --visualize
python -m scripts.predict scans.zip --method auto --pages names.txt --resume --visualize
```

`names.txt` содержит по одному имени в строке. Выход — JSON и при запросе JPEG в `examples/predictions/`. Для `auto` используйте [собственные веса](weights/preprocessing_selector.joblib) либо повторите обучение. Загружайте через joblib только доверенные файлы.

## Материалы

`src/` — обработка, признаки, детектор и оценка; `scripts/` — команды; `tests/` — тесты; `data/manifests/` и `data/splits/` — перечни страниц; `results/` — сводки и графики. [Инструкция по сборке отчёта](REPORT.md) · [Статистика](results/datasets_statistics.csv) · [Все метрики](results/metrics.csv) · [Ошибки](results/error_analysis.csv). Готовые отчёт и презентация в публичный репозиторий не входят: они собираются локально и исключены из Git вместе с персональными данными.

Локальные примеры и контактные листы создаёт `python -m scripts.analyze_errors`. Ограничения прав на исходные сканы учтены исключением каталога `examples/` из Git. [Описание рисунков](FIGURES.md).

![Контроль на рукописях Digital Peter](results/figures/scores_Peter_test.png)

### Почему выбор селектора оказался постоянным

На тесте Peter лес предсказал преимущество P06 на всех 48 страницах. Из 144 обучающих страниц на 142 выбрана та же обработка. Модель слабо различает индивидуальные отклонения от среднего эффекта. На YAT 3 215 страниц выходят за диапазон train хотя бы по одному из 11 признаков; в том числе 1 301 — по ширине. Это ограничивает перенос, но не объясняет само по себе одинаковые решения на Peter. Воспроизведение: `python -m scripts.selector_diagnostics`. [Диапазоны признаков](results/selector_diagnostics.csv).

### Публикация

Публичный репозиторий: <https://github.com/LeSqew/russian-ocr-preprocessing-analysis>.

В публикуемую часть не входят документы отчёта и презентации и персональные данные: `report/report.docx`, `report/report.pdf`, `report/defense.pptx`, `report/defense.pdf`, `report/team.yaml` исключены в `.gitignore`. Шаблон сведений команды — `report/team.example.yaml`; для локальной сборки скопируйте его в `report/team.yaml` и заполните. Перед публикацией убедитесь, что личные сведения не попали в коммиты и документы.

## Результаты измерений

На validation Digital Peter выбран **P06** (micro-F1@50 0.2368).
На test изменение относительно оригинала составило +0.0201.
Выбор случайного леса дал 0.2771 (+0.0000 к фиксированному методу).
На всём пакете YAT изменение согласованности составило -0.0037.
Значения Δ даны в абсолютных единицах F1. Строки YAT random входят в YAT full.

| Выборка    | Метод   |   Страниц |   P@50 |   R@50 |   F1@50 |   F1@75 |   ΔF1@50 |   мс/стр. |
|:-----------|:--------|----------:|-------:|-------:|--------:|--------:|---------:|----------:|
| Peter test | Oracle  |        48 | 0.2241 | 0.5185 |  0.3130 |  0.0876 |   0.0560 |  112.4300 |
| Peter test | P00     |        48 | 0.1781 | 0.4614 |  0.2570 |  0.0756 |   0.0000 |   59.7200 |
| Peter test | P01     |        48 | 0.1301 | 0.3380 |  0.1879 |  0.0515 |  -0.0691 |   83.3000 |
| Peter test | P02     |        48 | 0.1556 | 0.2886 |  0.2022 |  0.0465 |  -0.0548 |  141.4900 |
| Peter test | P03     |        48 | 0.0374 | 0.0648 |  0.0474 |  0.0102 |  -0.2096 |   88.9000 |
| Peter test | P04     |        48 | 0.0146 | 0.0154 |  0.0150 |  0.0015 |  -0.2420 |  175.9500 |
| Peter test | P05     |        48 | 0.1674 | 0.4383 |  0.2422 |  0.0716 |  -0.0148 |   75.8200 |
| Peter test | P06     |        48 | 0.1943 | 0.4830 |  0.2771 |  0.0868 |   0.0201 |  125.8600 |
| Peter test | P07     |        48 | 0.1669 | 0.4367 |  0.2415 |  0.0700 |  -0.0155 |  106.4500 |
| Peter test | P08     |        48 | 0.1512 | 0.2901 |  0.1988 |  0.0455 |  -0.0581 |  139.4200 |
| Peter test | P08b    |        48 | 0.1523 | 0.2855 |  0.1986 |  0.0440 |  -0.0584 |  182.3100 |
| Peter test | P09     |        48 | 0.1943 | 0.4830 |  0.2771 |  0.0868 |   0.0201 |  126.1200 |
| Peter test | Rule    |        48 | 0.1635 | 0.3981 |  0.2318 |  0.0647 |  -0.0252 |   80.7000 |
| YAT random | Fixed   |       300 | 0.2184 | 0.2717 |  0.2422 |  0.0914 |  -0.0059 |   65.4600 |
| YAT random | Oracle  |       300 | 0.2866 | 0.3526 |  0.3162 |  0.1156 |   0.0681 |   63.6300 |
| YAT random | P00     |       300 | 0.2264 | 0.2743 |  0.2481 |  0.0903 |   0.0000 |   55.6900 |
| YAT random | P02     |       300 | 0.2204 | 0.2302 |  0.2252 |  0.0752 |  -0.0229 |   65.9600 |
| YAT random | P09     |       300 | 0.2184 | 0.2717 |  0.2422 |  0.0914 |  -0.0059 |   65.5100 |
| YAT random | Rule    |       300 | 0.2259 | 0.2473 |  0.2361 |  0.0841 |  -0.0120 |   59.8200 |
| YAT full   | P00     |      5000 | 0.2351 | 0.2829 |  0.2568 |  0.0966 |   0.0000 |   56.6800 |
| YAT full   | P06     |      5000 | 0.2292 | 0.2827 |  0.2531 |  0.1019 |  -0.0037 |   65.4900 |
| YAT full   | P09     |      5000 | 0.2292 | 0.2827 |  0.2531 |  0.1019 |  -0.0037 |   65.5100 |
