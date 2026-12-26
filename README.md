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

`src/` — обработка, признаки, детектор и оценка; `scripts/` — команды; `tests/` — тесты; `data/manifests/` и `data/splits/` — перечни страниц; `results/` — сводки и графики. [Отчёт PDF](report/report.pdf) · [DOCX](report/report.docx) · [Презентация](report/defense.pptx) · [Инструкция по оформлению](REPORT.md) · [Статистика](results/datasets_statistics.csv) · [Все метрики](results/metrics.csv) · [Ошибки](results/error_analysis.csv).

Локальные примеры и контактные листы создаёт `python -m scripts.analyze_errors`. Ограничения прав на исходные сканы учтены исключением каталога `examples/` из Git. [Описание рисунков](FIGURES.md).

![Контроль на рукописях Digital Peter](results/figures/scores_Peter_test.png)

### Почему выбор селектора оказался постоянным

На тесте Peter лес предсказал преимущество P06 на всех 48 страницах. Из 144 обучающих страниц на 142 выбрана та же обработка. Модель слабо различает индивидуальные отклонения от среднего эффекта. На YAT 3 215 страниц выходят за диапазон train хотя бы по одному из 11 признаков; в том числе 1 301 — по ширине. Это ограничивает перенос, но не объясняет само по себе одинаковые решения на Peter. Воспроизведение: `python -m scripts.selector_diagnostics`. [Диапазоны признаков](results/selector_diagnostics.csv).

### Публикация

В поставке оставлены пустые персональные поля. Перед публичным размещением убедитесь, что в `report/team.yaml` и в документах по-прежнему нет приватных данных. Для нового репозитория после установки GitHub CLI:

```bash
gh auth login
gh auth status
gh repo create russian-ocr-preprocessing-analysis --public --source=. --remote=origin --push
```
