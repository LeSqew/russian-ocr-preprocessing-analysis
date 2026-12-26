Windows, uv, Git, NVIDIA. Пользователь добавил Стандарт.doc в родительскую папку: при чтении в Word подтверждён СТО 7.5–06–2026 для инструкций. Для учебного отчёта применяем учебный стандарт. Данные команды отсутствуют.

Окружение .venv готово. Тесты ядра 4/4; пилот на 20 YAT завершён. Конфигурация configs/experiment.yaml. Продолжение командой .venv\Scripts\python scripts/run_pipeline.py --resume после интеграции. Не публиковать examples/.

Чистое окружение .repro проверено через uv pip check. В нём воспроизводим исследование (PyMuPDF 1.26.7 без конфликта провайдеров ONNX). Все четыре внешних набора загружены: 600/600 декодированы, полные сводки в results/datasets_statistics.csv. Интеграционная проверка tests/test_external.py после добавления School: 5/5. Запущена серия Peter.

Пакет 1 YAT получен и проверен: 5000 пар из 667 дел. Серия Peter завершена, на validation выбран P06. Проведён запуск pytest с данными: 29 passed, 1 skipped (итоговые ID до полного прохода). Подготовлен scripts/audit.py для сверки перед публикацией.

Все признаки YAT рассчитаны (217,02 с); искажения на 20 контрольных Peter и smoke-test на 10 страницах выполнены. Возобновление: `.repro\Scripts\python -X utf8 -m scripts.run_experiments --dataset YAT`, `-m scripts.train`, `scripts/run_pipeline.py --stage predict`, затем `--stage evaluate`, `--stage report`. Учёт адаптивного метода в полном проходе использует уже вычисленные детекции.
