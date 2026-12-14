# Лабораторная 3: point-in-time датасет с отложенными метками

Проект строит обучающий набор для маркетплейса так, чтобы строка использовала только данные, доступные на момент прогноза. Реализованы признаки, зрелые метки, временное разбиение, аудит `suspicious_dataset.csv` и сравнение трёх вариантов обучения.

## Запуск

```sh
cd point-in-time
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
python -m src.run_experiment
ruff check src tests
ruff format --check src
```

## Правила point-in-time

Для пары `(user_id, prediction_time)` признаки используют только события с `event_time < prediction_time` и `ingested_at <= prediction_time`. Окно 7 или 30 дней имеет исключённую нижнюю границу и исключает сам момент прогноза. Пользователь без истории остаётся со счётчиками 0 и `NaN` в `days_since_last_order`.

Метка равна 1, если заказ находится в `(prediction_time, prediction_time + 7 дней]`. Она неизвестна, пока не выполнено `prediction_time + 7 дней + 1 день <= snapshot_time`. Неизвестные labels имеют pandas `Int64` со значением `pd.NA`; `build_dataset` исключает такие строки. Заказы, поступившие после `snapshot_time`, не используются.

## Временное разбиение

Обучение содержит прогнозы раньше `train_end`, валидация — прогнозы в `[valid_start, valid_end)`. Между `train_end` и `valid_start` требуется зазор минимум 8 дней: семь дней горизонта плюс один день задержки доставки labels. При нарушении условия или пустом интервале выбрасывается `ValueError`.

## Аудит подозрительного набора

`leakage_audit` заново строит признаки и labels из `events.csv` и возвращает расхождения в формате `user_id`, `prediction_time`, `column`, `expected`, `actual`. В `suspicious_dataset.csv` намеренно присутствуют ошибки в `views_7d`, `orders_30d` и `label`, включая labels для незрелых окон. Такие ошибки могут использовать будущее или неверно доступную информацию и завышать offline ROC AUC, поэтому правильный набор нужно сравнивать с ошибочным на общих моментах прогноза.

## Сравнение моделей

```sh
python -m src.run_experiment
```

Скрипт обучает `HistGradientBoostingClassifier` с `max_iter=100`, `learning_rate=0.08`, `random_state=42` в трёх сценариях: правильный набор с временным разбиением, правильный набор со случайным разбиением и suspicious-набор со случайным разбиением. Для двух последних сценариев используются общие `(user_id, prediction_time)`. Значения ROC AUC и параметры записываются в `reports/metrics.json`, расхождения аудита — в `reports/leakage_audit.csv`.

## Ограничения и следующий шаг

Алгоритм рассчитан на учебные CSV и перебирает prediction points, поэтому на большом потоке станет узким местом CPU и повторное сканирование истории. Следующий production-шаг — point-in-time lookup в feature store с версионированием, контролем ingestion lag и автоматическим аудитом. ZIP не должен содержать `.venv`, кеши или преподавательский эталон; ориентир размера — 10 МБ.
