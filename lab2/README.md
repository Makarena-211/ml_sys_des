# Лабораторная 2: batch и streaming агрегации

Проект считает число уникальных просмотров товара за последние 10 минут двумя способами: batch-reference на pandas и stateful streaming-агрегатором с event-time watermark.

```text
источники событий v1/v2 → event-time quality/normalization → [batch reference | streaming state]
                                                               ↓
                                                       аналитика / online dashboard
                                                               ↑
                                               feedback: метрики late/duplicate/state
```

В этой лабораторной реализованы нормализация события, batch reference, streaming state и метрики. Источники и downstream-потребители имитируются JSONL-файлом и stdout/`reports/metrics.json`. Streaming state — authoritative state для online-ветки; batch output — эталонная сверка. Синхронная обработка одного события находится на critical path, checkpoint — persistent state, а показатели качества потока образуют feedback loop.

## Запуск

Из каталога `lab2`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
window-aggregation data/events.jsonl --calculation-time 2026-01-01T12:00:00Z
pytest -q
ruff check .
ruff format --check .
python -m window_aggregation.benchmark
```

Тестовый пример содержит три уникальных события одного товара в пределах окна и повтор `view-2`. Batch и streaming должны дать три просмотра. Результаты benchmark записываются в `reports/metrics.json`.

## Контракт и временная политика

Событие содержит `event_id`, `product_id`, `event_time` и `event_type=view`; необязателен `arrival_time`. Временные поля должны быть ISO 8601 с часовым поясом. Окно — `[calculation_time - 600 секунд, calculation_time]`, обе границы включены. Batch удаляет повторы по `event_id` до группировки.

Watermark в streaming равен `max_seen_event_time - allowed_lateness`. В проекте `allowed_lateness=60` секунд. Событие с `event_time < watermark` отклоняется с `LateEventError`; событие ровно на watermark принимается. Это policy `drop-late`, выбранная для детерминированного online-счётчика. Допущенные события добавляются только после проверки, поэтому ошибка не повреждает state.

State хранит уникальные события от `watermark - window` и старше не хранит. Очистка выполняется на первых событиях и затем каждые 100 принятых событий, чтобы не сканировать весь state на каждом событии; к следующему checkpoint state полностью очищается по текущему watermark. IDs дедупликации очищаются с тем же горизонтом; значит, повтор, пришедший после полного истечения retention, считается новой записью. Checkpoint содержит конфигурацию, watermark, события, IDs и метрики; restore отклоняет несовместимую конфигурацию.

## Design note

Baseline — прямой pandas `drop_duplicates` + `groupby` для batch и словарь событий для streaming. Отвергнут вариант с пересчётом pandas-таблицы на каждое событие: он усложняет critical path и не даёт bounded state. В benchmark baseline stream обрабатывает 20 000 событий без внешней сети; warm-up — один прогон, измерений — пять, p50/p95/p99 сохраняются с единицами.

Гипотеза эксперимента: stateful streaming должен сохранять низкую стоимость обработки одного события, а pandas остаётся authoritative reference для периодической сверки. Guardrail — одинаковые counts и p99 ниже 500 ms на фиксированном наборе. Решение `accept` выдаётся только при выполнении guardrail.

Failure paths покрыты тестами: пустой вход, поврежденный JSON, duplicate event, late event, timeout publisher, несовместимый checkpoint и частично невалидное событие без изменения state. Исключения не скрываются; счётчики `late_rejected`, `duplicates`, `accepted`, `evicted` доступны в metrics.

При росте входа в 10 раз основными ограничениями станут Python/Pandas CPU и объём state. Production-шаг: вынести state в durable keyed store, добавить атомарные checkpoint-и, replayable log и алертинг по доле late/duplicate событий. Rollback выполняется восстановлением последнего совместимого checkpoint и повтором событий из входного лога.