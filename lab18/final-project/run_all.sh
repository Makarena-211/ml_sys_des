#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_bin=".venv/bin/python"
if [[ ! -x "$python_bin" ]]; then echo "Run: uv sync --extra test" >&2; exit 1; fi
"$python_bin" data/generate.py
"$python_bin" -m src.train
"$python_bin" -m src.monitor
"$python_bin" -m src.replay
"$python_bin" -m src.optimize
"$python_bin" -m src.retrain
"$python_bin" tests/run_checks.py

"$python_bin" -m src.service > /tmp/lab18-service.log 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 50); do
  if curl -fsS http://127.0.0.1:8080/ >/dev/null 2>&1; then break; fi
  if curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/predict | grep -q '501'; then break; fi
  sleep 0.2
done
"$python_bin" -m src.benchmark
