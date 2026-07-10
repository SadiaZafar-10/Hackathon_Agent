#!/bin/sh
set -e

ollama serve > /tmp/ollama.log 2>&1 &
OLLAMA_PID=$!

for i in $(seq 1 30); do
  if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

set +e
python3 /app/main.py
EXIT_CODE=$?
set -e

kill "$OLLAMA_PID" 2>/dev/null || true
exit $EXIT_CODE
