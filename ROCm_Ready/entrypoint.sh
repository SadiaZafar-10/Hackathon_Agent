#!/bin/sh
set -e

ollama serve > /tmp/ollama.log 2>&1 &

for i in $(seq 1 30); do
  if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

exec python3 /app/app.py
