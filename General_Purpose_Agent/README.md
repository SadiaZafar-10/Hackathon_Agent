# Track 1 — General-Purpose AI Agent

A router that answers all 8 task categories using a local model first, and
only escalates to Fireworks when the local answer fails a cheap validity
check. Local inference is free toward the score; Fireworks calls are the
only thing that counts against token efficiency.

## How it works

1. `app/classify.py` infers a category from the prompt text (no category
   field is given in the input) using lexical cues from each category's
   definition — no model call, zero cost.
2. `app/prompts.py` builds a category-specific prompt. Local prompts may ask
   for step-by-step reasoning (free); Fireworks prompts are short and ask
   for the final answer directly (costly).
3. `app/local_model.py` calls a local Ollama server running
   `qwen2.5-coder:3b` (baked into the image at build time).
4. `app/validators.py` runs a cheap check on the local answer (refusal
   detection, expected shape/format, presence of a number for math, etc).
   Math additionally gets a free second local sample compared against the
   first (self-consistency) before being trusted.
5. Only if validation fails does `app/fireworks_client.py` get called,
   using the first working model from `ALLOWED_MODELS` (read from the env
   at runtime — never hardcoded).
6. `app/main.py` writes `/output/results.json` as a list of
   `{"task_id", "answer"}` objects, always producing a best-effort answer
   for every task even if something along the way throws.

## Build & run with Docker

```bash
docker buildx build --platform linux/amd64 -t track1-agent .

docker run --rm \
  -e FIREWORKS_API_KEY=... \
  -e FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1 \
  -e ALLOWED_MODELS=accounts/fireworks/models/some-model-id \
  -v "$(pwd)/sample_input:/input" \
  -v "$(pwd)/output:/output" \
  track1-agent
```

Expects the harness to mount the tasks file at `/input/tasks.json` (also
checks `TASKS_INPUT_PATH`, `/input/input.json`, `/data/tasks.json`,
`/data/input.json` as fallbacks, and falls back to the bundled
`sample_input/tasks.json` for local dev if none of those exist).

Check `output/results.json` after the run.

## Testing without Docker

No Docker/Ollama available? `tests/test_mock_run.py` monkey-patches the
local model and Fireworks calls to validate classification, routing, the
escalation decision, and the final output schema:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python tests/test_mock_run.py
```

This does **not** validate the real model's answer quality or the Docker
build — only the routing/orchestration logic. Before submitting, build the
real image and run it end-to-end at least once to confirm:
- the image builds and stays under 10GB compressed (`docker images`)
- Ollama starts and the model responds inside the 4GB/2vCPU grading
  constraints
- `/output/results.json` is written and schema-valid

## Swapping the local model

Change `LOCAL_MODEL_NAME` (Dockerfile `ENV` and the `ollama pull` line) to
any Ollama-library tag that fits the RAM budget — a 2–3B 4-bit model is
the safe range for the 4GB grading environment.

## Environment variables

| Var | Source | Purpose |
|---|---|---|
| `FIREWORKS_API_KEY` | harness | Fireworks auth |
| `FIREWORKS_BASE_URL` | harness | Fireworks base URL, all calls route through this |
| `ALLOWED_MODELS` | harness | comma-separated permitted model IDs |
| `TASKS_INPUT_PATH` | optional override | explicit path to the tasks file |
| `RESULTS_OUTPUT_PATH` | optional override | defaults to `/output/results.json` |
| `LOCAL_MODEL_NAME` | optional override | defaults to `qwen2.5-coder:3b` |
