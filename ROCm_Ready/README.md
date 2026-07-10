# ROCm Ready

**An AI agent that finds CUDA-locked code and helps port it to run on AMD GPUs.**

Point it at a public GitHub repo (or a pasted snippet). It:

1. **Scans** for CUDA-specific code — kernels, runtime API calls (`cudaMalloc`, `cudaMemcpy`...), cuBLAS/cuDNN/cuRAND usage, CMake/Makefile CUDA build rules, and PyTorch/TensorFlow GPU code.
2. **Converts** what it mechanically can using AMD's own official `hipify-perl` tool (vendored in `vendor/hipify/`, fetched directly from [github.com/ROCm/HIPIFY](https://github.com/ROCm/HIPIFY), MIT licensed) — real diffs from AMD's real tool, not a reimplementation.
3. **Classifies every finding into three tiers**, not a naive binary:
   - **Auto** — hipify handles it mechanically (CUDA C/C++ kernels, runtime API, cuBLAS/cuRAND/cuFFT)
   - **Install-only** — PyTorch/TensorFlow code is already source-compatible with ROCm; `.cuda()` calls work unchanged against a ROCm-built wheel, so this is a pip-install change, not a code change
   - **Manual** — genuinely needs a human (e.g. cuDNN → MIOpen is a different API shape, not a mechanical translation)
4. **Narrates the results** with a local LLM (Ollama, `qwen2.5-coder:3b`) into a plain-language porting report — the LLM only narrates facts the scanner/hipify already produced, it doesn't invent findings.

## Why this is a genuine fit for "AMD compute resources"

The tool's entire purpose is helping software run on AMD hardware, and it also *uses* AMD hardware to do the work:
- The local LLM (Ollama) runs with the ROCm backend on real AMD GPU hardware during deployment
- The vendored `hipify-perl` tool is AMD's own official CUDA→HIP converter

This isn't AMD compute bolted onto an unrelated app — it's the point of the app.

## Architecture

```
GitHub URL / sample repo
        │
        ▼
  scanner.py ──────────► static findings (auto / install-only / manual)
        │
        ▼
  hipify_wrapper.py ───► real hipify-perl conversion + diff
        │
        ▼
  explainer.py (Ollama) ► plain-language porting report
        │
        ▼
  Flask web UI (app.py) ► report page + live AMD GPU detection badge
```

## Running it

### Quick local test (CPU dev mode, works anywhere)

```bash
docker buildx build --platform linux/amd64 -t rocm-ready .
docker run --rm -p 8080:8080 rocm-ready
# open http://localhost:8080
```

### Real AMD GPU deployment

```bash
docker buildx build --platform linux/amd64 -f Dockerfile.rocm -t rocm-ready:rocm --push .

# On the AMD host:
docker run -d \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -p 8080:8080 \
  rocm-ready:rocm
```

The `--device`/`--group-add` flags give the container access to the host's AMD GPU driver (the kernel driver stays on the host; only the ROCm userspace libraries are in the image). After starting, confirm real GPU usage via:
```bash
curl http://localhost:8080/api/system-info
# should show "rocm_available": true and a real gpu_name
```

**Status note:** `Dockerfile.rocm` was built and reasoned through without access to real AMD hardware (see project history) — verify the `ollama/ollama:rocm` base image tag is current on Docker Hub, and confirm the system-info check above before the live demo/recording.

## Submission materials

- **Slide deck**: `docs/slide_deck.html` — open it in a browser and use Print → Save as PDF (each slide is one page). `docs/slide_deck_outline.md` has the same content as editable plain text if you want to rework it.
- **Demo video script**: `docs/demo_script.md` — a scaffold with timing, talking points, and a recording checklist.

## Project layout

```
app/
  app.py             Flask entrypoint, routes, orchestration
  scanner.py         Static CUDA-usage scanner (3-tier classification)
  hipify_wrapper.py  Wraps AMD's real hipify-perl tool
  explainer.py       Builds the LLM prompt from real findings
  local_model.py     Ollama client
  system_info.py     Live AMD GPU/ROCm detection
  templates/         index.html, report.html
  static/            style.css
vendor/hipify/       Vendored hipify-perl + its MIT LICENSE (from AMD)
sample_repos/        Bundled toy CUDA project for reliable demoing
Dockerfile           Portable/CPU build
Dockerfile.rocm      Real AMD GPU deployment build
entrypoint.sh        Starts Ollama, waits for readiness, launches the app
```

## Testing without Docker

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama serve &                       # separate terminal, or brew services start ollama
ollama pull qwen2.5-coder:3b
.venv/bin/python app/app.py
# open http://localhost:8080
```

## Known limitations / honest scope

- The static scanner is regex-based, not a full parser — it catches the common, well-documented CUDA patterns, not every possible construct.
- `hipify-perl` (not `hipify-clang`) is used for speed/portability — it's textual/regex-based translation, so it can miss context-dependent cases a full AST-based tool would catch. This is the same tradeoff AMD's own docs describe between the two tools.
- cuDNN→MIOpen porting is flagged but not automated — there's no mechanical translation because the APIs genuinely differ in shape, not just naming.
