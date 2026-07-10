# ROCm Ready — Slide Deck Outline

*Content draft for you to turn into an actual slide deck (PDF) — a slide per `##` heading below is a reasonable split. Swap in real screenshots from the running app where noted.*

---
## 1. Title
**ROCm Ready**
An AI agent that finds CUDA-locked code and helps port it to run on AMD GPUs.

[Your name / team] · Track 3: Unicorn (Open Innovation) · [Hackathon name]

---
## 2. The problem
- A huge amount of existing AI/HPC code is written assuming NVIDIA/CUDA.
- That's a real adoption barrier for AMD hardware — even when AMD GPUs are cheaper, faster, or more available, porting effort holds teams back.
- Existing tools either do nothing (generic chatbots guessing at CUDA code) or are low-level command-line utilities most developers never discover (`hipify-perl`/`hipify-clang`).
- Gap: no accessible, end-to-end tool that scans a *real repo*, explains *what actually needs work*, and proves the fix.

---
## 3. What ROCm Ready does
1. Point it at any public GitHub repo.
2. It scans for CUDA-specific code (kernels, runtime API, cuBLAS/cuDNN, build scripts, PyTorch/TensorFlow GPU code).
3. It runs AMD's own `hipify-perl` tool to mechanically convert what's convertible — real diffs, not a guess.
4. It classifies every finding into **Auto / Install-only / Manual** — so you're never told "do more work" when the honest answer is "just install a different pip wheel."
5. A local LLM narrates it all into a plain-language report.

*(Screenshot: the report page for a real repo, showing the stat grid and one hipify diff.)*

---
## 4. Why this is genuinely an AMD-compute project, not compute bolted on
- The local LLM (Ollama) runs its own inference **on the AMD GPU via ROCm** during the demo.
- The tool's entire *purpose* is helping software run on AMD hardware.
- Both of those things are true at once — this isn't "we called an AMD API once to qualify."

*(Screenshot: `/api/system-info` showing `rocm_available: true` and the real GPU name.)*

---
## 5. The three-tier classification (the technical differentiator)
| Tier | Example | What actually needs to happen |
|---|---|---|
| **Auto** | `cudaMalloc`, `__global__` kernels, cuBLAS calls | hipify translates it mechanically |
| **Install-only** | `torch.cuda`, `.cuda()` | Same code already works — just install the ROCm-built wheel |
| **Manual** | cuDNN → MIOpen, CMake `find_package(CUDA)` | Different API/build shape — a human has to do this |

Getting this distinction right is what separates a useful report from a naive grep for the word "cuda."

---
## 6. Architecture
*(Insert the architecture diagram from README.md: GitHub URL → scanner → hipify_wrapper → explainer (Ollama) → Flask UI, with the AMD GPU badge)*

- Real static analysis (not an LLM guessing at code)
- Real AMD tooling (hipify-perl, vendored with attribution)
- LLM only narrates — it never invents findings

---
## 7. Live demo
*(Switch to live app / recorded demo here — see docs/demo_script.md)*

---
## 8. What's next
- `hipify-clang` support for deeper, AST-based analysis on complex codebases
- Auto-generate a pull request with the hipified changes instead of a report
- Benchmark comparison: run the ported code and show real performance numbers on AMD hardware
- Support private repos / local zip upload for enterprises that can't share code publicly

---
## 9. Thank you / links
- GitHub: [your repo URL]
- Live demo: [your hosted URL]
- Built for [hackathon name], Track 3
