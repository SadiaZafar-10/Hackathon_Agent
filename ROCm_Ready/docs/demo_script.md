# ROCm Ready — Demo Video Script

*Target length: 2-3 minutes. Record your screen with narration. Adjust wording to your own voice — this is a scaffold, not a script to read verbatim.*

---

**[0:00-0:15] Hook / problem**

> "A huge amount of AI and HPC code out there is locked to NVIDIA's CUDA. Even when AMD hardware is cheaper or more available, that lock-in is a real barrier. So I built ROCm Ready — an AI agent that finds CUDA code in any repo and helps port it to run on AMD GPUs via ROCm."

*(Show the landing page, point out the AMD GPU badge at the top.)*

---

**[0:15-0:30] Show the AMD GPU is real**

> "Before anything else — this is genuinely running on AMD hardware. Here's the live GPU detection."

*(Hit `/api/system-info` or point at the green "AMD GPU detected" badge. Show the GPU name.)*

---

**[0:30-1:00] Run the analysis**

> "Let's point it at a real CUDA project." *(Paste a GitHub URL, or select the bundled sample.)* "It's scanning for CUDA kernels, runtime API calls, cuBLAS usage, build scripts..."

*(Click Analyze, let it load.)*

---

**[1:00-1:45] Walk through the report**

> "Here's the report. Notice it's not just 'found the word cuda' — it splits findings into three tiers."

- Point at **Auto** stat: "These get mechanically converted by AMD's own hipify tool."
- Point at **Install-only**: "This is the part most tools get wrong — PyTorch's `.cuda()` calls already work on ROCm, you just need the ROCm-built wheel. Calling that 'manual work' would be misleading."
- Point at **Manual**: "This is genuinely different — cuDNN and MIOpen have different API shapes, so this needs a person."

*(Scroll to a real hipify diff — show `cudaMalloc` → `hipMalloc` etc. in red/green.)*

> "That's a real diff from AMD's actual hipify-perl tool, not a guess."

*(Scroll to the narrative report.)*

> "And this summary was written by a local LLM — running inference on the same AMD GPU — that only narrates the facts the scanner already found. It doesn't invent anything."

---

**[1:45-2:15] Why this matters**

> "This solves a real adoption problem for AMD: making it easy to find out how much work porting actually is, instead of guessing. And it's a genuine double use of AMD compute — the tool's whole purpose is helping code run on AMD hardware, and it also runs its own AI on that same hardware to do it."

---

**[2:15-2:30] Close**

> "Repo's on GitHub, live demo link is in the description. Thanks for watching."

*(Show final screen: GitHub URL + live demo URL on screen.)*

---

## Recording checklist
- [ ] Confirm `/api/system-info` shows `rocm_available: true` on the actual AMD instance before recording
- [ ] Have 2-3 real GitHub repo URLs ready as backups in case one is slow to clone live
- [ ] Test the full flow once, end-to-end, immediately before recording (fresh container, cold start)
- [ ] Keep the terminal/browser zoomed in enough to read on a phone screen
