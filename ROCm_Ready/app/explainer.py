"""Turns raw scanner + hipify output into a human-readable porting report
using a local LLM. The mechanical facts (what changed, what needs manual
review) come from real tools (the scanner, hipify-perl) - the LLM's job is
narrating and prioritizing those facts for a developer, and flagging
manual-review items in plain language, not inventing findings of its own.
"""
import json

import local_model

SYSTEM_PROMPT = (
    "You are a senior engineer specializing in porting CUDA codebases to "
    "run on AMD GPUs via ROCm/HIP. You are given factual scan results and "
    "hipify conversion output for a real codebase. Write a concise, "
    "practical porting report for a developer. Only use the facts given - "
    "never invent files, functions, or findings that aren't in the data. "
    "Be direct about what's risky vs. safe to auto-apply."
)


def build_prompt(repo_name: str, scan_summary: dict, hipify_results: list, findings_sample: list) -> str:
    manual_review_items = [
        f"- {f.file}:{f.line} ({f.category}) - {f.porting_note}"
        for f in findings_sample if f.fix_type == "manual"
    ][:15]
    install_only_items = [
        f"- {f.file}:{f.line} ({f.category}) - {f.porting_note}"
        for f in findings_sample if f.fix_type == "install_only"
    ][:15]
    auto_items = [
        f"- {f.file}:{f.line} ({f.category}) - {f.porting_note}"
        for f in findings_sample if f.fix_type == "auto"
    ][:15]

    hipify_summary = []
    for r in hipify_results:
        if r["changed"]:
            hipify_summary.append(
                f"- {r['file']}: {r['converted_count']} references converted, "
                f"{r['warning_count']} warnings"
            )

    return (
        f"Repository: {repo_name}\n\n"
        f"Scan summary: {json.dumps(scan_summary)}\n\n"
        f"Findings hipify can auto-convert (C/C++/CUDA source):\n" + ("\n".join(auto_items) or "(none)") + "\n\n"
        f"Findings that are install-time only - same Python code already works, "
        f"just needs a ROCm-built package instead of code changes:\n"
        + ("\n".join(install_only_items) or "(none)") + "\n\n"
        f"Findings that need real MANUAL porting work (no mechanical fix exists):\n"
        + ("\n".join(manual_review_items) or "(none)") + "\n\n"
        f"hipify-perl run results:\n" + ("\n".join(hipify_summary) or "(no C/C++/CUDA files processed)") + "\n\n"
        "Write a porting report with these sections:\n"
        "1. Overall readiness verdict (one line: e.g. 'mostly automatic', "
        "'moderate manual effort', 'significant rework needed'). Do NOT count "
        "install-time-only items as manual effort in this verdict.\n"
        "2. What hipify can handle automatically\n"
        "3. What's just an install-time change (no code edits needed)\n"
        "4. What needs real manual developer attention, and why\n"
        "5. Recommended next steps, in order\n"
        "Keep it under 320 words. Be specific, reference actual files/counts given above."
    )


def explain(repo_name: str, scan_summary: dict, hipify_results: list, findings: list) -> str:
    prompt = build_prompt(repo_name, scan_summary, hipify_results, findings)
    return local_model.generate(prompt, system=SYSTEM_PROMPT, max_tokens=700, temperature=0.2)
