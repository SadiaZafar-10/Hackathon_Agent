"""ROCm Ready - web app entrypoint.

Paste a public GitHub repo URL (or pick a bundled sample), and get a
CUDA-to-ROCm porting report: real static scan findings, real hipify-perl
conversions with diffs, and an LLM-narrated summary - plus live AMD
GPU/ROCm environment detection so the "AMD compute usage" is visible, not
just claimed.
"""
import os
import shutil
import subprocess
import tempfile

from flask import Flask, render_template, request, jsonify

import scanner
import hipify_wrapper
import explainer
import local_model
import system_info

app = Flask(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_REPOS = {
    "toy_cuda_project": os.path.join(os.path.dirname(_HERE), "sample_repos", "toy_cuda_project"),
}

MAX_HIPIFY_FILES = int(os.environ.get("MAX_HIPIFY_FILES", "10"))


def clone_repo(url: str, timeout: int = 60) -> str:
    dest = tempfile.mkdtemp(prefix="rocmready_")
    result = subprocess.run(
        ["git", "clone", "--depth", "1", url, dest],
        capture_output=True, text=True, timeout=timeout,
    )
    if result.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError(f"git clone failed: {result.stderr.strip()[:500]}")
    return dest


def analyze(root: str, repo_label: str) -> dict:
    findings = scanner.scan_repo(root)
    scan_summary = scanner.summarize(findings)
    cuda_files = scanner.cuda_source_files(root)
    hipify_results = hipify_wrapper.hipify_files(cuda_files[:MAX_HIPIFY_FILES])

    try:
        report_text = explainer.explain(repo_label, scan_summary, hipify_results, findings)
    except Exception:
        report_text = (
            "(LLM narrative unavailable - local model server not reachable. "
            "Raw findings below are still complete and unaffected.)"
        )

    return {
        "repo_label": repo_label,
        "scan_summary": scan_summary,
        "findings": findings,
        "hipify_results": hipify_results,
        "report_text": report_text,
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        sample_repos=list(SAMPLE_REPOS.keys()),
        gpu_info=system_info.detect_rocm(),
    )


@app.route("/analyze", methods=["POST"])
def analyze_route():
    repo_url = request.form.get("repo_url", "").strip()
    sample_key = request.form.get("sample_repo", "").strip()
    cleanup_dir = None

    try:
        if sample_key and sample_key in SAMPLE_REPOS:
            root = SAMPLE_REPOS[sample_key]
            label = sample_key
        elif repo_url:
            root = clone_repo(repo_url)
            cleanup_dir = root
            label = repo_url
        else:
            return render_template(
                "index.html", error="Provide a GitHub URL or pick a sample repo.",
                sample_repos=list(SAMPLE_REPOS.keys()), gpu_info=system_info.detect_rocm(),
            )

        result = analyze(root, label)
        return render_template("report.html", gpu_info=system_info.detect_rocm(), **result)

    except Exception as e:
        return render_template(
            "index.html", error=f"Analysis failed: {e}",
            sample_repos=list(SAMPLE_REPOS.keys()), gpu_info=system_info.detect_rocm(),
        )
    finally:
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


@app.route("/api/system-info")
def api_system_info():
    return jsonify({
        "rocm": system_info.detect_rocm(),
        "ollama_model": system_info.detect_ollama_model(),
    })


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    local_model.wait_until_ready(timeout=30)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
