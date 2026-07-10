"""Validates the scanner's 3-tier classification and the real hipify-perl
wrapper against the bundled sample CUDA project. No mocks for these two -
they're pure static analysis / subprocess wrapping, so testing them for
real is cheap and meaningful (unlike model calls, which are mocked in
test_app_routes.py).
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import scanner  # noqa: E402
import hipify_wrapper  # noqa: E402

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repos" / "toy_cuda_project"


def test_scan_finds_expected_categories():
    findings = scanner.scan_repo(str(SAMPLE_REPO))
    categories = {f.category for f in findings}
    assert "runtime_api" in categories
    assert "kernel" in categories
    assert "library" in categories
    assert "python_framework" in categories
    assert "build_system" in categories
    print(f"found {len(findings)} findings across {len(categories)} categories")


def test_fix_type_classification_is_not_naive_binary():
    findings = scanner.scan_repo(str(SAMPLE_REPO))
    fix_types = {f.fix_type for f in findings}
    assert fix_types == {"auto", "install_only", "manual"}, (
        "expected all three tiers present in the sample repo, got: " + str(fix_types)
    )
    # PyTorch .cuda() calls must be install_only, never manual - this is
    # the exact bug that was caught and fixed during development.
    torch_findings = [f for f in findings if "train.py" in f.file]
    assert torch_findings, "expected findings in train.py"
    assert all(f.fix_type == "install_only" for f in torch_findings), (
        "PyTorch .cuda()/torch.cuda findings must be classified install_only, not manual"
    )
    print("PyTorch findings correctly classified as install_only, not manual")


def test_summarize_counts_match_findings():
    findings = scanner.scan_repo(str(SAMPLE_REPO))
    summary = scanner.summarize(findings)
    assert summary["total"] == len(findings)
    assert (
        summary["auto_fixable"] + summary["install_only"] + summary["needs_manual_review"]
        == summary["total"]
    )
    print("summary:", summary)


def test_hipify_actually_converts_real_cuda_file():
    cuda_file = SAMPLE_REPO / "src" / "matmul.cu"
    result = hipify_wrapper.hipify_file(str(cuda_file))
    assert result["changed"], "expected hipify-perl to convert cudaMalloc/cudaMemcpy/etc."
    assert "hipMalloc" in result["converted"]
    assert "hipMemcpy" in result["converted"]
    assert "cudaMalloc" not in result["converted"]
    assert result["converted_count"] > 0
    print(f"hipify converted {result['converted_count']} references, "
          f"{result['warning_count']} warnings")


if __name__ == "__main__":
    test_scan_finds_expected_categories()
    test_fix_type_classification_is_not_naive_binary()
    test_summarize_counts_match_findings()
    test_hipify_actually_converts_real_cuda_file()
    print("\nAll tests passed.")
