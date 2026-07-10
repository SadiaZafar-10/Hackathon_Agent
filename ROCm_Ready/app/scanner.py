"""Static scanner for CUDA-specific code across a codebase.

Flags what would need attention to run on AMD GPUs via ROCm/HIP, with a
porting note per pattern - because not everything needs the same kind of
fix. Three tiers, not a binary auto/manual:

- "auto": hipify can mechanically translate the source (CUDA C/C++ kernels,
  runtime API calls, cuBLAS/cuRAND/cuFFT).
- "install_only": high-level Python framework code (PyTorch/TensorFlow)
  that is source-compatible already - the same .cuda() calls work
  unchanged against a ROCm-built wheel. No code change needed, just a
  different pip install. Calling this "manual work" would overstate the
  porting effort.
- "manual": genuinely needs a human to port (e.g. cuDNN -> MIOpen is a
  different API shape, not a mechanical translation).
"""
import os
import re
from dataclasses import dataclass

IGNORE_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist", ".mypy_cache"}


@dataclass
class Finding:
    file: str
    line: int
    category: str
    snippet: str
    porting_note: str
    fix_type: str  # "auto" | "install_only" | "manual"


# (regex, category, fix_type, porting_note)
_CPP_PATTERNS = [
    (r"#include\s*<cuda_runtime\.h>", "runtime_api", "auto",
     "Direct source translation via hipify (cuda_runtime.h -> hip/hip_runtime.h)."),
    (r"#include\s*<cuda\.h>", "runtime_api", "auto",
     "Direct source translation via hipify."),
    (r"#include\s*<cublas_v2?\.h>", "library", "auto",
     "cuBLAS -> hipBLAS/rocBLAS. Mechanical translation, API is close to 1:1."),
    (r"#include\s*<cudnn\.h>", "library", "manual",
     "cuDNN -> MIOpen. Different API shape, not a mechanical hipify translation - needs manual porting."),
    (r"#include\s*<curand\.h>", "library", "auto",
     "cuRAND -> hipRAND/rocRAND. Mechanical translation."),
    (r"#include\s*<cufft\.h>", "library", "auto",
     "cuFFT -> hipFFT/rocFFT. Mechanical translation."),
    (r"\bcudaMalloc\w*\s*\(", "runtime_api", "auto", "Direct hipify translation to hipMalloc*."),
    (r"\bcudaMemcpy\w*\s*\(", "runtime_api", "auto", "Direct hipify translation to hipMemcpy*."),
    (r"\bcudaFree\s*\(", "runtime_api", "auto", "Direct hipify translation to hipFree."),
    (r"\bcudaDeviceSynchronize\s*\(", "runtime_api", "auto", "Direct hipify translation to hipDeviceSynchronize."),
    (r"\bcudaGetDeviceCount\s*\(", "runtime_api", "auto", "Direct hipify translation to hipGetDeviceCount."),
    (r"\bcudaSetDevice\s*\(", "runtime_api", "auto", "Direct hipify translation to hipSetDevice."),
    (r"\bcudaStreamCreate\w*\s*\(", "runtime_api", "auto", "Direct hipify translation to hipStreamCreate*."),
    (r"__global__\s+", "kernel", "auto", "HIP uses the same __global__ kernel qualifier - no change needed."),
    (r"__device__\s+", "kernel", "auto", "HIP uses the same __device__ qualifier - no change needed."),
    (r"__shared__\s+", "kernel", "auto", "HIP uses the same __shared__ qualifier - no change needed."),
    (r"<<<[^<>]*>>>", "kernel", "auto", "HIP supports the same <<<>>> launch syntax - usually needs no change."),
    (r"\bcublas[A-Z]\w*\s*\(", "library", "auto", "cuBLAS call -> hipBLAS equivalent, mechanical translation."),
    (r"\bcudnn[A-Z]\w*\s*\(", "library", "manual", "cuDNN call -> MIOpen has a different API; needs manual porting."),
    (r"\bcurand[A-Z]\w*\s*\(", "library", "auto", "cuRAND call -> hipRAND equivalent, mechanical translation."),
]

_PYTHON_PATTERNS = [
    (r"torch\.cuda\b", "python_framework", "install_only",
     "PyTorch's torch.cuda namespace is source-compatible with ROCm builds - "
     "install the ROCm wheel (pip install torch --index-url .../rocm) instead of changing code."),
    (r"\.cuda\(\)", "python_framework", "install_only",
     "Same .cuda() call works against a ROCm-built PyTorch - this is an install-time fix, not a code fix."),
    (r"device\s*=\s*['\"]cuda['\"]", "python_framework", "install_only",
     "Works unchanged with ROCm PyTorch - the string 'cuda' is the generic accelerator device name even on ROCm."),
    (r"torch\.backends\.cudnn", "python_framework", "install_only",
     "torch.backends.cudnn is aliased to MIOpen under ROCm builds - usually no code change needed."),
    (r"import\s+cupy\b", "python_framework", "manual",
     "Use the cupy ROCm build (or check current CuPy ROCm support status) - same import, different wheel."),
    (r"from\s+numba\s+import\s+cuda\b", "python_framework", "manual",
     "Check current numba ROCm/HIP backend support - historically less mature than the CUDA backend."),
    (r"import\s+pycuda\b", "python_framework", "manual",
     "PyCUDA has no direct ROCm equivalent - consider migrating to HIP Python bindings instead."),
    (r"tf\.device\(\s*['\"]\/GPU", "python_framework", "install_only",
     "Same device string works with tensorflow-rocm - install-time fix, not a code change."),
]

_BUILD_PATTERNS = [
    (r"find_package\(\s*CUDA", "build_system", "manual",
     "CMake: switch to find_package(HIP) and enable_language(HIP), or use hipcc as the compiler."),
    (r"enable_language\(\s*CUDA", "build_system", "manual",
     "CMake: use enable_language(HIP) instead."),
    (r"CUDA_ADD_EXECUTABLE", "build_system", "manual", "CMake CUDA macro - use the HIP equivalent build setup."),
    (r"\bnvcc\b", "build_system", "manual", "Build script invokes nvcc directly - switch to hipcc."),
    (r"CUDAExtension", "build_system", "manual",
     "PyTorch C++ extension uses CUDAExtension - torch.utils.cpp_extension also supports HIP via the same "
     "API when built against a ROCm PyTorch; the extension source itself still needs hipify."),
]


def _patterns_for(path: str):
    name = os.path.basename(path)
    if name in ("CMakeLists.txt", "Makefile", "makefile"):
        return _BUILD_PATTERNS
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        return _PYTHON_PATTERNS
    if ext in (".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"):
        return _CPP_PATTERNS + _BUILD_PATTERNS
    return []


def scan_repo(root: str) -> list:
    findings = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            patterns = _patterns_for(path)
            if not patterns:
                continue
            try:
                with open(path, "r", errors="ignore") as f:
                    lines = f.readlines()
            except OSError:
                continue
            for i, line in enumerate(lines, start=1):
                for pattern, category, fix_type, porting_note in patterns:
                    if re.search(pattern, line):
                        findings.append(Finding(
                            file=os.path.relpath(path, root),
                            line=i,
                            category=category,
                            snippet=line.strip()[:200],
                            porting_note=porting_note,
                            fix_type=fix_type,
                        ))
    return findings


def cuda_source_files(root: str) -> list:
    """Files that hipify-perl can meaningfully process (C/C++/CUDA only)."""
    results = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in (".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"):
                path = os.path.join(dirpath, filename)
                with open(path, "r", errors="ignore") as f:
                    content = f.read()
                if re.search(r"\bcuda\b|__global__|__device__|<<<", content, re.IGNORECASE):
                    results.append(path)
    return results


def summarize(findings: list) -> dict:
    by_category = {}
    for f in findings:
        by_category.setdefault(f.category, []).append(f)
    return {
        "total": len(findings),
        "files_affected": len({f.file for f in findings}),
        "by_category": {k: len(v) for k, v in by_category.items()},
        "auto_fixable": sum(1 for f in findings if f.fix_type == "auto"),
        "install_only": sum(1 for f in findings if f.fix_type == "install_only"),
        "needs_manual_review": sum(1 for f in findings if f.fix_type == "manual"),
    }
