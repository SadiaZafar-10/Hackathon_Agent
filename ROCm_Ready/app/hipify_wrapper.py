"""Wraps AMD's official hipify-perl tool (vendored under vendor/hipify/,
fetched directly from github.com/ROCm/HIPIFY, MIT licensed) to mechanically
translate CUDA C/C++ source into HIP source.

This is the real AMD-maintained conversion tool, not a reimplementation -
our job is orchestration, explanation, and validation on top of it, not
reinventing translation rules AMD already got right.
"""
import difflib
import os
import re
import subprocess

HIPIFY_SCRIPT = os.environ.get(
    "HIPIFY_PERL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "hipify", "hipify-perl"),
)

_STAT_LINE = re.compile(r"^\s*(\S.*?)\s*=>\s*(\S.*?):\s*(\d+)\s*$")


def _parse_stats(stderr_text: str) -> dict:
    warnings = []
    conversions = {}
    converted_count = 0
    warning_count = 0
    for line in stderr_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("warning:"):
            warnings.append(stripped)
            continue
        m = _STAT_LINE.match(stripped)
        if m:
            conversions[m.group(1)] = {"to": m.group(2), "count": int(m.group(3))}
            continue
        if "CONVERTED refs count" in stripped:
            converted_count = int(stripped.split(":")[-1].strip())
        if "WARNINGS" in stripped:
            try:
                warning_count = int(stripped.split(":")[-1].strip())
            except ValueError:
                pass
    return {
        "warnings": warnings,
        "conversions": conversions,
        "converted_count": converted_count,
        "warning_count": warning_count or len(warnings),
    }


def hipify_file(path: str, timeout: int = 30) -> dict:
    """Run hipify-perl on a single C/C++/CUDA file. Returns original source,
    converted source, a unified diff, and parsed conversion statistics.
    """
    with open(path, "r", errors="ignore") as f:
        original = f.read()

    convert_result = subprocess.run(
        ["perl", HIPIFY_SCRIPT, path],
        capture_output=True, text=True, timeout=timeout,
    )
    converted = convert_result.stdout if convert_result.stdout else original

    stats_result = subprocess.run(
        ["perl", HIPIFY_SCRIPT, "-examine", path],
        capture_output=True, text=True, timeout=timeout,
    )
    stats = _parse_stats(stats_result.stderr)

    diff = "".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        converted.splitlines(keepends=True),
        fromfile=os.path.basename(path),
        tofile=os.path.basename(path).rsplit(".", 1)[0] + ".hip." + path.rsplit(".", 1)[-1],
    ))

    return {
        "file": path,
        "original": original,
        "converted": converted,
        "diff": diff,
        "changed": converted != original,
        **stats,
    }


def hipify_files(paths: list, timeout: int = 30) -> list:
    return [hipify_file(p, timeout=timeout) for p in paths]
