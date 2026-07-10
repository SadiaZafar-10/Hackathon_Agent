"""Detects the AMD GPU / ROCm environment. Used both for genuine
functionality (fall back to CPU-only mode when no GPU is present) and to
visibly surface proof of AMD compute usage in the UI during the demo.
"""
import shutil
import subprocess


def detect_rocm() -> dict:
    info = {"rocm_available": False, "gpu_name": None, "rocminfo_raw": None, "rocm_smi_raw": None}

    rocminfo_path = shutil.which("rocminfo")
    if rocminfo_path:
        try:
            result = subprocess.run([rocminfo_path], capture_output=True, text=True, timeout=15)
            info["rocminfo_raw"] = result.stdout
            for line in result.stdout.splitlines():
                if "Marketing Name" in line:
                    name = line.split(":", 1)[-1].strip()
                    if name and name.lower() != "cpu":
                        info["gpu_name"] = name
                if "Device Type:" in line and "GPU" in line:
                    info["rocm_available"] = True
        except Exception:
            pass

    rocm_smi_path = shutil.which("rocm-smi")
    if rocm_smi_path:
        try:
            result = subprocess.run([rocm_smi_path], capture_output=True, text=True, timeout=15)
            info["rocm_smi_raw"] = result.stdout
            if result.returncode == 0:
                info["rocm_available"] = True
        except Exception:
            pass

    return info


def detect_ollama_model() -> str:
    import local_model
    return local_model.MODEL_NAME
