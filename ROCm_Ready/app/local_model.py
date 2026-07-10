"""Thin client for the local Ollama server. Same proven pattern as the
Track 1/2 agents in this project. On real AMD hardware, Ollama runs with
its ROCm backend so this inference itself is genuine AMD GPU compute, not
just the hipify/build steps.
"""
import os
import threading
import time
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "qwen2.5-coder:3b")

_generate_lock = threading.Lock()


def wait_until_ready(timeout: int = 60) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
            if r.ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def generate(prompt: str, system: str = "", temperature: float = 0.2,
             max_tokens: int = 700, timeout: int = 180) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    with _generate_lock:
        resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()
