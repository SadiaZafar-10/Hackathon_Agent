"""Thin client for the local Ollama server, used for the styling step:
turning factual frame descriptions into all 4 required tones. Same pattern
as the Track 1 general-purpose agent's local model client.

Calls are serialized with a lock: a single CPU-bound Ollama instance can't
meaningfully run two generate() calls in parallel, and submitting them
concurrently anyway just makes both slower and risks one timing out
(observed in practice with MAX_WORKERS=2 clip concurrency) instead of
actually saving wall-clock time.
"""
import os
import threading
import time
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "qwen2.5:3b-instruct")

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


def generate(prompt: str, system: str = "", temperature: float = 0.3,
             max_tokens: int = 500, timeout: int = 240) -> str:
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
