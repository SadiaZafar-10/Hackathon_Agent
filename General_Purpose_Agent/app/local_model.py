"""Thin client for the local Ollama server. Local inference is free (per the
harness rules) so this is where we spend compute instead of tokens.
"""
import os
import time
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "qwen2.5-coder:3b")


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
             max_tokens: int = 400, timeout: int = 180) -> str:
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
    resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()
