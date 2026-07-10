"""Client for the (costly) Fireworks API. Every call here goes through
FIREWORKS_BASE_URL and counts toward the token score, so this path is only
used when a local answer fails validation.
"""
import os
from openai import OpenAI

_client = None
_models = None


def _ensure_init():
    global _client, _models
    if _client is not None:
        return
    api_key = os.environ["FIREWORKS_API_KEY"]
    base_url = os.environ["FIREWORKS_BASE_URL"]
    _client = OpenAI(api_key=api_key, base_url=base_url)
    _models = [m.strip() for m in os.environ["ALLOWED_MODELS"].split(",") if m.strip()]
    if not _models:
        raise RuntimeError("ALLOWED_MODELS is empty")


def call(system: str, user: str, max_tokens: int = 300, temperature: float = 0.2) -> str:
    """Call the first working model from ALLOWED_MODELS. Only advances to the
    next model in the list if a call raises (e.g. model unavailable) -
    never used to "shop" for a better answer.
    """
    _ensure_init()
    last_err = None
    for model in _models:
        try:
            resp = _client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:  # noqa: BLE001 - deliberately broad, we fall back
            last_err = e
            continue
    raise RuntimeError(f"All Fireworks models failed: {last_err}")
