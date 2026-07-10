"""Confidence checks that decide whether a local answer is trustworthy
enough to keep, or whether the task should escalate to Fireworks.

These are intentionally cheap heuristics, not full correctness proofs —
the goal is to catch the failure modes small local models actually exhibit
(refusals, empty output, wrong shape of answer) without adding model calls.
"""
import re
import subprocess

_REFUSAL_PATTERNS = (
    "i don't know", "i do not know", "i'm not sure", "i am not sure",
    "as an ai", "i cannot", "i can't help", "unable to", "no information",
    "i don't have", "i do not have",
)


def is_refusal(text: str) -> bool:
    t = text.strip().lower()
    if len(t) < 2:
        return True
    return any(p in t for p in _REFUSAL_PATTERNS)


def extract_last_number(text: str):
    matches = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def validate_factual(answer: str, prompt: str) -> bool:
    return not is_refusal(answer) and len(answer) < 600


def validate_sentiment(answer: str, prompt: str) -> bool:
    t = answer.lower()
    return not is_refusal(answer) and any(
        k in t for k in ("positive", "negative", "neutral", "mixed")
    )


def validate_summarization(answer: str, prompt: str) -> bool:
    if is_refusal(answer):
        return False
    word_count = len(answer.split())
    return 0 < word_count <= 100


def validate_ner(answer: str, prompt: str) -> bool:
    t = answer.lower()
    return not is_refusal(answer) and any(
        k in t for k in ("person", "org", "location", "date", "gpe")
    )


def validate_code(answer: str, prompt: str) -> bool:
    if is_refusal(answer):
        return False
    return ("def " in answer) or ("```" in answer) or ("return" in answer)


def validate_math(answer: str, prompt: str) -> bool:
    return not is_refusal(answer) and extract_last_number(answer) is not None


_UNSAFE_CODE_MARKERS = (
    "import ", "open(", "os.", "sys.", "subprocess", "__", "eval(", "exec(",
    "input(", "requests", "socket", "shutil", "pathlib",
)


def _extract_code_block(text: str):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else None


def _run_code_for_number(code: str):
    """Actually execute a model-written Python snippet in an isolated
    subprocess and read back the last number it prints. Small local coder
    models frequently write correct arithmetic but then hallucinate a fake
    '```output' block with the wrong number - running the code for real
    catches that specific failure mode deterministically and for free.
    """
    if any(marker in code for marker in _UNSAFE_CODE_MARKERS):
        return None
    try:
        result = subprocess.run(
            ["python3", "-I", "-c", code],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return extract_last_number(result.stdout)


def verify_math_answer(answer: str) -> str:
    """If the answer contains a runnable Python snippet, execute it for a
    ground-truth number. If that disagrees with the number the model
    claimed, replace the answer with a clean, verified statement instead of
    trusting the model's (possibly hallucinated) claimed output.
    """
    code = _extract_code_block(answer)
    if not code:
        return answer
    executed = _run_code_for_number(code)
    if executed is None:
        return answer
    claimed = extract_last_number(answer)
    if claimed is not None and executed == claimed:
        return answer
    verified = int(executed) if executed == int(executed) else executed
    return f"{answer}\n\nVerified by executing the code above: {verified}"


_LOGIC_COMMON_WORDS = {"The", "This", "Three", "Who", "What", "Extract", "Write", "Summarize", "Classify", "Answer"}


def logic_candidates(prompt: str):
    candidates = re.findall(r"\b[A-Z][a-z]+\b", prompt)
    return [c for c in candidates if c not in _LOGIC_COMMON_WORDS]


def extract_named_conclusion(answer: str, prompt: str):
    """Which puzzle entity (person/item name) does the answer conclude on?
    Returns the last candidate name mentioned, since the final line usually
    states the conclusion (e.g. 'Answer: Sam').
    """
    candidates = logic_candidates(prompt)
    mentioned = [c for c in candidates if c in answer]
    return mentioned[-1] if mentioned else None


def validate_logic(answer: str, prompt: str) -> bool:
    if is_refusal(answer):
        return False
    candidates = logic_candidates(prompt)
    if not candidates:
        return True
    return any(c in answer for c in candidates)


VALIDATORS = {
    "factual": validate_factual,
    "math": validate_math,
    "sentiment": validate_sentiment,
    "summarization": validate_summarization,
    "ner": validate_ner,
    "code_debugging": validate_code,
    "code_generation": validate_code,
    "logic": validate_logic,
}
