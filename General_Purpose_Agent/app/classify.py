"""Zero-cost category classification from prompt text.

No task in the input carries an explicit category, so we infer one using
lexical cues drawn directly from each category's definition. This is a
regex/keyword classifier — deterministic and free (no model call).
"""
import re

CATEGORIES = (
    "sentiment",
    "summarization",
    "ner",
    "code_debugging",
    "code_generation",
    "math",
    "logic",
    "factual",
)

_CODE_ISSUE_WORDS = ("bug", "fix", "error", "incorrect", "wrong", "doesn't work", "broken", "crash")
_CODE_WRITE_WORDS = ("write a function", "write a python function", "implement a function", "write a program")
_MATH_WORDS = ("percent", "%", "how many", "how much", "total", "remain", "average", "ratio", "sum of")
_LOGIC_WORDS = (
    "each own", "each has", "different", "who owns", "who is", "puzzle",
    "does not", "doesn't", "exactly one", "true or false", "must be",
)
_NER_WORDS = ("named entit", "extract all entit", "extract entities")


def classify(prompt: str) -> str:
    p = prompt.lower()

    if "sentiment" in p:
        return "sentiment"

    if any(w in p for w in ("summarize", "summarise", "summary")):
        return "summarization"

    if any(w in p for w in _NER_WORDS):
        return "ner"

    has_code_context = any(w in p for w in ("function", "def ", "code", "program", "```"))
    if has_code_context and any(w in p for w in _CODE_ISSUE_WORDS):
        return "code_debugging"
    if has_code_context and (any(w in p for w in _CODE_WRITE_WORDS) or "write a" in p):
        return "code_generation"

    if re.search(r"\d", p) and any(w in p for w in _MATH_WORDS):
        return "math"

    if any(w in p for w in _LOGIC_WORDS) and "?" in p:
        return "logic"

    return "factual"
