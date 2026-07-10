"""Per-category prompt templates.

Local-model tokens are free (per the harness rules), so local prompts are
allowed to ask for step-by-step reasoning to maximize accuracy. Fireworks
prompts are kept short and ask for the final answer directly, since every
Fireworks input/output token counts against the score.
"""

# category -> (local_system, local_max_tokens, local_temperature)
_LOCAL_SPECS = {
    "factual": (
        "Answer the question accurately and concisely in 1-3 sentences. "
        "If truly unsure, say so plainly instead of guessing.",
        200, 0.2,
    ),
    "math": (
        "Solve this word problem. Work through it step by step internally, "
        "then finish your reply with a single line in the exact form:\n"
        "Answer: <final number>",
        350, 0.2,
    ),
    "sentiment": (
        "Classify the sentiment of the given text as Positive, Negative, "
        "Neutral, or Mixed, then give a one-sentence justification. "
        "Format: 'Sentiment: <label>. Justification: <reason>.'",
        150, 0.1,
    ),
    "summarization": (
        "Summarize the given text in exactly ONE sentence. Output only that "
        "single sentence, nothing else.",
        120, 0.2,
    ),
    "ner": (
        "Extract every named entity from the text and label its type "
        "(PERSON, ORGANIZATION, LOCATION, or DATE). Output one entity per "
        "line as '<entity> - <TYPE>'.",
        200, 0.1,
    ),
    "code_debugging": (
        "Find the bug in the given code, explain it briefly, then give the "
        "corrected full implementation in a code block.",
        400, 0.2,
    ),
    "code_generation": (
        "Write a correct, well-structured Python function per the spec. "
        "Include the function in a code block. Briefly note any edge cases "
        "handled.",
        400, 0.2,
    ),
    "logic": (
        "Solve this constraint puzzle carefully. Go through each constraint "
        "one at a time and eliminate impossible options explicitly, then "
        "before answering, re-check that your conclusion satisfies EVERY "
        "constraint stated in the puzzle. Finish your reply with a single "
        "line in the exact form:\nAnswer: <final conclusion>",
        350, 0.2,
    ),
}

# category -> concise system prompt for the (costly) Fireworks fallback
_FIREWORKS_SYSTEM = {
    "factual": "Answer accurately in 1-2 short sentences. No preamble.",
    "math": "Solve the word problem. Reply with only the final numeric answer and a brief one-line reason.",
    "sentiment": "Reply with only: 'Sentiment: <label>. Justification: <one short reason>.'",
    "summarization": "Reply with exactly one summary sentence. Nothing else.",
    "ner": "List each entity as '<entity> - <TYPE>' (PERSON/ORGANIZATION/LOCATION/DATE). No preamble.",
    "code_debugging": "State the bug in one short line, then give only the corrected code in a code block.",
    "code_generation": "Reply with only the Python function in a code block. No explanation.",
    "logic": "Solve the puzzle. Reply with only the final conclusion in one short line.",
}


def build_local_prompt(category: str, prompt: str):
    system, max_tokens, temperature = _LOCAL_SPECS[category]
    return system, prompt, {"max_tokens": max_tokens, "temperature": temperature}


def build_fireworks_prompt(category: str, prompt: str):
    return _FIREWORKS_SYSTEM[category], prompt
