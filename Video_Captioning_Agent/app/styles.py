"""Style definitions and the prompt used to turn a factual scene
description (derived from sampled video frames) into all 4 required
caption styles in a single local model call.
"""

ALL_STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]

STYLE_DESCRIPTIONS = {
    "formal": "Formal, professional, objective, factual tone - like a news report or documentary voiceover.",
    "sarcastic": "Dry, sarcastic, ironic tone with light, good-natured mockery.",
    "humorous_tech": "Funny, using technology or programming references, metaphors, or jokes.",
    "humorous_non_tech": "Funny using everyday, relatable humor with NO technical or programming jargon.",
}

STYLING_SYSTEM_PROMPT = (
    "You are a caption-writing assistant. You never invent visual details "
    "beyond what you are given - you only rephrase the described content in "
    "different tones. Your humor targets the situation, action, or setting "
    "- never a person's gender, age, appearance, or identity."
)


def build_styling_prompt(scene_description: str) -> str:
    return (
        "Here is a factual description of what happens in a short video "
        "clip, based on several frames sampled across its duration:\n\n"
        f"{scene_description}\n\n"
        "Using ONLY the content described above (do not invent details not "
        "mentioned), write ONE caption (1-2 sentences each) for EACH of the "
        "following four styles. All four captions must describe the SAME "
        "content - only the tone changes between them:\n\n"
        + "\n".join(f"- {name}: {desc}" for name, desc in STYLE_DESCRIPTIONS.items())
        + "\n\nRespond with ONLY a JSON object with exactly these keys: "
        + ", ".join(f'"{s}"' for s in ALL_STYLES)
        + ". Each value is the caption string for that style. No markdown, "
        "no extra commentary, just the raw JSON object."
    )
