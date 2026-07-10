"""Entrypoint: reads a list of clips, and for each one:
  1. downloads the video
  2. samples a handful of frames with ffmpeg (app/frame_extractor.py)
  3. captions each frame with BLIP, a small factual vision model (app/vision_client.py)
  4. asks a local Ollama instruct model to turn that factual description
     into all 4 required styles in one call (app/local_model.py + styles.py)
and writes /output/results.json. Fully local - no external API, no key, no
region/billing restriction. Always emits a best-effort caption for every
requested style, even if something fails.
"""
import json
import os
import re
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

import frame_extractor
import local_model
import vision_client
from styles import ALL_STYLES, STYLING_SYSTEM_PROMPT, build_styling_prompt

OUTPUT_PATH = os.environ.get("RESULTS_OUTPUT_PATH", "/output/results.json")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "2"))
NUM_FRAMES = int(os.environ.get("NUM_FRAMES", "6"))
FALLBACK_CAPTION = "Unable to generate a caption for this clip."


def find_input_path() -> str:
    env_path = os.environ.get("CLIPS_INPUT_PATH")
    candidates = [env_path] if env_path else []
    candidates += [
        "/input/clips.json", "/input/tasks.json", "/input/input.json",
        "/data/clips.json", "/data/input.json",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    local_fallback = Path(__file__).resolve().parent.parent / "sample_input" / "clips.json"
    if local_fallback.is_file():
        print(f"[warn] no harness input found, using local fallback: {local_fallback}", file=sys.stderr)
        return str(local_fallback)
    raise FileNotFoundError(
        "No input clips file found (checked CLIPS_INPUT_PATH, /input/clips.json, "
        "/input/tasks.json, /input/input.json, /data/clips.json, /data/input.json, "
        "and local sample_input/)"
    )


def clip_identifier(clip: dict):
    return clip.get("clip_id") or clip.get("id") or clip.get("task_id")


def download_video(url: str, timeout: int = 180) -> str:
    suffix = Path(url).suffix or ".mp4"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    return path


_GENDERED_TERMS = re.compile(
    r"\b(woman|women|man(?!y)|men|girl|girls|boy|boys|lady|ladies|guy|guys|gentleman|gentlemen)\b",
    re.IGNORECASE,
)


def _neutralize_gender(text: str) -> str:
    # BLIP sometimes captions incidental gender/age that has nothing to do
    # with the task (e.g. "a woman at a desk" vs. "an office worker at a
    # desk") and a downstream text model can amplify that into jokes about
    # gender/appearance instead of the actual activity - strip it at the
    # source instead of hoping the styling prompt alone prevents it.
    return _GENDERED_TERMS.sub("person", text)


def summarize_frame_captions(captions: list) -> str:
    seen = []
    for c in captions:
        c = _neutralize_gender(c.strip().rstrip("."))
        if c and c not in seen:
            seen.append(c)
    if not seen:
        return "The video content could not be determined."
    return "Across the sampled frames of this video: " + "; ".join(seen) + "."


def _extract_json_object(text: str) -> str:
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
    return text


def generate_styled_captions(scene_description: str, max_retries: int = 2) -> dict:
    prompt = build_styling_prompt(scene_description)
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            raw = local_model.generate(prompt, system=STYLING_SYSTEM_PROMPT, max_tokens=500, temperature=0.3)
            data = json.loads(_extract_json_object(raw))
            captions = {
                style: str(data[style]).strip()
                for style in ALL_STYLES
                if style in data and str(data[style]).strip()
            }
            if captions:
                return captions
        except Exception as e:  # noqa: BLE001 - retry loop, we surface last_err on exhaustion
            last_err = e
    raise RuntimeError(f"styling generation failed after {max_retries + 1} attempts: {last_err}")


def process_clip(clip: dict) -> list:
    clip_id = clip_identifier(clip)
    url = clip["url"]
    styles = clip.get("styles") or ALL_STYLES

    results = []
    local_path = None
    frame_paths = []
    try:
        local_path = download_video(url)
        frame_paths = frame_extractor.extract_frames(local_path, num_frames=NUM_FRAMES)
        frame_captions = vision_client.caption_frames(frame_paths)
        scene_description = summarize_frame_captions(frame_captions)
        print(f"[info] {clip_id} scene: {scene_description}", file=sys.stderr)

        try:
            styled = generate_styled_captions(scene_description)
        except Exception:
            print(f"[error] styling failed for {clip_id}:\n{traceback.format_exc()}", file=sys.stderr)
            styled = {}

        for style in styles:
            caption = styled.get(style) or FALLBACK_CAPTION
            results.append({"clip_id": clip_id, "style": style, "caption": caption})
            print(f"[info] {clip_id}/{style} -> done", file=sys.stderr)

    except Exception:
        print(f"[error] clip failed entirely for {clip_id}:\n{traceback.format_exc()}", file=sys.stderr)
        results = [{"clip_id": clip_id, "style": s, "caption": FALLBACK_CAPTION} for s in styles]
    finally:
        frame_extractor.cleanup_frames(frame_paths)
        if local_path and os.path.exists(local_path):
            os.remove(local_path)

    return results


def main() -> int:
    input_path = find_input_path()
    with open(input_path, "r") as f:
        clips = json.load(f)

    if not local_model.wait_until_ready():
        print("[warn] local Ollama server never became ready; styling calls will likely fail", file=sys.stderr)

    all_results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_clip, clip): clip for clip in clips}
        for future in as_completed(futures):
            clip = futures[future]
            clip_id = clip_identifier(clip)
            try:
                all_results.extend(future.result())
            except Exception:
                print(f"[error] unrecoverable failure on clip {clip_id}:\n{traceback.format_exc()}", file=sys.stderr)
                styles = clip.get("styles") or ALL_STYLES
                all_results.extend(
                    {"clip_id": clip_id, "style": s, "caption": FALLBACK_CAPTION} for s in styles
                )

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"[info] wrote {len(all_results)} results to {OUTPUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
