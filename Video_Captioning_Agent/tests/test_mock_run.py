"""Mock-based end-to-end test: exercises the download/frame-extract/
vision-caption/style orchestration and output schema WITHOUT needing real
model weights, ffmpeg, or network access. Run with:

    python3 tests/test_mock_run.py

Monkey-patches main.download_video, frame_extractor, vision_client, and
local_model so we can assert on schema correctness and failure-resilience
(missing styles must never happen, even when the styling call fails or
returns partial/malformed data).
"""
import json
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import main  # noqa: E402
import frame_extractor  # noqa: E402
import vision_client  # noqa: E402
import local_model  # noqa: E402
from styles import ALL_STYLES  # noqa: E402

SAMPLE_CLIPS = json.loads((Path(__file__).resolve().parent.parent / "sample_input" / "clips.json").read_text())


def fake_download_video(url, timeout=180):
    fd, path = tempfile.mkstemp(suffix=".mp4")
    import os
    os.close(fd)
    with open(path, "wb") as f:
        f.write(b"not-a-real-video")
    return path


def fake_extract_frames(video_path, num_frames=6):
    return [f"{video_path}.frame{i}.jpg" for i in range(num_frames)]


def fake_cleanup_frames(paths):
    pass


def fake_caption_frames(paths):
    return ["a person doing something in a room" for _ in paths]


def _patch_all(generate_fn):
    orig = (
        main.download_video, frame_extractor.extract_frames,
        frame_extractor.cleanup_frames, vision_client.caption_frames,
        local_model.generate,
    )
    main.download_video = fake_download_video
    frame_extractor.extract_frames = fake_extract_frames
    frame_extractor.cleanup_frames = fake_cleanup_frames
    vision_client.caption_frames = fake_caption_frames
    local_model.generate = generate_fn
    return orig


def _unpatch_all(orig):
    (main.download_video, frame_extractor.extract_frames,
     frame_extractor.cleanup_frames, vision_client.caption_frames,
     local_model.generate) = orig


def test_good_path():
    call_log = {"calls": 0}

    def fake_generate(prompt, system="", temperature=0.3, max_tokens=500, timeout=120):
        call_log["calls"] += 1
        return json.dumps({style: f"A {style} caption for this clip." for style in ALL_STYLES})

    orig = _patch_all(fake_generate)
    try:
        all_results = []
        for clip in SAMPLE_CLIPS:
            all_results.extend(main.process_clip(clip))
    finally:
        _unpatch_all(orig)

    print("\n=== scenario: good path ===")
    print(f"styling calls made: {call_log['calls']} (expected {len(SAMPLE_CLIPS)}, one per clip)")
    assert call_log["calls"] == len(SAMPLE_CLIPS), "should be exactly ONE styling call per clip"
    assert len(all_results) == len(SAMPLE_CLIPS) * len(ALL_STYLES)
    for r in all_results:
        assert set(r.keys()) == {"clip_id", "style", "caption"}, f"bad schema: {r}"
        assert r["style"] in ALL_STYLES
        assert isinstance(r["caption"], str) and r["caption"]
    for clip in SAMPLE_CLIPS:
        clip_results = [r for r in all_results if r["clip_id"] == clip["clip_id"]]
        assert len(clip_results) == len(ALL_STYLES), f"missing styles for {clip['clip_id']}"
        assert {r["style"] for r in clip_results} == set(ALL_STYLES)
    print("all clips have all 4 styles present via ONE styling call each, schema valid")


def test_json_wrapped_in_markdown_fence_still_parses():
    def fenced_generate(prompt, system="", temperature=0.3, max_tokens=500, timeout=120):
        payload = {style: "some caption" for style in ALL_STYLES}
        return f"Here you go:\n```json\n{json.dumps(payload)}\n```"

    orig = _patch_all(fenced_generate)
    try:
        results = main.process_clip(SAMPLE_CLIPS[0])
    finally:
        _unpatch_all(orig)

    print("\n=== scenario: model wraps JSON in a markdown fence ===")
    assert len(results) == len(ALL_STYLES)
    assert all(r["caption"] == "some caption" for r in results)
    print("markdown-fenced JSON still parsed correctly")


def test_missing_style_in_response_still_fills_all_styles():
    def partial_generate(prompt, system="", temperature=0.3, max_tokens=500, timeout=120):
        payload = {s: "some caption" for s in ALL_STYLES if s != "sarcastic"}
        return json.dumps(payload)

    orig = _patch_all(partial_generate)
    try:
        results = main.process_clip(SAMPLE_CLIPS[0])
    finally:
        _unpatch_all(orig)

    print("\n=== scenario: model omits 'sarcastic' from its JSON response ===")
    assert len(results) == len(ALL_STYLES), "a missing style must still produce a fallback entry, not be missing"
    sarcastic = next(r for r in results if r["style"] == "sarcastic")
    assert sarcastic["caption"] == main.FALLBACK_CAPTION
    print("missing style still present with fallback caption:", sarcastic)


def test_malformed_json_still_fills_all_styles():
    def broken_generate(prompt, system="", temperature=0.3, max_tokens=500, timeout=120):
        return "I'm not sure how to format this as JSON, sorry!"

    orig = _patch_all(broken_generate)
    try:
        results = main.process_clip(SAMPLE_CLIPS[0])
    finally:
        _unpatch_all(orig)

    print("\n=== scenario: model returns non-JSON garbage ===")
    assert len(results) == len(ALL_STYLES)
    assert all(r["caption"] == main.FALLBACK_CAPTION for r in results)
    print("all 4 styles still present with fallback captions")


def test_full_main_writes_valid_output(tmp_results_path):
    def fake_generate(prompt, system="", temperature=0.3, max_tokens=500, timeout=120):
        return json.dumps({style: "a caption" for style in ALL_STYLES})

    orig = _patch_all(fake_generate)

    orig_input_env = main.os.environ.get("CLIPS_INPUT_PATH")
    orig_output_path = main.OUTPUT_PATH
    orig_wait_ready = local_model.wait_until_ready
    main.os.environ["CLIPS_INPUT_PATH"] = str(Path(__file__).resolve().parent.parent / "sample_input" / "clips.json")
    main.OUTPUT_PATH = str(tmp_results_path)
    local_model.wait_until_ready = lambda timeout=60: True

    try:
        rc = main.main()
    finally:
        _unpatch_all(orig)
        local_model.wait_until_ready = orig_wait_ready
        if orig_input_env is not None:
            main.os.environ["CLIPS_INPUT_PATH"] = orig_input_env
        else:
            main.os.environ.pop("CLIPS_INPUT_PATH", None)
        main.OUTPUT_PATH = orig_output_path

    print(f"\n=== scenario: full main() run -> {tmp_results_path} ===")
    assert rc == 0
    data = json.loads(tmp_results_path.read_text())
    assert isinstance(data, list) and len(data) == len(SAMPLE_CLIPS) * len(ALL_STYLES)
    for entry in data:
        assert "clip_id" in entry and "style" in entry and "caption" in entry
    print(f"wrote {len(data)} valid entries, exit code {rc}")


if __name__ == "__main__":
    test_good_path()
    test_json_wrapped_in_markdown_fence_still_parses()
    test_missing_style_in_response_still_fills_all_styles()
    test_malformed_json_still_fills_all_styles()
    test_full_main_writes_valid_output(Path("/tmp/mock_video_results.json"))
    print("\nAll mock tests passed.")
