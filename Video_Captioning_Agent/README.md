# Track 2 — Video Captioning Agent

Generates a caption in each of the four required styles (`formal`,
`sarcastic`, `humorous_tech`, `humorous_non_tech`) for every clip in the
input list. Fully local pipeline: no external API, no API key, no
billing, no regional restriction.

## Why fully local

An earlier version of this agent used Gemini's native video API. That
turned out to be a dead end for this setup specifically: Gemini's free
tier isn't available in every country (including where this was built),
and a paid account requires billing the submitter doesn't want to attach.
Since Track 2 injects no credentials at runtime - the harness just runs
`docker run <image>` - any hosted API would need its key baked into the
public image at build time anyway, which is its own security tradeoff.
Going fully local sidesteps all of it.

## How it works

1. `app/frame_extractor.py` samples ~6 evenly-spaced frames per clip with
   `ffmpeg`/`ffprobe`.
2. `app/vision_client.py` runs each frame through **BLIP**
   (`Salesforce/blip-image-captioning-base`), a small, long-established,
   very stable image-captioning model, to get a purely factual
   description of what's in the frame.
3. `app/main.py` combines the (deduplicated, gender-neutralized) frame
   captions into one scene description, then `app/local_model.py` sends
   it to a local **Ollama** instruct model (`qwen2.5:3b-instruct`, same
   pattern as the Track 1 agent) which returns all 4 styled captions as
   structured JSON in a single call.

This two-stage split (vision model grounds the facts, text model applies
tone) works better in practice than asking one small model to nail both
at once - a single call trying to both "watch" the video and be funny in
4 different ways is a lot to ask of a 2-3B model.

**Gender neutralization**: BLIP sometimes captions incidental
gender/age ("a woman at a desk") that has nothing to do with the actual
content. Left unchecked, the styling model can build humor around that
instead of the real subject (observed in testing: jokes about "how modern
these women are" for a plain office-worker clip). `main.py` strips
gendered nouns from the frame descriptions before they reach the styling
model, and the system prompt also explicitly tells it to joke about the
situation/action/setting, never a person's gender, age, or appearance.

**Ollama calls are serialized** (`app/local_model.py`): a single
CPU-bound Ollama instance can't meaningfully run two `generate()` calls in
parallel. Submitting them concurrently anyway (observed with
`MAX_WORKERS=2`) made both slower and caused one to time out. Frame
extraction and BLIP captioning still run concurrently across clips; only
the final styling call is serialized.

Every clip/style pair always gets an output entry, even if a download,
frame extraction, vision, or styling call fails - a failed step falls back
to a placeholder caption instead of silently dropping that style (missing
styles score zero per the rules).

**Assumed input schema** (not published by the harness at build time): a
JSON list of `{"clip_id": "...", "url": "https://..."}` objects, read from
`/input/clips.json` (falls back to a few other common paths, then to the
bundled `sample_input/clips.json` for local dev). Output:
`/output/results.json`, a flat list of `{"clip_id", "style", "caption"}`
objects, one per clip-style pair.

## Build & run with Docker

```bash
docker buildx build --platform linux/amd64 -t video-caption-agent .

mkdir -p output
docker run --rm \
  -v "$(pwd)/sample_input:/input" \
  -v "$(pwd)/output:/output" \
  video-caption-agent

cat output/results.json
```

No API key, no `--build-arg`, no credentials of any kind needed.

The build downloads and bakes in the Ollama model (~1.9GB) and BLIP
weights (~990MB) - expect a slow first build if your connection is
bandwidth-limited (these downloads alone took ~45 minutes over a ~1MB/s
connection during development). Final image size is under 6GB, well
within the 10GB cap.

## Testing without Docker

`tests/test_mock_run.py` monkey-patches the download, frame-extraction,
vision, and local-model calls to validate the orchestration logic and
output schema without needing ffmpeg, model weights, or network access:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python tests/test_mock_run.py
```

This does **not** validate real caption quality, ffmpeg behavior, or the
Docker build. Before submitting, build the real image and run it against
`sample_input/clips.json` at least once (already done during development -
see below) to confirm timing and caption quality on your own hardware.

## Known-good results (from local testing)

All 3 sample clips processed successfully with no fallback captions,
distinct styles per clip, and content correctly grounded in what's
actually shown (e.g. "kitten," "woods/bushes" for the garden clip). See
git history / development notes for full sample output.

## Environment variables

| Var | Source | Purpose |
|---|---|---|
| `CLIPS_INPUT_PATH` | optional override | explicit path to the clips file |
| `RESULTS_OUTPUT_PATH` | optional override | defaults to `/output/results.json` |
| `MAX_WORKERS` | optional override | concurrent clip processing (frame extraction/vision), defaults to 2 |
| `NUM_FRAMES` | optional override | frames sampled per clip, defaults to 6 |
| `LOCAL_MODEL_NAME` | optional override | Ollama model tag, defaults to `qwen2.5:3b-instruct` |
| `VISION_MODEL` | optional override | HF model id for frame captioning, defaults to `Salesforce/blip-image-captioning-base` |

## Tuning ideas if you want to keep improving this

- **Vision quality**: BLIP-base is fast and stable but its captions are
  fairly generic/terse (e.g. missing "autumn/golden trees" detail on the
  urban clip, just saying "a city street"). A larger BLIP variant or a
  small VLM (e.g. a SmolVLM/moondream-class model) would likely produce
  richer frame descriptions at the cost of speed and image size - worth
  it if accuracy scoring is the bottleneck.
- **More frames**: `NUM_FRAMES` defaults to 6; more frames costs more
  BLIP calls (~0.4-0.5s each after model warmup) but no external rate
  limit applies, so this is cheap to increase if action/motion detail
  matters for a given clip.
- **Style distinctiveness**: occasionally two styles come out very
  similar for a given clip (observed once between `sarcastic` and
  `humorous_non_tech`). If this recurs, consider generating styles in two
  smaller batches instead of all 4 at once, or nudging temperature up
  slightly for the styling call.
