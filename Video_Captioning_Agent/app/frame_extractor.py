"""Extracts evenly-spaced frames from a video file using ffmpeg/ffprobe.

Turning a video into a handful of representative still frames lets us use
small, well-established image models for the "what's actually in this
video" step, instead of needing a dedicated (and much heavier) video model.
"""
import os
import subprocess
import tempfile


def get_duration_seconds(video_path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        capture_output=True, text=True, timeout=30,
    )
    return float(result.stdout.strip())


def extract_frames(video_path: str, num_frames: int = 6) -> list:
    duration = get_duration_seconds(video_path)
    if duration <= 0:
        raise RuntimeError(f"Could not determine duration for {video_path}")

    frame_dir = tempfile.mkdtemp(prefix="frames_")
    paths = []
    # Evenly spaced timestamps, offset half a slice in so we land inside
    # each segment rather than exactly on a boundary.
    for i in range(num_frames):
        fraction = (i + 0.5) / num_frames
        timestamp = duration * fraction
        out_path = os.path.join(frame_dir, f"frame_{i:02d}.jpg")
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{timestamp:.2f}", "-i", video_path,
             "-frames:v", "1", "-q:v", "2", out_path],
            capture_output=True, timeout=30,
        )
        if os.path.exists(out_path):
            paths.append(out_path)

    if not paths:
        raise RuntimeError(f"ffmpeg failed to extract any frames from {video_path}")
    return paths


def cleanup_frames(paths: list) -> None:
    frame_dir = os.path.dirname(paths[0]) if paths else None
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass
    if frame_dir:
        try:
            os.rmdir(frame_dir)
        except OSError:
            pass
