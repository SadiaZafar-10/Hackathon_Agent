"""Per-frame image captioning using BLIP - a small, long-established, and
very stable vision-language model. Used purely to extract factual content
from each sampled frame; style/tone is applied afterward by a separate
text model (app/local_model.py), since asking one small model to nail both
grounding AND tone at once is less reliable than splitting the work.
"""
import os
import threading

import torch
from PIL import Image

MODEL_NAME = os.environ.get("VISION_MODEL", "Salesforce/blip-image-captioning-base")

_processor = None
_model = None
_lock = threading.Lock()


def _load():
    global _processor, _model
    with _lock:
        if _model is not None:
            return
        from transformers import BlipProcessor, BlipForConditionalGeneration
        _processor = BlipProcessor.from_pretrained(MODEL_NAME)
        _model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
        _model.eval()


def caption_frame(image_path: str) -> str:
    _load()
    image = Image.open(image_path).convert("RGB")
    inputs = _processor(images=image, return_tensors="pt")
    with torch.no_grad():
        output_ids = _model.generate(**inputs, max_new_tokens=40)
    return _processor.decode(output_ids[0], skip_special_tokens=True).strip()


def caption_frames(image_paths: list) -> list:
    return [caption_frame(p) for p in image_paths]
