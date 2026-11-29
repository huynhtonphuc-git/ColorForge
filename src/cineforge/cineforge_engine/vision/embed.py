"""Image embeddings from a small local model: a MEASUREMENT of what a picture shows.

Used to find graded film frames that show a similar scene (reference/filmlib.py). It never
touches pixels.

Model: SigLIP 2 base, patch 16, 224 px (Apache-2.0; google/siglip2-base-patch16-224), image tower
only, converted once to OpenVINO (tools/export_embedder.py) and run on CPU. Measured on the dev
laptop (i7-12700H): 1.6 s from a cold start to the first embedding, about 0.2 s per picture after.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[4] / "third_party" / "cineforge_vision" / "models" / "siglip2-base-vision"
SIDE = 224
_state = {}


def available(model_dir=None) -> bool:
    return (Path(model_dir or MODEL_DIR) / "vision.xml").exists()


def _load(model_dir=None):
    if "model" not in _state:
        import openvino as ov
        _state["model"] = ov.Core().compile_model(str(Path(model_dir or MODEL_DIR) / "vision.xml"), "CPU")
    return _state["model"]


def prepare(display_rgb) -> np.ndarray:
    """Display-encoded RGB (float 0..1 or uint8), any size -> 224 x 224 x 3 float32 in -1..1.

    The whole frame is squeezed to the square (no crop): composition matters less here than
    seeing all of the scene, and film frames are much wider than photos.
    """
    import cv2
    x = np.asarray(display_rgb)
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    x = cv2.resize(np.clip(x, 0.0, 1.0).astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return x * 2.0 - 1.0


def embed_images(batch, model_dir=None) -> np.ndarray:
    """batch: list of prepared arrays (see prepare). Returns unit vectors, one row per picture."""
    model = _load(model_dir)
    x = np.ascontiguousarray(np.stack(batch).transpose(0, 3, 1, 2), dtype=np.float32)
    v = np.asarray(model(x)[0], dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
