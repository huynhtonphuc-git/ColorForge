"""Relative depth of a photo from a small local model: a MEASUREMENT (near vs far). It never
touches pixels; the grade uses it only as a mask for deterministic operators.

Model: Depth Anything V2 Small (Apache-2.0; depth-anything/Depth-Anything-V2-Small-hf), converted
once to OpenVINO (tools/export_depth.py), run on CPU at 518 x 518. Measured on the dev laptop
(i7-12700H): about 1.3 s per photo; output equals PyTorch's to 6e-6.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[4] / "third_party" / "cineforge_vision" / "models" / "depth-anything-v2-small"
SIDE = 518
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)     # the model's own preprocessing (its config)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_state = {}


def available(model_dir=None) -> bool:
    return (Path(model_dir or MODEL_DIR) / "depth.xml").exists()


def nearness(display_rgb, model_dir=None) -> tuple:
    """Display-encoded RGB (float 0..1 or uint8), any size -> (518, 518) float32 in 0..1,
    1 = nearest, 0 = farthest (relative within this photo: 2nd..98th percentile of the model's
    inverse depth). The frame is squeezed to the square; resize the result back to the photo.

    Also returns `relief` in 0..1: the share of the nearest point's inverse depth that the map
    spans. Near 0 = everything at about one distance (a wall, a far vista); near 1 = deep scene.
    """
    import cv2
    if "model" not in _state:
        import openvino as ov
        _state["model"] = ov.Core().compile_model(str(Path(model_dir or MODEL_DIR) / "depth.xml"), "CPU")
    x = np.asarray(display_rgb)
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    x = cv2.resize(np.clip(x, 0.0, 1.0).astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
    d = np.asarray(_state["model"](np.ascontiguousarray(x))[0], dtype=np.float32)[0]
    lo, hi = np.percentile(d, [2.0, 98.0])
    return np.clip((d - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0), float((hi - lo) / max(float(hi), 1e-6))
