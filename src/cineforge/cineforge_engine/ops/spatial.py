"""Spatial finishing moves a colorist adds last: vignette and highlight glow.

Sizes are fractions of the frame, never pixels, so a 384 px proxy and a 60 MP frame get the same
picture. Both work in scene-linear light and need a 2-D image (H, W, 3); on anything else (a LUT
grid, a pixel list) they do nothing, which is why they cannot be baked into a .cube.
"""
from __future__ import annotations

import cv2
import numpy as np

from .secondary import _smoothstep


def vignette(rgb, stops: float = 0.0, inner: float = 0.35):
    """Darken toward the corners by `stops` (at the corner), flat inside `inner` of the half-diagonal."""
    if stops == 0.0 or np.ndim(rgb) != 3:
        return rgb
    h, w = rgb.shape[:2]
    yy = (np.arange(h, dtype=np.float32) + 0.5) / h * 2.0 - 1.0
    xx = (np.arange(w, dtype=np.float32) + 0.5) / w * 2.0 - 1.0
    r = np.sqrt((xx[None, :] ** 2 + yy[:, None] ** 2) / 2.0)        # 0 centre .. 1 corner
    gain = np.exp2(-stops * _smoothstep(r, inner, 1.0)).astype(rgb.dtype)
    return rgb * gain[..., None]


def glow(rgb, amount: float = 0.0, radius: float = 0.012):
    """Diffusion-filter glow: mix in a wide blur of the scene-linear image.

    In linear light bright areas dominate the blur, so highlights bloom into their surroundings
    while mid-tones barely move. `radius` is the Gaussian sigma as a fraction of the diagonal.
    The blur is computed on a reduced copy (it has no fine detail to lose).
    """
    if amount == 0.0 or np.ndim(rgb) != 3:
        return rgb
    h, w = rgb.shape[:2]
    k = min(1.0, 512.0 / max(h, w))
    small = cv2.resize(rgb.astype(np.float32), (max(1, round(w * k)), max(1, round(h * k))),
                       interpolation=cv2.INTER_AREA) if k < 1.0 else rgb.astype(np.float32)
    sigma = max(radius * float(np.hypot(*small.shape[:2])), 0.5)
    blur = cv2.GaussianBlur(small, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    if k < 1.0:
        blur = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
    return rgb * (1.0 - amount) + blur.astype(rgb.dtype) * amount


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def tone_base(log_y, radius: float = 0.03, eps: float = 0.25, work_side: int = 640):
    """Edge-aware base layer of log luminance (stops): a guided filter with the image as its own guide.

    radius: window half-size as a fraction of the frame diagonal. eps: in stops squared; regions whose
    tone varies by much less than sqrt(eps) stops are smoothed, edges much stronger than that are kept.
    The filter's coefficients are computed on a copy at most `work_side` px long and applied at full
    resolution (fast guided filter), so a 60 MP frame costs about the same as a proxy and the base
    layer still follows full-resolution edges. Returns None for anything that is not a 2-D image.
    """
    if np.ndim(log_y) != 2:
        return None
    h, w = log_y.shape
    g = np.asarray(log_y, dtype=np.float32)
    k = min(1.0, work_side / max(h, w))
    small = cv2.resize(g, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else g
    r = max(1, round(radius * float(np.hypot(*small.shape))))
    mean_i = _box(small, r)
    var_i = _box(small * small, r) - mean_i * mean_i
    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    a, b = _box(a, r), _box(b, r)
    if k < 1:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return (a * g + b).astype(log_y.dtype)


def guided_upsample(src, guide, radius: float = 0.02, eps: float = 0.02, work_side: int = 640):
    """Bring a small map (e.g. depth, 0..1) to the size of `guide` so that its edges follow the
    guide's edges (joint fast guided filter; guide = full-resolution log luminance in stops).

    radius: window half-size as a fraction of the diagonal. eps: in guide units squared.
    """
    h, w = guide.shape
    g = np.asarray(guide, dtype=np.float32)
    k = min(1.0, work_side / max(h, w))
    sw, sh = max(1, round(w * k)), max(1, round(h * k))
    gs = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA) if k < 1 else g
    ps = cv2.resize(np.asarray(src, dtype=np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
    r = max(1, round(radius * float(np.hypot(sh, sw))))
    mean_i, mean_p = _box(gs, r), _box(ps, r)
    a = (_box(gs * ps, r) - mean_i * mean_p) / (_box(gs * gs, r) - mean_i * mean_i + eps)
    b = mean_p - a * mean_i
    a, b = _box(a, r), _box(b, r)
    if k < 1:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(a * g + b, 0.0, 1.0)


def local_contrast(rgb, log_y, base, gain: float):
    """Scale the detail (log luminance minus its edge-aware base) by `gain`; luminance only, so hue and
    colour ratios hold. gain 1 = unchanged. Detail moves are limited to +-1.5 stops."""
    if gain == 1.0 or base is None:
        return rgb
    d = np.clip((gain - 1.0) * (log_y - base), -1.5, 1.5)
    return rgb * np.exp2(d)[..., None]
