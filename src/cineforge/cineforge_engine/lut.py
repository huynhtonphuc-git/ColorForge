"""3D LUT export (.cube) with a log shaper.

A 3D LUT needs 0..1 input, so scene-linear values pass through a fixed log shaper first.
Apply `shaper_encode` to scene-linear values before sampling the LUT, or load the LUT in a tool
that applies the same shaper. Only the global part of a grade can be baked (no masks).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .color.spaces import WORKING, RGBSpace
from .pipeline import GradeParams, render

SHAPER_LO_STOPS = -8.0  # relative to 0.18 grey
SHAPER_HI_STOPS = 8.0
_FLOOR = 2.0 ** -24


def shaper_encode(x):
    s = np.log2(np.maximum(x, _FLOOR) / 0.18)
    return np.clip((s - SHAPER_LO_STOPS) / (SHAPER_HI_STOPS - SHAPER_LO_STOPS), 0.0, 1.0)


def shaper_decode(y):
    return 0.18 * 2.0 ** (SHAPER_LO_STOPS + np.asarray(y) * (SHAPER_HI_STOPS - SHAPER_LO_STOPS))


def build_lut(p: GradeParams, size: int = 65, working: RGBSpace = WORKING) -> np.ndarray:
    """Sample the full grade+render on a size^3 grid. Index order: lut[r, g, b] -> display RGB."""
    g = np.linspace(0.0, 1.0, size)
    r, gg, b = np.meshgrid(g, g, g, indexing="ij")
    grid = np.stack([r, gg, b], axis=-1).reshape(-1, 3)
    out = render(shaper_decode(grid), p, working)
    return out.reshape(size, size, size, 3)


def write_cube(path, lut: np.ndarray, title: str = "CineForge") -> None:
    n = lut.shape[0]
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {n}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    # .cube order: red varies fastest, then green, then blue
    for bi in range(n):
        for gi in range(n):
            for ri in range(n):
                v = lut[ri, gi, bi]
                lines.append(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_cube(path) -> np.ndarray:
    n = None
    vals = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t or t.startswith("#") or t.startswith("TITLE") or t.startswith("DOMAIN"):
            continue
        if t.startswith("LUT_3D_SIZE"):
            n = int(t.split()[1])
            continue
        vals.append([float(v) for v in t.split()])
    arr = np.array(vals).reshape(n, n, n, 3)  # [b, g, r]
    return np.transpose(arr, (2, 1, 0, 3))      # -> [r, g, b]


def apply_lut3d(img, lut: np.ndarray) -> np.ndarray:
    """Trilinear sampling. img values are LUT inputs in 0..1, shape (..., 3)."""
    img = np.asarray(img, dtype=np.float64)
    n = lut.shape[0]
    pos = np.clip(img, 0.0, 1.0) * (n - 1)
    i0 = np.minimum(np.floor(pos).astype(int), n - 2)
    f = pos - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    out = 0.0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (fr if dr else 1 - fr) * (fg if dg else 1 - fg) * (fb if db else 1 - fb)
                out = out + w * lut[r0 + dr, g0 + dg, b0 + db]
    return out
