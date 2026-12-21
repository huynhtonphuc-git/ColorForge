"""Adaptive Tri-Chrome (adaptive_trichrome.py): per-frame veil floor, grey ridge, colour noise, print contrast. Synthetic
frames only (no scans in the tests)."""
import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src" / "reversalforge"), str(ROOT / "src" / "colorforge")]
import adaptive_trichrome as A  # noqa: E402
import trichrome as T  # noqa: E402

AXIS = T.DEFAULT_ILLUM_AXIS


def _scene(seed=0, h=280, w=420):
    """Grey world with dark corners, a mid grey wall and a saturated red patch."""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    Y = 0.02 + 0.6 * (0.5 + 0.5 * np.sin(6 * x) * np.cos(4 * y)) ** 2
    S = np.repeat(Y[..., None], 3, -1)
    S[100:180, 150:260] = [0.30, 0.04, 0.03]          # red object: its colour sits above its own black
    S[: h // 4, : w // 4] = 0.003                     # dark region (true black)
    return (S * (1 + 0.01 * r.standard_normal(S.shape))).astype(np.float32)


def _uv(p):
    p = np.maximum(p, 1e-6); return np.log10(p[..., 0] / p[..., 1]), np.log10(p[..., 2] / p[..., 1])


def test_pink_veil_is_removed_but_the_red_object_keeps_its_colour():
    S0 = _scene(); veil = np.array([0.020, 0.006, 0.014], np.float32)   # pink flare/leak over the whole frame
    m = A.FrameModel(S0 + veil, AXIS, light=False)
    S = np.maximum(m.scene(S0 + veil), 0)
    blk = S[5:60, 5:90].mean((0, 1)); assert np.ptp(blk) < 0.25 * np.ptp(veil), blk       # the black point is neutral again
    u, v = _uv(S[120:160, 170:240].mean((0, 1))); u0, v0 = _uv(S0[120:160, 170:240].mean((0, 1)))
    assert u0 - 0.1 < u < u0 + 0.3                                                          # the red stays red: not pulled toward grey


def test_ridge_acts_by_luminance_only_and_keeps_luminance():
    S = _scene(1); S2 = S * np.array([1.25, 1.0, 0.85], np.float32)      # warm cast on every tone
    info = A.neutral_ridge(S2); out = A.apply_ridge(S2, info)
    assert np.allclose(out @ T.LUM, S2 @ T.LUM, rtol=1e-4, atol=1e-6)
    wall = out[200:260, 300:400].mean((0, 1)); assert np.ptp(np.log10(wall)) < 0.04, wall     # greys back to grey
    a = A.apply_ridge(S2[:1, :5], info); b = A.apply_ridge(S2, info)[:1, :5]; assert np.allclose(a, b)  # per pixel: no spatial spread


def test_chroma_denoise_keeps_luminance_and_colour_edges():
    r = np.random.default_rng(2); S = np.full((200, 200, 3), 0.2, np.float32); S[:, 100:] = [0.30, 0.12, 0.05]
    N = (S * (1 + 0.08 * r.standard_normal(S.shape))).astype(np.float32)
    out, info = A.chroma_denoise(N, 200 / 36000.0)
    assert np.allclose(out @ T.LUM, np.maximum(N @ T.LUM, 0), rtol=0.02, atol=1e-3)
    c = lambda p: np.log10(p[..., 0] / p[..., 1]).std()
    assert c(out[:, 10:90]) < 0.5 * c(N[:, 10:90])                                         # colour noise down
    assert abs(_uv(out[:, 103:110].mean((0, 1)))[0] - _uv(S[0, 150])[0]) < 0.05            # edge kept, no bleed of grey into it


def test_print_contrast_keeps_colour_and_reuses_the_preview_range():
    S = _scene(3); p3 = T.render(S, T.meter(S, adaptive=True))
    rng = A.contrast_range(S); a, _ = A.print_contrast(p3, 420 / 36000.0, S=S); b, _ = A.print_contrast(p3, 420 / 36000.0, S=S, rng=rng)
    assert np.allclose(a, b, atol=1e-6)
    m = (p3.min(-1) > 0.02) & (a.max(-1) < 0.98)
    r0, r1 = p3[m] / p3[m].sum(-1, keepdims=True), a[m] / a[m].sum(-1, keepdims=True); assert np.abs(r0 - r1).max() < 1e-4   # chromaticity unchanged
    Y = a @ T.LUM; assert np.percentile(Y, 99) > 0.6 and np.percentile(Y, 1) < 0.02                                       # full range


def test_no_learned_parts():
    """The positive path imports only numpy, OpenCV and the physical trichrome model, and holds no fitted look."""
    tree = ast.parse((ROOT / "src" / "reversalforge" / "adaptive_trichrome.py").read_text(encoding="utf-8"))
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods <= {"__future__", "cv2", "numpy", "trichrome"}, mods
    rs = (ROOT / "src" / "reversalforge" / "rstudio.py").read_text(encoding="utf-8"); assert "cinema_flat" not in rs and "ATC." in rs
