"""Checks of the three-channel engine, the base-frame crop and the toe-safe grey scale (2026-12-17)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src" / "reversalforge"))
import bridge  # noqa: E402
import frame, invert, trichrome as T  # noqa: E402

GREY = dict(gamma=[0.39, 0.52, 0.61], speed=[0.84, 1.0, 1.68])


def _film_grey(H, grey=GREY):
    return np.stack([grey["gamma"][c] * np.log10(1 + grey["speed"][c] * H) for c in range(3)], -1)


def _matrix():
    ssf, _ = invert.camera_ssf("NEX-5R"); light, _ = invert.fit_light(ssf, np.array([0.5, 1.0, 0.6])); return T.matrix(invert.Inverter("fujifilm_400_us", ssf, light))


def test_grey_stays_grey_at_every_exposure_and_base_is_black():
    H = np.geomspace(0.02, 60, 40)[None]; back = T.expose(T.separate(_film_grey(H), _matrix(), GREY), GREY["gamma"][1])
    assert np.allclose(back, H[..., None], rtol=0.02)
    y = T.render(T.expose(T.separate(np.zeros((4, 4, 3), np.float32), _matrix(), GREY), 0.52), dict(ev=0.1, black=0.0, contrast=1.05)); assert y.max() < 1e-6


def test_fit_grey_recovers_a_known_line():
    rng = np.random.default_rng(1); H = 10 ** rng.uniform(-1, 1.5, 60000); D = _film_grey(H) + rng.normal(0, 0.004, (60000, 3))
    g = np.linspace(0.5, 1.1, 5); Hs = 10 ** (g / 0.52) - 1; sun = (_film_grey(Hs) / g[:, None]).mean(0); r = T.fit_grey(D, 0.52, sun, share=1.0)
    t = np.array([0.1, 0.3, 1, 3, 8]); assert np.abs(_film_grey(t, r) - _film_grey(t)).max() < 0.02


def test_frame_grey_needs_a_clear_grey_and_leaves_black():
    rng = np.random.default_rng(2); g = rng.uniform(0.1, 0.8, (200, 300, 1)).astype(np.float32); cast = np.array([0.0, 0.0, 0.05], np.float32); E = g + cast; E[:20] = 0
    out, f, near = T.frame_grey(E); assert near > 0.5 and 0.015 < f[2] <= T.FRAME_CAP and np.all(out[:20] == 0) and np.ptp(out[100], -1).max() < 0.05
    wild = rng.uniform(0.1, 0.8, (200, 300, 3)).astype(np.float32); assert not np.any(T.frame_grey(wild)[1])


def test_tone_rises_and_keeps_mid_grey():
    x = np.linspace(0, 20, 500); y = T.tone(x, T.CONTRAST); assert np.all(np.diff(y) > 0) and y[-1] < 1 and abs(T.tone(np.array(0.18), T.CONTRAST) - 0.18) < 1e-6


def test_trim_edges_cuts_a_holder_line_only():
    rng = np.random.default_rng(3); D = np.full((600, 900, 3), 0.4, np.float32) + rng.normal(0, 0.02, (600, 900, 3)).astype(np.float32); assert frame.trim_edges(D) == (0, 0, 0, 0)
    D[:, :3] += 0.8; t, b, l, r = frame.trim_edges(D); assert (t, b, r) == (0, 0, 0) and 3 <= l <= 6


def test_film_box_finds_the_picture_from_the_holes():
    mm = 20.0; h, w = 620, 800; D = np.zeros((h, w, 3), np.float32); cy = 310; x0 = 40; half = frame.GAP / 2 * mm
    D[int(cy - 12 * mm):int(cy + 12 * mm), x0:x0 + int(36 * mm)] = 0.5
    for x in np.arange(20, w - 45, frame.PITCH * mm):
        D[int(cy - half - 2 * mm):int(cy - half), int(x):int(x + 2.8 * mm)] = -1.2; D[int(cy + half):int(cy + half + 2 * mm), int(x):int(x + 2.8 * mm)] = -1.2
    box = frame.film_box(D, (h, w)); assert box is not None
    # a strong edge leaves up to 0.25 mm of gap in the box; trim_edges then removes it
    y0, y1, a, b = box; c = frame.trim_edges(D[y0:y1, a:b]); y0, y1, a, b = y0 + c[0], y1 - c[1], a + c[2], b - c[3]; assert a > box[2]
    assert all(0 <= s < 1.5 * mm for s in (y0 - (cy - 12 * mm), (cy + 12 * mm) - y1, a - x0, x0 + 36 * mm - b)), (box, c)
