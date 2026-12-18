"""Adaptive roll analysis (adapt.py) and the roll grey line from frame votes (trichrome.grey_points, sun_ratio, fit_line)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "reversalforge")]
import adapt, trichrome as T

GAMMA, SPEED, G_G = [0.39, 0.52, 0.62], [0.85, 1.0, 1.6], 0.52


def _roll(n=12, seed=0, grey=0.5):
    """Frames of a film with a known grey line: each frame has `grey` share of grey pixels at random exposures, the rest coloured."""
    r = np.random.default_rng(seed); out = []
    for _ in range(n):
        H = 10 ** r.uniform(-1.6, 1.5, (90, 120)); c = np.ones((90, 120, 3)); m = r.random((90, 120)) > grey
        c[m] = 10 ** r.uniform(-0.25, 0.25, (int(m.sum()), 3)); He = H[..., None] * c
        D = np.stack([GAMMA[k] * np.log10(1 + SPEED[k] * He[..., k]) for k in range(3)], -1); out.append((D + r.normal(0, 0.004, D.shape)).astype(np.float32))
    return out


def test_grey_points_recover_the_line():
    fr = _roll(); G, RB, V = T.grey_points(fr, step=1); sun = T.sun_ratio(G, RB, V, len(fr)); line = T.fit_line(G, RB, G_G, sun, share=1.0)
    Hp = 10 ** (G / G_G) - 1
    for i, c in enumerate((0, 2)):  # the band points: within a histogram bin or two of the true line
        assert np.abs(RB[:, i] - GAMMA[c] * np.log10(1 + SPEED[c] * Hp)).max() < 0.02
    Hh = 10 ** (np.linspace(0.03, 0.6, 8) / G_G) - 1  # the fit, below the densest data (past it the line follows the sunlit-white anchors)
    for c in (0, 2):
        want = GAMMA[c] * np.log10(1 + SPEED[c] * Hh); got = line["gamma"][c] * np.log10(1 + line["speed"][c] * Hh)
        assert np.abs(got - want).max() < 0.03


def test_one_frame_cannot_outvote_the_roll():
    fr = _roll(10); big = np.tile(fr[0], (3, 3, 1)); big[..., 2] += 0.15  # one large frame, all of it bluish (sky)
    G0, RB0, _ = T.grey_points(fr, step=1); G1, RB1, _ = T.grey_points(fr + [big], step=1)
    n = min(len(G0), len(G1)); assert np.abs(RB1[:n, 1] - RB0[:n, 1]).max() < 0.03


def test_thin_roll_gives_no_sun():
    G = np.array([0.05, 0.1, 0.2]); assert T.sun_ratio(G, np.c_[G * 0.7, G * 1.3], np.array([9, 9, 9]), 9) is None


def test_kind_of():
    col = _roll(6); base = [0.34, 0.16, 0.10]
    assert adapt.kind_of(col, base)[0] == "colour_negative"
    assert adapt.kind_of(col, [0.85, 0.84, 0.82])[0] == "clear_negative"
    bw = [np.repeat(D[..., 1:2], 3, -1) * np.array([1.0, 1.0, 1.04], np.float32) + np.random.default_rng(1).normal(0, 0.004, D.shape).astype(np.float32) for D in col]
    assert adapt.kind_of(bw, [0.8, 0.8, 0.78])[0] == "bw_negative"
    slide = [D - 2.0 for D in col]  # a slide's picture is clearer than its black rebate
    assert adapt.kind_of(slide, [0.02, 0.02, 0.02])[0] == "slide"


def test_bw_line_moves_together():
    line = adapt.grey_line(dict(kind="bw_negative", grey=dict(G=[0.1, 0.2, 0.3], RB=[[0.1, 0.1]] * 3), sun=[1, 1, 1]), 0.6)
    assert line["gamma"] == [0.6] * 3 and line["speed"] == [1.0] * 3
