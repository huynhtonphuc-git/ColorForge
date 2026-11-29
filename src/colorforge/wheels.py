"""Three-way colour wheels (highlights, midtones, shadows), shared by ChromeForge, CineForge and ReversalForge. NegaForge has the same
tool in negaforge/grade.py (paper log exposure, kept there unchanged).

Each wheel is a hue (0 red, 120 green, 240 blue) and an amount 0..100. It pushes its tonal zone toward that hue as a zero-mean
offset in a log domain (film log exposure, or log2 display light), weighted by a Gaussian window on the pixel's mean log value
about a grey reference. Zone centres, widths and scales are `assumption` (set by eye, like NegaForge's)."""
import numpy as np

KEYS = ("hl_hue", "hl_amt", "mid_hue", "mid_amt", "sh_hue", "sh_amt")
DEFAULTS = {k: 0.0 for k in KEYS}


def hue_vector(deg):
    """Colour of hue `deg` (0 red, 120 green, 240 blue) as a zero-mean RGB direction (unit amplitude)."""
    t = np.radians(deg); return np.array([np.cos(t), np.cos(t - 2 * np.pi / 3), np.cos(t - 4 * np.pi / 3)], np.float32)


def active(g):
    return any(abs(float((g or {}).get(k, 0.0))) > 1e-9 for k in ("hl_amt", "mid_amt", "sh_amt"))


def apply(h, ref, g, zones, scale):
    """h (..., 3) in a log domain where more = lighter. ref: the grey of that domain. zones: dict highlights/midtones/shadows ->
    (centre, width) about ref. scale: log offset at amount 100. Returns h unchanged (same object) when every wheel is at 0."""
    if not active(g):
        return h
    x = h.mean(-1, keepdims=True) - np.float32(ref); out = np.array(h, np.float32, copy=True)
    for z, hk, ak in (("highlights", "hl_hue", "hl_amt"), ("midtones", "mid_hue", "mid_amt"), ("shadows", "sh_hue", "sh_amt")):
        a = float(g.get(ak, 0.0))
        if a:
            c, w = zones[z]; out += np.exp(-0.5 * ((x - np.float32(c)) / np.float32(w)) ** 2) * (np.float32(scale * a / 100) * hue_vector(float(g.get(hk, 0.0))))
    return out
