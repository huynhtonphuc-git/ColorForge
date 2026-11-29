"""Display rendering: scene-referred linear -> display-encoded.

Tonescale: the ACES 2.0 curve form (Academy, Apache-2.0; constants g = 1.15 and flare t1 = 0.04 as
published in Lib.Academy.Tonescale.ctl), applied to luminance so hue is held. Two things differ
from ACES and both are deliberate:
  * `peak_in`, the scene value that reaches display white, is a parameter set from the photo's
    real headroom (see `scene_white`). ACES sizes its shoulder for cinema cameras (white at 128x
    grey-relative); a photo whose sensor clips 3-4 stops over grey would leave its whites grey.
  * `mid_out`, where scene 0.18 lands, is a parameter (ACES SDR uses 0.10; photographs on a
    desktop display are conventionally near 0.18; looks choose something in between).
The flare term f^2 / (f + t1) deepens the toe instead of lifting black, so blacks stay black.

Path to white: chroma is reduced as the *display* luminance approaches peak (not by scene
exposure), so bright colours keep their colour until the curve actually compresses them and
clipped highlights arrive at clean white. Then Oklch gamut mapping into the output space.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .color.gamut import gamut_map_oklch
from .color.spaces import SPACES, WORKING, RGBSpace, convert, from_oklab, srgb_oetf, to_oklab
from .ops.secondary import _smoothstep

FLARE = 0.04        # ACES 2.0 t_1 (datasheet: aces-core Lib.Academy.Tonescale.ctl)


@dataclass
class DisplayParams:
    contrast: float = 1.15         # ACES 2.0 g: exponent of the curve (datasheet value 1.15 = neutral)
    peak_in: float = 16.0          # scene value that maps to display white
    mid_out: float = 0.18          # display-linear value that scene 0.18 maps to
    highlight_desat: float = 1.0   # 0..1, how completely colour gives way to white at display peak
    white_desat_start: float = 0.55  # display-linear luminance where the path to white begins
    output_space: str = "srgb"     # "srgb" or "display-p3"
    white_out: float = 1.0         # display-linear level of peak white
    black_out: float = 0.0         # display-linear floor under black


@lru_cache(maxsize=256)
def _solve(g: float, peak_in: float, mid_out: float, grey: float):
    """ACES 2.0 tonescale constants (s_2, m_2) for display peak 1.0, generalised to any white and
    grey target. ACES's closed form for the grey scale w_2 is exact only near its own operating
    point, so w_2 is found by bisection: y(grey) = mid_out exactly, y(peak_in) = 1 by construction.
    """
    t1 = FLARE
    m1 = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t1))
    r = peak_in / m1

    def at_grey(w2):
        m2 = m1 / (r / (r + w2)) ** g
        f = m2 * (grey / (grey + w2 * m1)) ** g
        return f * f / (f + t1), w2 * m1, m2

    lo, hi = 1e-6, 1e4                       # y(grey) falls as w2 grows
    if not (at_grey(lo)[0] > mid_out > at_grey(hi)[0]):
        raise ValueError("display params cannot satisfy mid_out with this contrast and peak_in")
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if at_grey(mid)[0] > mid_out:
            lo = mid
        else:
            hi = mid
    _, s2, m2 = at_grey(math.sqrt(lo * hi))
    return s2, m2


def _constants(p: DisplayParams, grey: float = 0.18):
    return _solve(float(p.contrast), float(p.peak_in), float(p.mid_out), float(grey))


def tonescale(x, p: DisplayParams, grey: float = 0.18):
    """Scene-linear luminance -> display-linear 0..1. y(0) = 0, y(grey) = mid_out, y(peak_in) = 1."""
    s2, m2 = _constants(p, grey)
    x = np.minimum(np.maximum(x, 0.0), p.peak_in)
    f = m2 * (x / (x + s2)) ** p.contrast
    return np.minimum(f * f / (f + FLARE), 1.0)


def scene_white(rgb, working: RGBSpace = WORKING, lo: float = 1.0, hi: float = 64.0) -> float:
    """The photo's own white: its 99.5th-percentile luminance, kept inside [lo, hi].

    Use as `peak_in` so the shoulder is sized to the headroom the camera actually recorded.
    """
    y = np.asarray(rgb).reshape(-1, 3) @ working.luma
    return float(min(max(np.percentile(y, 99.5), lo), hi))


def render_display(rgb_work, p: DisplayParams, working: RGBSpace = WORKING):
    """Scene-referred linear (working space) -> display-encoded floats in [0, 1]."""
    x = np.asarray(rgb_work)
    y_in = np.maximum(x @ working.luma.astype(x.dtype), 1e-9)
    y_t = tonescale(y_in, p)
    y_out = p.black_out + (p.white_out - p.black_out) * y_t
    scaled = x * (y_out / y_in)[..., None]
    if p.highlight_desat > 0.0:
        k = p.highlight_desat * _smoothstep(y_t, p.white_desat_start, 1.0)
        m = k > 0.0
        if np.any(m):                              # in Oklab, so the path to white holds hue
            lab = to_oklab(scaled[m], working)
            lab[..., 1:] *= (1.0 - k[m])[..., None]
            scaled = np.array(scaled, copy=True)
            scaled[m] = from_oklab(lab, working)
    out_space = SPACES[p.output_space]
    lin = convert(scaled, working, out_space)
    lin = gamut_map_oklch(lin, out_space)
    return srgb_oetf(lin)
