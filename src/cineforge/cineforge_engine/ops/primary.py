"""Primary (whole-image) operators on scene-referred linear RGB."""
from __future__ import annotations

import numpy as np

from ..color.spaces import RGBSpace


def exposure(rgb, stops: float):
    return np.asarray(rgb) * (2.0 ** stops)


def _signed_pow(x, p):
    return np.sign(x) * np.abs(x) ** p


def cdl(rgb, slope=(1, 1, 1), offset=(0, 0, 0), power=(1, 1, 1), sat: float = 1.0, space: RGBSpace = None):
    """ASC CDL: out = (in * slope + offset) ** power, then saturation about Rec.709 luma.

    The power is sign-preserving so unbounded scene-referred data does not break.
    Saturation uses the working space's own luma weights when `space` is given,
    otherwise the Rec.709 weights the CDL spec names.
    """
    x = np.asarray(rgb)
    x = x * np.asarray(slope, dtype=x.dtype) + np.asarray(offset, dtype=x.dtype)
    x = _signed_pow(x, np.asarray(power, dtype=x.dtype))
    if sat != 1.0:
        w = space.luma if space is not None else np.array([0.2126, 0.7152, 0.0722])
        y = (x @ w.astype(x.dtype))[..., None]
        x = y + (x - y) * sat
    return x


def log_contrast(rgb, contrast: float, pivot: float, space: RGBSpace, channel_mix: float = 0.0):
    """Contrast as a power about a scene-linear pivot (default 0.18 mid grey).

    channel_mix = 0: scale RGB by the luminance gain, so color ratios (hue) are kept.
    channel_mix = 1: apply the power per channel (film-like; shifts saturation).
    """
    x = np.asarray(rgb)
    if contrast == 1.0:
        return x
    y = np.maximum(x @ space.luma.astype(x.dtype), 1e-9)[..., None]
    ratio_mode = x * ((y / pivot) ** (contrast - 1.0))
    if channel_mix == 0.0:
        return ratio_mode
    chan_mode = pivot * _signed_pow(x / pivot, contrast)
    return ratio_mode * (1.0 - channel_mix) + chan_mode * channel_mix


def zone_exposure(rgb, pivot: float, shadows_ev: float, highlights_ev: float, space: RGBSpace,
                  base_stops=None, local: float = 0.0):
    """Exposure by tonal zone, in stops: the shadows and the highlights are placed separately.

    Weights are smooth in stops about the pivot (shadows: full 4 stops under, none at the pivot;
    highlights the mirror), so mid-tones never move. Amounts are limited to +-1.5 stops, which
    keeps the tone curve monotonic (4-stop ramp, smoothstep slope 1.5: needs |ev| < 2.67).
    Luminance gain only, so hue and colour ratios are held.
    base_stops / local: the zone a pixel belongs to is read `local` (0..1) from the edge-aware base
    layer instead of from the pixel itself, so a region moves as a whole and keeps its texture.
    """
    if shadows_ev == 0.0 and highlights_ev == 0.0:
        return np.asarray(rgb)
    x = np.asarray(rgb)
    y = np.maximum(x @ space.luma.astype(x.dtype), 1e-9)
    s = np.log2(y / pivot)
    if base_stops is not None and local > 0.0:
        s = s + local * (base_stops - s)
    t_sh = np.clip(-s / 4.0, 0.0, 1.0)
    t_hi = np.clip(s / 4.0, 0.0, 1.0)
    ev = (float(np.clip(shadows_ev, -1.5, 1.5)) * t_sh * t_sh * (3.0 - 2.0 * t_sh)
          + float(np.clip(highlights_ev, -1.5, 1.5)) * t_hi * t_hi * (3.0 - 2.0 * t_hi))
    return x * np.exp2(ev)[..., None]
