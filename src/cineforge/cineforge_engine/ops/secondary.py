"""Perceptual (Oklab/Oklch) operators: tints, hue-keyed curves, chroma and density."""
from __future__ import annotations

import numpy as np


def _smoothstep(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def luminance_masks(y, pivot: float = 0.18):
    """Soft shadow / mid / highlight masks from scene-linear luminance. They sum to 1."""
    s = np.log2(np.maximum(y, 1e-9) / pivot)
    sh = 1.0 - _smoothstep(s, -3.5, 0.5)
    hi = _smoothstep(s, -0.5, 3.5)
    mid = 1.0 - sh - hi
    return sh, mid, hi


TOE_TAPER_HI = 0.28   # published geometry: Oklab/sRGB gamut cone pinches to C=0 at L=0 (Ottosson 2020);
#                       0.28^3 ~ 0.022 linear (~-3 stops), 1.0 above so midtones (L>=0.28) are untouched


def toe_taper(lum, hi: float = TOE_TAPER_HI):
    """Smooth 0..1 taper from black (L=0) to `hi` so tonal washes never push near-blacks out of gamut."""
    return _smoothstep(lum, 0.0, hi)


def tint(lab, masks, shadows=(0.0, 0.0), mids=(0.0, 0.0), highlights=(0.0, 0.0)):
    """Add a colour wash per tonal zone. Each tint is (hue_degrees, chroma) in Oklch.

    Works at constant lightness: only the a/b plane moves, tapered toward black so pure blacks stay neutral.
    """
    lab = np.array(lab, copy=True)
    toe = toe_taper(lab[..., 0])
    for (hue, chroma), m in zip((shadows, mids, highlights), masks):
        if chroma == 0.0:
            continue
        hr = np.radians(hue)
        w = m * toe * chroma
        lab[..., 1] += w * np.cos(hr)
        lab[..., 2] += w * np.sin(hr)
    return lab


def periodic_curve(points, hue_deg):
    """Smooth periodic curve over hue from (hue, value) knots. No knots -> 0; one knot -> constant."""
    h = np.mod(np.asarray(hue_deg, dtype=np.float64), 360.0)
    pts = sorted((float(a) % 360.0, float(v)) for a, v in points)
    if not pts:
        return np.zeros_like(h)
    if len(pts) == 1:
        return np.full_like(h, pts[0][1])
    hs = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts])
    if np.any(np.diff(hs) <= 0):
        raise ValueError("hue curve knots must have distinct hues")
    hs_e = np.concatenate([hs[-1:] - 360.0, hs, hs[:1] + 360.0])
    vs_e = np.concatenate([vs[-1:], vs, vs[:1]])
    idx = np.clip(np.searchsorted(hs_e, h, side="right") - 1, 0, len(hs_e) - 2)
    t = (h - hs_e[idx]) / (hs_e[idx + 1] - hs_e[idx])
    t = t * t * (3.0 - 2.0 * t)
    return vs_e[idx] * (1.0 - t) + vs_e[idx + 1] * t


def hue_curves(lab, hue_vs_hue=(), hue_vs_sat=(), hue_vs_lum=(), neutral_guard: float = 0.03):
    """Hue-keyed secondaries, the colorist's 'hue vs hue / sat / lum' curves.

    hue_vs_hue: knots (hue, delta_degrees); hue_vs_sat: (hue, delta_fraction, -1..+1 -> -100%..+100%
    chroma); hue_vs_lum: (hue, delta_L in Oklab units). Effects fade out toward neutrals
    (chroma below `neutral_guard`) so greys never pick up a cast.
    """
    if not (hue_vs_hue or hue_vs_sat or hue_vs_lum):
        return lab
    lab = np.asarray(lab)
    lum = lab[..., 0]
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    w = _smoothstep(c, 0.0, neutral_guard)
    h2 = h + periodic_curve(hue_vs_hue, h) * w
    c2 = c * (1.0 + periodic_curve(hue_vs_sat, h) * w)
    l2 = lum + periodic_curve(hue_vs_lum, h) * w
    hr = np.radians(h2)
    return np.stack([l2, c2 * np.cos(hr), c2 * np.sin(hr)], axis=-1)


def chroma_density(lab, chroma: float = 1.0, density: float = 0.0, knee: float = 0.0):
    """Chroma scale at constant lightness and hue, plus 'density': colours darken as they get
    more colourful (a simple subtractive-style behaviour). density = 0 disables it.

    `knee` > 0 compresses chroma smoothly toward that ceiling (c -> knee * tanh(c / knee)), after
    the gain: weak colours keep the gain, strong ones are held back, so a frame can be made rich
    without any single colour going garish.
    """
    if chroma == 1.0 and density == 0.0 and knee == 0.0:
        return lab
    lab = np.array(lab, copy=True)
    c = np.hypot(lab[..., 1], lab[..., 2])
    c2 = c * chroma
    if knee > 0.0:
        c2 = knee * np.tanh(c2 / knee)
    k = c2 / np.maximum(c, 1e-9)
    lab[..., 1] *= k
    lab[..., 2] *= k
    if density != 0.0:
        lab[..., 0] = lab[..., 0] * (1.0 - density * c2)
    return lab


def highlight_desat(lab, hi_mask, amount: float = 0.0):
    """Pull chroma down in the highlight zone (amount 0..1)."""
    if amount == 0.0:
        return lab
    lab = np.array(lab, copy=True)
    k = 1.0 - amount * hi_mask
    lab[..., 1] *= k
    lab[..., 2] *= k
    return lab


def skin_band_mask(lab, hue_range=(20.0, 80.0), chroma_range=(0.03, 0.18), lightness_range=(0.3, 0.92), feather: float = 0.25):
    """HEURISTIC skin-like mask from Oklch hue, chroma and lightness bands.

    A placeholder until semantic masks (face parsing) arrive in the analysis layer. It will also
    catch skin-coloured non-skin (wood, sand); real masks should replace it for portraits.
    Returns 0..1 with soft edges (`feather` is the fraction of each band used as a soft ramp).
    """
    lab = np.asarray(lab)
    lum = lab[..., 0]
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0

    def band(x, lo, hi):
        edge = (hi - lo) * feather
        return _smoothstep(x, lo, lo + edge) * (1.0 - _smoothstep(x, hi - edge, hi))

    return band(h, *hue_range) * band(c, *chroma_range) * band(lum, *lightness_range)


def palette_map(lab, anchors=(), pull: float = 0.0, off_desat: float = 0.0, sigma: float = 45.0,
                neutral_guard: float = 0.03, reach: float = 55.0):
    """Pull hues toward a palette and desaturate what stays off-palette.

    anchors: Oklch hue angles (degrees) of the palette. Each pixel hue moves by `pull` (0..1) times
    a Gaussian-weighted mean of its signed distances to the anchors, so a hue midway between two
    anchors does not jump. `off_desat` (0..1) removes chroma from hues that end up far (20..90 deg)
    from every anchor. Lightness is untouched; neutrals (chroma < neutral_guard) fade out of both.
    The pull fades out between `reach` and 2 x `reach` degrees from the nearest anchor, so there is
    no discontinuity opposite a single anchor and no hue is carried across the wheel.
    """
    if len(anchors) == 0 or (pull == 0.0 and off_desat == 0.0):
        return lab
    lab = np.asarray(lab)
    lum = lab[..., 0]
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    a = np.asarray(anchors, dtype=np.float64) % 360.0
    d = (a - h[..., None] + 180.0) % 360.0 - 180.0
    w = np.exp(-0.5 * (d / sigma) ** 2) + 1e-6
    delta = (w * d).sum(-1) / w.sum(-1)
    # Only hues near an anchor are pulled. A hue far from every anchor is NOT dragged across the
    # wheel (that turned a red roof purple under a blue anchor); it stays and off_desat greys it.
    near = np.abs(d).min(-1)
    delta = delta * (1.0 - _smoothstep(near, reach, 2.0 * reach))
    g = _smoothstep(c, 0.0, neutral_guard)
    h2 = h + pull * delta * g
    dmin = np.abs((a - h2[..., None] + 180.0) % 360.0 - 180.0).min(-1)
    c2 = c * (1.0 - off_desat * g * _smoothstep(dmin, 20.0, 90.0))
    hr = np.radians(h2)
    return np.stack([lum, c2 * np.cos(hr), c2 * np.sin(hr)], axis=-1)


def _hue_window(h, centre, width):
    """Smooth 0..1 window on the hue circle: 1 at `centre`, 0 beyond `width` degrees away."""
    d = np.abs((h - centre + 180.0) % 360.0 - 180.0)
    return 1.0 - _smoothstep(d, 0.0, width)


# Luminance-dependent hue drift. DIRECTIONS are sourced (OpenDRT parameter notes; Juan Melara on
# print stock: red and green move toward yellow, blue toward cyan as intensity rises). The
# MAGNITUDES below are assumptions: no colorist publishes degrees.
#   (centre hue, window half-width, degrees of shift at full intensity)   Oklch degrees
HUE_DRIFT = (
    (22.0, 26.0, +12.0),     # red    -> orange   (window ends before the skin band centre, ~50)
    (140.0, 45.0, -10.0),    # green  -> olive (was -18: sunlit grass went mustard, round 8)
    (262.0, 40.0, -16.0),    # blue   -> cyan / teal
)


def hue_drift(lab, stops, amount: float = 0.0, base: float = 0.35, neutral_guard: float = 0.03):
    """Hue moves with intensity, the way a print-style look transform behaves.

    stops: scene luminance in stops about the grade pivot. The shift is `base` of its full size in
    the deep shadows and reaches full size about 2.5 stops over the pivot. Lightness and chroma
    are untouched; neutrals fade out.
    """
    if amount == 0.0:
        return lab
    lab = np.asarray(lab)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    rise = base + (1.0 - base) * _smoothstep(stops, -2.0, 2.5)
    dh = np.zeros_like(h)
    for centre, width, deg in HUE_DRIFT:
        dh = dh + deg * _hue_window(h, centre, width)
    hr = np.radians(h + amount * dh * rise * _smoothstep(c, 0.0, neutral_guard))
    return np.stack([lab[..., 0], c * np.cos(hr), c * np.sin(hr)], axis=-1)


SKIN_HUE = 50.0   # Oklch degrees. Assumption pending verification: computed by the research pass from
#                   Xiao et al. 2017 facial CIELAB means (faces of four groups span h ~46-53).


def skin_compress(lab, amount: float = 0.0, centre: float = SKIN_HUE, width: float = 32.0):
    """Gather hues around the skin axis toward it (hue map with slope < 1 inside the band).

    What colorists do with Hue-vs-Hue instead of keying skin: neighbouring reds and yellows move a
    few degrees toward the skin hue, so blotchy red and sallow yellow skin land together. At
    `amount` 0.3 a hue 16 degrees off moves about 2.5 degrees. Acts on every colour in the band.
    """
    if amount == 0.0:
        return lab
    lab = np.asarray(lab)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    d = (centre - h + 180.0) % 360.0 - 180.0
    hr = np.radians(h + amount * d * _hue_window(h, centre, width))
    return np.stack([lab[..., 0], c * np.cos(hr), c * np.sin(hr)], axis=-1)


def tonal_saturation(lab, stops, shadows: float = 0.0, highlights: float = 0.0):
    """Saturation lives in the mid-tones: chroma rolls off toward black and toward white.

    shadows / highlights: fraction of chroma removed at the far end of each roll-off (0..1).
    A highlight value of 0.2 corresponds to the one published figure (Cullen Kelly: Lum-vs-Sat top
    point about 0.8); the shape and the shadow side are assumptions.
    """
    if shadows == 0.0 and highlights == 0.0:
        return lab
    lab = np.array(lab, copy=True)
    k = 1.0 - shadows * (1.0 - _smoothstep(stops, -6.0, -2.0)) - highlights * _smoothstep(stops, 1.0, 3.5)
    lab[..., 1] *= k
    lab[..., 2] *= k
    return lab


def light_mask(lab, stops, tone=(0.5, 2.5), chroma=(0.03, 0.09)):
    """0..1 mask of light sources and what they light: clearly brighter than the grade pivot AND
    coloured. A colour mask keyed on tone and chroma together, with soft edges on both."""
    c = np.hypot(lab[..., 1], lab[..., 2])
    return _smoothstep(stops, *tone) * _smoothstep(c, *chroma)


def skin_not_light(lab, stops):
    """Skin-coloured AND not a light source. Orange signs, sodium lamps and lit wood share skin's hue;
    they are bright and coloured relative to the frame, which skin under the same light is not."""
    return skin_band_mask(lab) * (1.0 - light_mask(lab, stops))


def light_split(lab, stops, anchors=(), pull: float = 0.0, boost: float = 0.0, ambient=(0.0, 0.0),
                ambient_desat: float = 0.0, reach: float = 70.0, ambient_mid=(0.0, 0.0),
                ambient_high=(0.0, 0.0)):
    """Grade the lights and the ambient separately (night scenes with real light sources).

    Lights (see light_mask): hues gather toward the nearest of `anchors` by `pull`, and chroma is
    raised by `boost`, so signs and lamps become a small set of strong colours.
    Ambient (everything else): chroma is reduced by `ambient_desat` and a wash `ambient` =
    (hue, chroma) is added, strongest in the shadows and gone 3 stops over the pivot, so the dark
    of the frame takes one colour and the lights stand off it. Lightness is untouched.
    With `ambient_mid` / `ambient_high` the wash becomes three washes by tonal zone (shadows,
    mids, highlights; same soft zones as the tints): the tonal colour separation of a palette
    design, applied to the ambient only so the lights keep their own colours.
    """
    zoned = ambient_mid[1] != 0.0 or ambient_high[1] != 0.0
    if ((not len(anchors) or pull == 0.0) and boost == 0.0 and ambient[1] == 0.0 and ambient_desat == 0.0
            and not zoned):
        return lab
    lab = np.asarray(lab)
    emit = light_mask(lab, stops)
    out = np.array(lab, copy=True)
    if len(anchors) and pull != 0.0:
        moved = palette_map(lab, anchors, pull, 0.0, sigma=30.0, reach=reach)
        out[..., 1:] = lab[..., 1:] + (moved[..., 1:] - lab[..., 1:]) * emit[..., None]
    gain = (1.0 + boost * emit) * (1.0 - ambient_desat * (1.0 - emit))
    out[..., 1] *= gain
    out[..., 2] *= gain
    if zoned:
        toe = toe_taper(lab[..., 0])
        sh = 1.0 - _smoothstep(stops, -3.5, 0.5)
        hi = _smoothstep(stops, -0.5, 3.5)
        for (hue, chroma), m in ((ambient, sh), (ambient_mid, 1.0 - sh - hi), (ambient_high, hi)):
            if chroma != 0.0:
                w = (1.0 - emit) * m * toe * chroma
                out[..., 1] += w * np.cos(np.radians(hue))
                out[..., 2] += w * np.sin(np.radians(hue))
    elif ambient[1] != 0.0:
        toe = toe_taper(lab[..., 0])
        w = (1.0 - emit) * (1.0 - _smoothstep(stops, 0.0, 3.0)) * toe * ambient[1]
        hr = np.radians(ambient[0])
        out[..., 1] += w * np.cos(hr)
        out[..., 2] += w * np.sin(hr)
    return out
