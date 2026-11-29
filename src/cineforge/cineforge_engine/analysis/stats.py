"""Image analysis: measure the tone and colour a photo already has.

Everything here only MEASURES. Nothing changes pixels. Input is scene-referred linear RGB in the
working space; tone is reported in stops relative to 18% grey, colour in Oklch.

The thresholds (what counts as "dark", "haze", "sky") are first-pass engineering values. They are
not yet validated on real photographs; see docs/BUILD_PLAN.md, milestone M2.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from ..color.spaces import WORKING, RGBSpace, to_oklab
from ..ops.secondary import _smoothstep, luminance_masks, skin_band_mask

HUE_BINS = 36
WARM_ARC = (20.0, 110.0)    # Oklch: red-orange-yellow
COOL_ARC = (190.0, 280.0)   # cyan-blue
SKY_ARC = (215.0, 275.0)


def make_proxy(rgb, long_side: int = 384):
    """Area-averaged small copy for analysis and for the planner's feedback loop."""
    h, w = rgb.shape[:2]
    k = long_side / max(h, w)
    if k >= 1.0:
        return np.asarray(rgb, dtype=np.float64)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    return cv2.resize(np.asarray(rgb, dtype=np.float32), size, interpolation=cv2.INTER_AREA).astype(np.float64)


def _arc(h, lo, hi):
    return (h >= lo) & (h < hi)


@dataclass
class ImageStats:
    # tone, in stops relative to 18% grey
    stops: dict = field(default_factory=dict)        # percentiles p1 p5 p25 p50 p75 p95 p99
    median: float = 0.0
    spread: float = 0.0                              # p95 - p5
    dark_frac: float = 0.0                           # below -3 stops
    bright_frac: float = 0.0                         # above +2 stops
    zone_frac: tuple = (0.0, 0.0, 0.0)               # shadow / mid / highlight share (zones around the median)
    zone_ab: tuple = ((0.0, 0.0),) * 3               # mean Oklab (a, b) per zone
    local_contrast: float = 0.0                      # mean |stops - blurred stops|
    haze: float = 0.0                                # 0..1: lifted blacks AND compressed range
    # colour, Oklch
    mean_chroma: float = 0.0
    chroma_p95: float = 0.0
    neutral_frac: float = 0.0                        # chroma < 0.02
    hue_hist: list = field(default_factory=list)     # chroma-weighted, HUE_BINS bins, sums to 1 (or all 0)
    hue_conc: float = 0.0                            # 0 = hues all around the wheel, 1 = one hue
    mean_hue: float = 0.0
    dominant_hues: list = field(default_factory=list)  # [(hue_deg, share)], up to 3
    warm_frac: float = 0.0                           # share of colour energy in the warm arc
    cool_frac: float = 0.0
    neutral_rgb: tuple | None = None                 # luma-normalised mean of near-neutral pixels (white-balance cast)
    # content heuristics (no semantic model yet)
    sky_frac: float = 0.0
    skin_frac: float = 0.0
    # light sources: clearly brighter than the key AND coloured (signs, lamps, their reflections)
    light_frac: float = 0.0
    subject_key: float = 0.0                         # tone (stops) where the frame's interest is: see analyze
    subject_warmth: float = 0.0                      # warmth (skin axis) of the brightest non-sky quarter
    light_variety: float = 0.0                       # effective number of hue families among the lights (1..12)
    light_hue_hist: list = field(default_factory=list)   # chroma-weighted, HUE_BINS bins, sums to 1

    def features(self) -> dict:
        """Flat 0..1-ish (or stops) features used by style affinity scoring."""
        return {
            "key": self.median, "spread": self.spread, "dark_frac": self.dark_frac,
            "bright_frac": self.bright_frac, "haze": self.haze, "local_contrast": self.local_contrast,
            "mean_chroma": self.mean_chroma, "chroma_p95": self.chroma_p95,
            "neutral_frac": self.neutral_frac, "hue_conc": self.hue_conc,
            "warm_frac": self.warm_frac, "cool_frac": self.cool_frac,
            "warm_cool_mix": 2.0 * min(self.warm_frac, self.cool_frac),
            "sky_frac": self.sky_frac, "skin_frac": self.skin_frac, "light_frac": self.light_frac, "subject_warmth": self.subject_warmth, "light_variety": self.light_variety,
        }

    def to_dict(self) -> dict:
        return asdict(self)


def analyze(rgb, working: RGBSpace = WORKING) -> ImageStats:
    """Measure a (proxy-sized) scene-linear image. Call make_proxy() first for large images."""
    x = np.asarray(rgb, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("expected an (H, W, 3) image")
    # Black bars are not part of the scene (a 16:9 crop stored in a 3:2 RAW measured an 11-stop
    # range and flattened the grade). Drop edge rows / columns that are black across their length.
    y0 = x @ working.luma
    floor = 0.004 * float(np.median(y0))
    rows, cols = np.where(y0.max(axis=1) > floor)[0], np.where(y0.max(axis=0) > floor)[0]
    if len(rows) and len(cols) and (len(rows) < x.shape[0] or len(cols) < x.shape[1]):
        x = x[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    y = np.maximum(x @ working.luma, 1e-9)
    st = np.clip(np.log2(y / 0.18), -10.0, 8.0)
    q = np.percentile(st, [1, 5, 25, 50, 75, 95, 99])
    s = ImageStats()
    s.stops = {k: float(v) for k, v in zip(("p1", "p5", "p25", "p50", "p75", "p95", "p99"), q)}
    s.median, s.spread = float(q[3]), float(q[5] - q[1])
    s.dark_frac, s.bright_frac = float((st < -3.0).mean()), float((st > 2.0).mean())

    sig = max(x.shape[:2]) / 40.0
    s.local_contrast = float(np.abs(st - cv2.GaussianBlur(st, (0, 0), sig)).mean())
    # haze = blacks lifted well off the floor (relative to key so bright scenes stay exposure-invariant)
    # AND a compressed range AND little local contrast
    lifted = float(_smoothstep(q[0] - s.median, -2.5, -1.2))
    flat = float(np.clip(1.0 - (s.spread - 2.0) / 3.0, 0.0, 1.0))
    soft = float(np.clip(1.0 - (s.local_contrast - 0.12) / 0.25, 0.0, 1.0))
    s.haze = float((lifted * flat * soft) ** (1.0 / 3.0)) if lifted * flat * soft > 0 else 0.0

    lab = to_oklab(x, working)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    s.mean_chroma, s.chroma_p95 = float(c.mean()), float(np.percentile(c, 95))
    s.neutral_frac = float((c < 0.02).mean())

    zones = luminance_masks(y, 0.18 * 2.0 ** s.median)
    s.zone_frac = tuple(float(m.mean()) for m in zones)
    s.zone_ab = tuple(
        (float((lab[..., 1] * m).sum() / max(m.sum(), 1e-9)), float((lab[..., 2] * m).sum() / max(m.sum(), 1e-9)))
        for m in zones
    )

    # sky: blue upper area, or bright, colourless, smooth upper area. A coloured smooth upper sky
    # (sunset/dusk) is also excluded from lights and ground without triggering blue-sky desaturation.
    upper = np.arange(x.shape[0])[:, None] < 0.55 * x.shape[0]
    gy, gx = np.gradient(st)
    grad = np.hypot(gy, gx)
    smooth = np.abs(gy) < 0.05
    sky = upper & ((_arc(h, *SKY_ARC) & (c > 0.02)) | ((c < 0.03) & (y > np.percentile(y, 80)) & smooth))
    sky_smooth = upper & (y > np.percentile(y, 75)) & (grad < 0.06)
    sky_mask = sky | sky_smooth
    lit = (st > s.median + 1.5) & (c > 0.05) & ~sky_mask
    s.light_frac = float(lit.mean())
    if lit.any():
        lh, _ = np.histogram(h[lit], bins=HUE_BINS, range=(0.0, 360.0), weights=c[lit])
        s.light_hue_hist = [float(v) for v in lh / max(float(lh.sum()), 1e-9)]
        # exp(entropy) over twelve 30-degree sectors: one hue ~1-2, a warm/cool pair ~2-4, signage 5+
        sec = np.asarray(s.light_hue_hist).reshape(12, -1).sum(1)
        sec = sec[sec > 0]
        s.light_variety = float(np.exp(-(sec * np.log(sec)).sum()))

    wgt = c * _smoothstep(c, 0.01, 0.03)          # colour energy; noise in near-greys is ignored
    total = float(wgt.sum())
    if total > 1e-6 * wgt.size:
        hist, _ = np.histogram(h, bins=HUE_BINS, range=(0.0, 360.0), weights=wgt)
        hist = hist / total
        s.hue_hist = [float(v) for v in hist]
        hr = np.radians(h)
        cx, sx = float((wgt * np.cos(hr)).sum() / total), float((wgt * np.sin(hr)).sum() / total)
        s.hue_conc, s.mean_hue = float(np.hypot(cx, sx)), float(np.degrees(np.arctan2(sx, cx)) % 360.0)
        s.warm_frac = float(wgt[_arc(h, *WARM_ARC)].sum() / total)
        s.cool_frac = float(wgt[_arc(h, *COOL_ARC)].sum() / total)
        sm = 0.25 * np.roll(hist, 1) + 0.5 * hist + 0.25 * np.roll(hist, -1)
        peaks = [i for i in range(HUE_BINS) if sm[i] >= sm[i - 1] and sm[i] > sm[(i + 1) % HUE_BINS] and sm[i] > 0.03]
        peaks.sort(key=lambda i: -sm[i])
        step = 360.0 / HUE_BINS
        s.dominant_hues = [((i + 0.5) * step, float(sm[i - 1] + sm[i] + sm[(i + 1) % HUE_BINS])) for i in peaks[:3]]
    else:
        s.hue_hist = [0.0] * HUE_BINS

    near = (c < 0.035) & (st > -3.0) & (st < 2.5)
    if near.mean() > 0.02:
        m = x[near].mean(0)
        s.neutral_rgb = tuple(float(v) for v in m / max(float(m @ working.luma), 1e-9))

    rows = np.arange(x.shape[0])[:, None] < 0.45 * x.shape[0]
    s.sky_frac = float((rows & _arc(h, *SKY_ARC) & (c > 0.03) & (st > s.median)).mean())
    s.skin_frac = float(skin_band_mask(lab).mean())
    # colour of the light on the subject: the brightest quarter of the frame with the sky taken out
    # (blue upper area, or bright, colourless and smooth upper area). Editors follow this light, not
    # the hue that covers the most area (round 9 study: a blue sky made the engine pick a cool look
    # for a sunlit lighthouse).
    ground = ~sky_mask
    # where the interest is: local tonal contrast and colour, favouring the centre, sky left out.
    # The weighted median tone of that map is what a colorist exposes for, not the frame median.
    hh, ww = st.shape
    detail = cv2.GaussianBlur(np.abs(st - cv2.GaussianBlur(st, (0, 0), max(hh, ww) / 25.0)), (0, 0), max(hh, ww) / 40.0)
    yy = (np.arange(hh)[:, None] / hh - 0.5) / 0.38
    xx = (np.arange(ww)[None, :] / ww - 0.5) / 0.38
    sal = (detail + 4.0 * c) * np.exp(-0.5 * (xx * xx + yy * yy)) * ground
    if float(sal.sum()) > 0.0:
        order = np.argsort(st, axis=None)
        cw = np.cumsum(sal.ravel()[order])
        s.subject_key = float(st.ravel()[order][np.searchsorted(cw, 0.5 * cw[-1])])
    else:
        s.subject_key = s.median
    if ground.sum() > 50:
        lit = ground & (y > np.percentile(y[ground], 75))
        ux, uy = np.cos(np.radians(50.0)), np.sin(np.radians(50.0))
        s.subject_warmth = float((lab[..., 1][lit] * ux + lab[..., 2][lit] * uy).mean()) if lit.any() else 0.0
    return s


def palette_fit(hue_hist, offsets, anchor_range, step: float = 2.0):
    """Rotate a palette template to best fit the image's colour energy.

    hue_hist: chroma-weighted hue histogram (sums to 1). offsets: the template, as hue offsets from
    its primary anchor, e.g. (0,) or (0, 180). anchor_range: (lo, hi) degrees the primary anchor may
    take (lo > hi wraps through 0). Minimises  sum_i m_i * min_k d(h_i, theta + offset_k).
    Returns (theta, fit) with fit in 0..1 (1 = all colour energy sits on the palette).
    An image with no colour energy returns the middle of the range and fit 0.5.
    """
    lo, hi = anchor_range
    span = 360.0 - step if abs(hi - lo) >= 360.0 else (hi - lo) % 360.0   # (0, 360) = free
    hist = np.asarray(hue_hist, dtype=np.float64)
    if hist.sum() <= 0.0:
        return (lo + span / 2.0) % 360.0, 0.5
    centers = (np.arange(len(hist)) + 0.5) * (360.0 / len(hist))
    thetas = lo + np.arange(0.0, span + 1e-9, step)
    anchors = thetas[:, None] + np.asarray(offsets, dtype=np.float64)[None, :]          # (T, K)
    d = np.abs((anchors[:, :, None] - centers[None, None, :] + 180.0) % 360.0 - 180.0)  # (T, K, B)
    cost = (d.min(1) * hist[None, :]).sum(1)
    i = int(np.argmin(cost))
    return float(thetas[i] % 360.0), float(np.clip(1.0 - cost[i] / 90.0, 0.0, 1.0))
