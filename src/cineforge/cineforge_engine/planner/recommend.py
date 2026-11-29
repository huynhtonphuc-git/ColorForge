"""Style recommendation: which looks can this photo's light and colour actually support?

Score = weighted mean of (a) affinity bands over measured features and (b) how well the image's
existing colour energy fits the style's palette. Every score comes with its reasons, so the choice
can be inspected and argued with. No learned model: this is a transparent rule scorer, to be
replaced or re-weighted from the user's own choices later (BUILD_PLAN, milestone M6).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..analysis.stats import ImageStats, palette_fit
from ..styles.library import STYLES
from ..styles.spec import StyleSpec

PALETTE_WEIGHT = 1.5


@dataclass
class StyleScore:
    name: str
    score: float
    anchor: float                 # fitted primary palette hue
    palette_fit: float
    reasons: list = field(default_factory=list)   # [(feature, value, membership, weight)]

    def to_dict(self):
        return {"name": self.name, "score": round(self.score, 4), "anchor": round(self.anchor, 1),
                "palette_fit": round(self.palette_fit, 3),
                "reasons": [(f, round(v, 3), round(m, 2), w) for f, v, m, w in self.reasons]}


def _band(v: float, lo: float, hi: float) -> float:
    """1 inside [lo, hi], falling linearly to 0 over half the band's width outside it."""
    soft = max((hi - lo) * 0.5, 1e-6)
    if v < lo:
        return max(0.0, 1.0 - (lo - v) / soft)
    if v > hi:
        return max(0.0, 1.0 - (v - hi) / soft)
    return 1.0


def score_style(stats: ImageStats, style: StyleSpec) -> StyleScore:
    feats = stats.features()
    anchor, fit = palette_fit(stats.hue_hist, style.anchors, style.anchor_range)
    num, den, reasons = PALETTE_WEIGHT * fit, PALETTE_WEIGHT, []
    for name, lo, hi, w in style.affinity:
        m = _band(feats[name], lo, hi)
        num += w * m
        den += w
        reasons.append((name, feats[name], m, w))
    return StyleScore(style.name, num / den, anchor, fit, reasons)


def recommend(stats: ImageStats, styles=None) -> list:
    """All styles, best first."""
    pool = (styles or STYLES).values() if isinstance(styles or STYLES, dict) else styles
    return sorted((score_style(stats, s) for s in pool), key=lambda r: -r.score)


# --- two-stage recommendation: tone picks the style, colour picks the palette --------------------

WARM_COOL_AXIS = (40.0, 95.0)   # warm anchor of a complementary pair; its partner is 180 deg away
TONAL_FEATURES = ("scene_ev", "key", "spread", "dark_frac", "bright_frac", "haze", "local_contrast")


def scene_ev(stats: ImageStats, ev100: float | None = None):
    """Absolute scene light level (EV at ISO 100) at the photo's median, and where it came from.

    With exposure metadata: ev100 + median stops. Without: a rough guess from image brightness
    alone (12 + 1.5 * median), which cannot tell a dark day shot from a night shot, so it is
    deliberately timid: only a very dark frame is called night.
    """
    if ev100 is not None:
        return float(ev100 + stats.median), "exif"
    # A frame that is mostly deep shadow is a night frame however its median reads: up to 4 EV
    # lower as the share of pixels more than 3 stops under grey goes from 30% to 60%.
    t = min(max((stats.dark_frac - 0.3) / 0.3, 0.0), 1.0)
    return float(min(max(12.0 + 1.5 * stats.median - 4.0 * t * t * (3.0 - 2.0 * t), 0.0), 16.0)), "image"


def tonal_features(stats: ImageStats, ev100: float | None = None) -> dict:
    f = stats.features()
    out = {k: f[k] for k in TONAL_FEATURES if k in f}
    out["scene_ev"], _ = scene_ev(stats, ev100)
    return out


def colour_features(stats: ImageStats) -> dict:
    f = stats.features()
    out = {k: f[k] for k in ("mean_chroma", "chroma_p95", "neutral_frac", "hue_conc", "warm_frac", "cool_frac",
                             "warm_cool_mix", "sky_frac", "skin_frac", "light_frac", "light_variety", "subject_warmth")}
    mono = palette_fit(stats.hue_hist, (0.0,), (0.0, 360.0))[1]
    comp = palette_fit(stats.hue_hist, (0.0, 180.0), WARM_COOL_AXIS)[1]   # warm/cool pairs only
    out["mono_fit"], out["comp_gain"] = mono, comp - mono
    # 1 when the light on the subject is neutral or cool, falling to 0 by a warmth of 0.015 (Oklab)
    out["subject_cool"] = min(1.0, max(0.0, 1.0 - stats.subject_warmth / 0.015))
    return out


def _affinity(feats: dict, affinity) -> tuple:
    num = den = 0.0
    reasons = []
    for name, lo, hi, w in affinity:
        m = _band(feats[name], lo, hi)
        num += w * m
        den += w
        reasons.append((name, feats[name], m, w))
    return (num / den if den else 0.5), reasons


def recommend_tonal(stats: ImageStats, ev100: float | None = None) -> list:
    """Stage 1. Tonal styles ranked from light and tone only. Colour is not consulted."""
    from ..styles.looks import TONAL
    feats = tonal_features(stats, ev100)
    out = []
    for t in TONAL.values():
        sc, why = _affinity(feats, t.affinity)
        out.append(StyleScore(t.name, sc, 0.0, 0.0, why))
    return sorted(out, key=lambda r: -r.score)


def recommend_palette(stats: ImageStats, tonal_name: str) -> list:
    """Stage 2. Palette grades offered by the tonal style, ranked from the photo's colour only."""
    from ..styles.looks import PALETTES, TONAL
    feats = colour_features(stats)
    out = []
    for name, prior in TONAL[tonal_name].palettes.items():
        pg = PALETTES[name]
        if pg.design:
            from ..reference.design import LIBRARY, design_fit
            des = LIBRARY.get(name)
            cover = design_fit(stats, des.accents if des else [(a, 0, 0) for a in pg.light_anchors])
            # a night design needs lit signage: lights present AND in several colours (sodium-only is not it)
            lit = (_band(feats["light_frac"], 0.012, 0.30) * _band(feats["light_variety"], 4.0, 12.0)
                   if pg.design_dark else 1.0)
            sc = 0.35 * lit + 0.65 * min(1.0, cover / 0.6)    # accents covering most of the lights is a full fit
            if pg.design_dark:
                sc *= lit                                      # no coloured lights, no night design
            why = [("light_frac", feats["light_frac"], round(lit, 2), 0.35), ("accent_cover", cover, cover, 0.65)]
        else:
            sc, why = _affinity(feats, pg.affinity)
        anchor, fit = palette_fit(stats.hue_hist, pg.anchors, pg.anchor_range)
        out.append(StyleScore(name, sc * (0.5 + 0.5 * prior), anchor, fit, why))
    # Ties (scores saturate at 1 when every band is met) go to the more specific reading of the
    # scene: a reference design first, then a palette that needed real light sources to score.
    def specific(r):
        pg = PALETTES[r.name]
        return 0 if pg.design else (1 if pg.light_anchors else 2)
    return sorted(out, key=lambda r: (-round(r.score, 2), specific(r)))


def recommend_look(stats: ImageStats, ev100: float | None = None, tonal: str | None = None,
                   palette: str | None = None):
    """Returns (StyleSpec, info). Either stage can be overridden by name."""
    from ..styles.looks import PALETTES, TONAL, compose
    t_rank = recommend_tonal(stats, ev100)
    t_name = tonal or t_rank[0].name
    if t_name not in TONAL:
        raise ValueError(f"unknown tonal style '{t_name}'; available: {sorted(TONAL)}")
    p_rank = recommend_palette(stats, t_name)
    p_name = palette or p_rank[0].name
    if p_name not in PALETTES:
        raise ValueError(f"unknown palette '{p_name}'; available: {sorted(PALETTES)}")
    ev, src = scene_ev(stats, ev100)
    info = {"scene_ev": round(ev, 2), "scene_ev_source": src, "tonal": t_name, "palette": p_name,
            "tonal_ranking": [r.to_dict() for r in t_rank], "palette_ranking": [r.to_dict() for r in p_rank]}
    return compose(TONAL[t_name], PALETTES[p_name]), info
