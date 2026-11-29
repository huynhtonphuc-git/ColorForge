"""Creative looks grounded in the three reference color-grading workflows.

Each CreativeLook pairs a PaletteGrade (using exact Oklch hue angles with anchor_range=(0, 0) so
tint directions never drift) with intentional tonal contrast, matte floor/highlight ceiling,
hue-vs-hue separation, and skin protection:
  - golden_editorial   (Sean Dalton: Film Vibes / warmth masking + warm hue separation)
  - editorial_cool     (Alsu Leyman: cool fashion editorial with clean, protected skin)
  - tactical_teal      (Anthony Gugliotta #1: lowered olive highlights, steel-teal shadows)
  - emerald_enhance    (Anthony Gugliotta #3: enhance foliage via blue/amber/emerald contrast)
  - blue_hour_contrast (Sean Dalton: deep cobalt twilight + warm practical highlights)

All look parameters are ASSUMPTIONS calibrated to stay within CineForge's Oklab/checker bounds
(skin pinned at SKIN_HUE = 50 deg, matte/highlight targets within DisplayParams safe ranges).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .looks import PaletteGrade, TonalStyle, compose
from .spec import StyleSpec

# Fixed zero anchor range so creative look tints apply at their exact absolute Oklch degrees.
_ABS = (0.0, 0.0)


@dataclass
class CreativeLook:
    name: str
    title: str
    inspiration: str
    description: str
    palette: PaletteGrade
    affinity: list = field(default_factory=list)
    hue_vs_hue: tuple = ()
    skip_editor_warm: bool = False
    display_black: float = 0.0
    display_white: float = 1.0
    display_contrast: float | None = None
    display_mid: float | None = None
    local_contrast: float = 1.08
    skin_compress: float = 0.30
    cine: float = 0.6


_CREATIVE = [
    CreativeLook(
        name="golden_editorial",
        title="Golden Editorial",
        inspiration="Sean Dalton — Film Vibes / Warmth Masking",
        description="Cool shadow depth against warm golden mids/highlights, with warm hue separation and pinned skin.",
        palette=PaletteGrade(
            "golden_editorial", "", anchors=(0.0,), anchor_range=_ABS,
            pull=0.0, off_desat=0.0, chroma_p95=0.16, chroma_limit=(0.85, 1.25),
            wb_neutralize=0.15,
            tint_shadows=(230.0, 0.015), tint_mids=(58.0, 0.012), tint_highlights=(65.0, 0.022),
            sky_desat=0.25, skin_protect=0.70, split=0.024, density_scale=0.95,
        ),
        affinity=[["warm_frac", 0.35, 1.0, 2.0], ["chroma_p95", 0.04, 0.25, 1.0]],
        # Separate red/orange/yellow/green while pinning SKIN_HUE = 50 deg (assumption, <= 5.5 deg)
        hue_vs_hue=((20.0, -5.0), (50.0, 0.0), (95.0, +5.5), (145.0, +4.0), (230.0, 0.0), (320.0, 0.0)),
        local_contrast=1.10, cine=0.65,
    ),
    CreativeLook(
        name="editorial_cool",
        title="Editorial Cool",
        inspiration="Alsu Leyman — High-Fashion Cool Editorial",
        description="Crisp slate-cool neutrals and controlled contrast with clean, compressed skin tones.",
        palette=PaletteGrade(
            "editorial_cool", "", anchors=(0.0,), anchor_range=_ABS,
            pull=0.0, off_desat=0.0, chroma_p95=0.105, chroma_limit=(0.75, 1.15),
            wb_neutralize=0.35,
            tint_shadows=(235.0, 0.024), tint_mids=(230.0, 0.008), tint_highlights=(220.0, 0.005),
            sky_desat=0.15, skin_protect=0.50, split=0.012, density_scale=0.80,
        ),
        affinity=[["skin_frac", 0.01, 0.5, 1.5], ["cool_frac", 0.25, 1.0, 1.5], ["neutral_frac", 0.25, 0.9, 1.0]],
        skip_editor_warm=True,
        display_contrast=1.26, display_mid=0.16, local_contrast=1.05, skin_compress=0.45, cine=0.60,
    ),
    CreativeLook(
        name="tactical_teal",
        title="Tactical Teal",
        inspiration="Anthony Gugliotta #1 — Action Cinema / SEAL Team",
        description="Lowered highlight ceiling tinted muted olive-amber, steel-blue shadows, and crisp density.",
        palette=PaletteGrade(
            "tactical_teal", "", anchors=(0.0,), anchor_range=_ABS,
            pull=0.0, off_desat=0.0, chroma_p95=0.11, chroma_limit=(0.75, 1.15),
            wb_neutralize=0.25,
            tint_shadows=(225.0, 0.028), tint_mids=(220.0, 0.010), tint_highlights=(92.0, 0.014),
            sky_desat=0.20, skin_protect=0.65, split=0.0, density_scale=1.10,
        ),
        affinity=[["mean_chroma", 0.02, 0.15, 1.0], ["warm_cool_mix", 0.15, 1.0, 1.5]],
        # Deepen greens toward olive-teal and push blues toward steel cyan; skin pinned at 50 deg
        hue_vs_hue=((35.0, +4.0), (50.0, 0.0), (110.0, +10.0), (215.0, -6.0), (270.0, 0.0)),
        skip_editor_warm=True,
        display_white=0.96, display_contrast=1.28, display_mid=0.155, local_contrast=1.10, cine=0.75,
    ),
    CreativeLook(
        name="emerald_enhance",
        title="Emerald Enhance",
        inspiration="Anthony Gugliotta #3 — Complementary Color Contrast",
        description="Makes foliage and yellows sing via complementary cool shadows, warm mids, and emerald-tinted highlights.",
        palette=PaletteGrade(
            "emerald_enhance", "", anchors=(0.0,), anchor_range=_ABS,
            pull=0.0, off_desat=0.0, chroma_p95=0.145, chroma_limit=(0.85, 1.25),
            wb_neutralize=0.20,
            tint_shadows=(240.0, 0.024), tint_mids=(88.0, 0.014), tint_highlights=(145.0, 0.008),
            sky_desat=0.10, skin_protect=0.75, split=0.0, hue_drift_scale=0.35, density_scale=1.05,
        ),
        affinity=[["mean_chroma", 0.03, 0.25, 1.0], ["warm_frac", 0.20, 0.85, 1.0]],
        # Pull yellow-amber away from green toward warm gold and shift foliage greens toward rich emerald
        hue_vs_hue=((50.0, 0.0), (95.0, -5.0), (138.0, +8.0), (185.0, 0.0), (240.0, -4.0)),
        local_contrast=1.10, cine=0.65,
    ),
    CreativeLook(
        name="blue_hour_contrast",
        title="Blue Hour Contrast",
        inspiration="Sean Dalton — Blue Hour Warmth Masking",
        description="Deep cobalt shadows and twilight mids paired with warm amber-tungsten highlights.",
        palette=PaletteGrade(
            "blue_hour_contrast", "", anchors=(0.0,), anchor_range=_ABS,
            pull=0.0, off_desat=0.0, chroma_p95=0.145, chroma_limit=(0.85, 1.25),
            wb_neutralize=0.10,
            tint_shadows=(245.0, 0.030), tint_mids=(238.0, 0.010), tint_highlights=(55.0, 0.022),
            sky_desat=0.0, skin_protect=0.70, split=0.030, density_scale=0.95,
        ),
        affinity=[["cool_frac", 0.30, 1.0, 2.0], ["warm_cool_mix", 0.20, 1.0, 1.5]],
        skip_editor_warm=True,
        display_mid=0.155, local_contrast=1.08, cine=0.75,
    ),
]

CREATIVE_LOOKS = {lk.name: lk for lk in _CREATIVE}


def compose_creative(tonal: TonalStyle, name: str) -> StyleSpec:
    """Compose a TonalStyle with one of the video-inspired CreativeLooks into a StyleSpec."""
    if name not in CREATIVE_LOOKS:
        raise ValueError(f"unknown creative look '{name}'; available: {sorted(CREATIVE_LOOKS)}")
    lk = CREATIVE_LOOKS[name]
    spec = compose(tonal, lk.palette)
    return replace(
        spec,
        name=f"{tonal.name}+{lk.name}",
        title=lk.title,
        description=lk.description,
        hue_vs_hue=lk.hue_vs_hue,
        skip_editor_warm=lk.skip_editor_warm,
        display_black=lk.display_black,
        display_white=lk.display_white,
        display_contrast=spec.display_contrast if lk.display_contrast is None else lk.display_contrast,
        display_mid=spec.display_mid if lk.display_mid is None else lk.display_mid,
        local_contrast=lk.local_contrast,
        skin_compress=lk.skin_compress,
        cine=lk.cine,
    )


def recommend_creative(stats, n: int = 3) -> list[str]:
    """Rank creative looks by suitability for `stats` and return the top `n` names."""
    from ..planner.recommend import _affinity, colour_features
    feats = colour_features(stats)
    scored = [(_affinity(feats, lk.affinity)[0], lk.name) for lk in _CREATIVE]
    scored.sort(key=lambda t: (-round(t[0], 4), t[1]))
    return [name for _, name in scored[:n]]
