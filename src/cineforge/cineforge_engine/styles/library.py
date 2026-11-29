"""Built-in cinematic styles.

Each is distilled from the look study (published colorist / cinematographer interviews and
analyses). The STRUCTURE of
each style follows those sources. The NUMBERS (hue angles, chroma targets, affinity bands) are
first-pass values chosen by reasoning, not measured from film frames; they must be tuned on real
photographs (docs/BUILD_PLAN.md, milestone M4). Hue angles are Oklch degrees:
red ~30, orange ~55, amber ~75, yellow ~105, green ~140, cyan ~195, sky blue ~240, blue ~264.
"""
from __future__ import annotations

from .spec import StyleSpec

_ALL = [
    StyleSpec(
        name="mono_wash", title="Monochrome wash",
        description="One hue family floods the frame; depth comes from tone, haze and silhouette.",
        affinity=[["haze", 0.4, 1.0, 2.0], ["hue_conc", 0.5, 1.0, 1.5], ["warm_frac", 0.5, 1.0, 1.5],
                  ["key", -1.5, 1.0, 0.5]],
        key=-0.3, spread=5.0, display_contrast=1.35, wb_neutralize=0.0,
        anchors=(0.0,), anchor_range=(45.0, 75.0), pull=0.85, off_desat=0.6, chroma_p95=0.16,
        tint_shadows=(0.0, 0.030), tint_mids=(0.0, 0.035), tint_highlights=(10.0, 0.030),
        highlight_desat=0.2, density=0.1,
    ),
    StyleSpec(
        name="cold_haze", title="Cold haze",
        description="Cool, low-chroma neutrals with soft contrast and lifted atmosphere.",
        affinity=[["haze", 0.45, 1.0, 2.0], ["mean_chroma", 0.0, 0.05, 1.5], ["warm_frac", 0.0, 0.35, 1.0],
                  ["key", -1.5, 0.5, 0.5]],
        key=-0.2, spread=4.5, display_contrast=1.25, wb_neutralize=0.5,
        anchors=(0.0,), anchor_range=(215.0, 245.0), pull=0.5, off_desat=0.5, chroma_p95=0.07,
        tint_shadows=(0.0, 0.020), tint_mids=(0.0, 0.012), tint_highlights=(0.0, 0.008),
        skin_protect=0.6, highlight_desat=0.4,
    ),
    StyleSpec(
        name="desert_neutral", title="Desert neutral",
        description="Warm neutrals, blue drained from the sky, soft highlight roll-off.",
        affinity=[["sky_frac", 0.08, 0.6, 1.5], ["warm_frac", 0.35, 1.0, 1.5], ["key", -0.5, 1.5, 1.0],
                  ["dark_frac", 0.0, 0.15, 1.0], ["haze", 0.0, 0.4, 0.5]],
        key=0.2, spread=6.0, display_contrast=1.4, wb_neutralize=0.3,
        anchors=(0.0,), anchor_range=(60.0, 85.0), pull=0.35, off_desat=0.3, chroma_p95=0.10,
        tint_shadows=(0.0, 0.008), tint_mids=(0.0, 0.012), tint_highlights=(0.0, 0.012),
        sky_desat=0.7, skin_protect=0.7, highlight_desat=0.5,
    ),
    StyleSpec(
        name="graphic_saturated", title="Graphic saturated",
        description="Warm earth and cool sky pushed apart; dense, high-chroma, strong contrast.",
        affinity=[["mean_chroma", 0.07, 0.3, 1.5], ["warm_cool_mix", 0.3, 1.0, 1.5], ["haze", 0.0, 0.3, 1.0],
                  ["key", -0.7, 1.0, 1.0], ["spread", 4.5, 10.0, 0.5]],
        key=0.0, spread=6.5, display_contrast=1.55, wb_neutralize=0.5,
        anchors=(0.0, 180.0), anchor_range=(45.0, 65.0), pull=0.5, off_desat=0.2, chroma_p95=0.22,
        tint_shadows=(180.0, 0.015), tint_highlights=(0.0, 0.012),
        skin_protect=0.6, highlight_desat=0.15, density=0.25,
    ),
    StyleSpec(
        name="blue_night", title="Blue night",
        description="Exposure pulled down into a cool blue night that stays readable.",
        affinity=[["key", -4.0, -1.0, 1.5], ["cool_frac", 0.4, 1.0, 1.5], ["warm_frac", 0.0, 0.3, 1.0],
                  ["mean_chroma", 0.0, 0.08, 0.5]],
        key=-2.0, spread=5.0, exposure_limit=(-3.0, 0.5), display_contrast=1.4, wb_neutralize=0.6,
        anchors=(0.0,), anchor_range=(235.0, 255.0), pull=0.7, off_desat=0.5, chroma_p95=0.12,
        tint_shadows=(0.0, 0.035), tint_mids=(0.0, 0.030), tint_highlights=(0.0, 0.015),
        skin_protect=0.5, highlight_desat=0.3,
    ),
    StyleSpec(
        name="fire_ramp", title="Fire ramp",
        description="Hue climbs with brightness: red shadows, orange mids, yellow highlights.",
        affinity=[["warm_frac", 0.6, 1.0, 2.0], ["key", -3.5, -0.5, 1.5], ["dark_frac", 0.1, 0.7, 1.0],
                  ["mean_chroma", 0.05, 0.3, 1.0]],
        key=-1.0, spread=6.0, display_contrast=1.5, wb_neutralize=0.0,
        anchors=(0.0,), anchor_range=(45.0, 65.0), pull=0.7, off_desat=0.5, chroma_p95=0.20,
        tint_shadows=(-25.0, 0.040), tint_mids=(0.0, 0.030), tint_highlights=(35.0, 0.030),
        highlight_desat=0.1, density=0.2,
    ),
    StyleSpec(
        name="urban_noir", title="Urban noir",
        description="Low key near the edge of readability, dusty colour, one vivid red accent.",
        affinity=[["key", -4.0, -1.2, 2.0], ["dark_frac", 0.25, 0.9, 1.5], ["neutral_frac", 0.4, 1.0, 1.0],
                  ["haze", 0.0, 0.5, 0.5], ["cool_frac", 0.0, 0.4, 0.5]],
        key=-1.8, spread=6.5, exposure_limit=(-2.5, 1.0), display_contrast=1.5, wb_neutralize=0.4,
        anchors=(0.0,), anchor_range=(20.0, 40.0), pull=0.25, off_desat=0.55, chroma_p95=0.11,
        tint_mids=(40.0, 0.008),
        skin_protect=0.7, highlight_desat=0.3, density=0.3,
    ),
]

STYLES = {s.name: s for s in _ALL}


def get_style(name: str) -> StyleSpec:
    if name in STYLES:
        return STYLES[name]
    from .creative import CREATIVE_LOOKS, compose_creative
    from .looks import TONAL
    if name in CREATIVE_LOOKS:
        return compose_creative(TONAL["day_soft"], name)
    raise ValueError(f"unknown style '{name}'; available: {sorted(list(STYLES) + list(CREATIVE_LOOKS))}")
