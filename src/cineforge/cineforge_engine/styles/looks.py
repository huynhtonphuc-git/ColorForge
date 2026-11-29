"""Looks are composed, not fixed:  look = TonalStyle (from light) + PaletteGrade (from colour).

  TonalStyle   is chosen from tone and brightness ONLY: scene light level (day / dusk / night),
               key, range, haze. It sets exposure, contrast and roll-off targets. It knows no hue.
  PaletteGrade is chosen afterwards from the photo's colour ONLY: which palette template its
               colour energy fits, with the anchor hue fitted to the photo. It sets the colour moves.

So two night photos get the same tonal treatment but different palettes (a blue alley, a
sodium-orange street, a neon two-tone), and the engine cannot collapse onto one look.

Numbers are first-pass values, not yet tuned on real photographs (docs/BUILD_PLAN.md, M5).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .spec import StyleSpec

FREE = (0.0, 360.0)   # anchor hue is fitted anywhere on the wheel: it follows the photo


@dataclass
class TonalStyle:
    name: str
    description: str = ""
    affinity: list = field(default_factory=list)   # tonal features only: scene_ev key spread dark_frac bright_frac haze local_contrast
    key: float = 0.0
    spread: float = 6.0
    exposure_limit: tuple = (-2.0, 2.0)
    highlight_ceiling: float = 4.5
    contrast_limit: tuple = (0.75, 1.6)              # editors do compress harsh scenes (study 2026-11-13)
    display_contrast: float = 1.3                  # exponent g of the display curve (1.15 = neutral ACES 2.0)
    display_mid: float = 0.15                      # where scene 18% grey lands; under 0.18 = deeper mid-tones
    highlight_desat: float = 0.0                   # scene-side highlight desaturation: off (it greys highlights)
    hue_drift: float = 1.0                         # intensity-dependent hue drift (assumed magnitudes)
    skin_compress: float = 0.3                     # gather hues around the skin axis
    sat_shadows: float = 0.25                      # chroma removed toward black
    sat_highlights: float = 0.2                    # chroma removed toward white (Kelly: top point ~0.8)
    shadow_share: float = 0.56                     # share of the tonal range placed under the key
    light_keep: float = 0.0                        # dusk / night: lit signs keep their own hue
    local_tone: float = 0.75                       # zones follow regions (edge-aware), not single pixels
    local_contrast: float = 1.08                   # gentle detail gain about the base layer (assumption)
    density: float = 0.1
    chroma_scale: float = 1.0                      # scales the palette's chroma target and washes
    chroma_knee: float = 0.24                      # soft ceiling on chroma: rich but never garish
    display_white: float = 1.0                     # peak white reaches display white
    display_black: float = 0.0
    vignette: float = 0.0                          # off: the user rejected vignette as a crutch (2026-11-12)
    glow: float = 0.0                              # off: glow hazes highlights (user, 2026-11-12)
    palettes: dict = field(default_factory=dict)   # palette name -> prior 0..1 (absent = not offered)


@dataclass
class PaletteGrade:
    name: str
    description: str = ""
    affinity: list = field(default_factory=list)   # colour features only
    anchors: tuple = (0.0,)
    anchor_range: tuple = FREE
    pull: float = 0.0
    off_desat: float = 0.0
    chroma_p95: float = 0.14
    chroma_limit: tuple = (0.7, 1.3)
    wb_neutralize: float = 0.0
    tint_shadows: tuple = (0.0, 0.0)
    tint_mids: tuple = (0.0, 0.0)
    tint_highlights: tuple = (0.0, 0.0)
    sky_desat: float = 0.0
    skin_protect: float = 0.0
    split: float = 0.0                             # warm/cool separation by tone (Oklab chroma)
    hue_drift_scale: float = 1.0                   # scales the tonal style's print-like hue drift
    sat_highlights_scale: float = 1.0              # 0 = lights keep their colour all the way up
    density_scale: float = 1.0                     # 0 for emissive palettes: a lit sign must not darken
    chroma_knee: float | None = None               # overrides the tonal style's chroma ceiling
    display_desat_start: float = 0.55              # display luminance where colour gives way to white
    light_anchors: tuple = ()                      # hues offered to the photo's light sources
    design: bool = False                           # read from reference pictures (cineforge.reference)
    design_dark: bool = False                      # its references are night / low-key pictures
    light_pull: float = 0.0
    light_boost: float = 0.0
    ambient: tuple = (0.0, 0.0)                    # (hue, chroma) wash on the non-light part
    ambient_desat: float = 0.0
    role_targets: tuple = ()                       # palette design: ambient (a, b) per tonal zone
    role_reach: float = 0.0
    role_cast: float = 1.0
    tone_target: tuple = ()                        # palette design: reference tone in display stops
    tone_reach: float = 0.0


# Tone numbers calibrated 2026-11-13 against 410 human edits of 23 reference scenes: range targets -1 stop, display contrast -0.15,
# display mid 0.17 (night 0.15), shadow share 0.5. Deep shadows went from 2.0 to 0.27 stop under the
# human median; the engine stays slightly deeper and more contrasty than the average editor.
TONAL = {t.name: t for t in [
    TonalStyle(
        "day_hard", "Hard daylight: full range, firm contrast, dense colour.",
        affinity=[["scene_ev", 12.5, 17.0, 2.0], ["spread", 5.0, 10.0, 1.5], ["haze", 0.0, 0.25, 1.0]],
        key=0.0, spread=5.6, display_contrast=1.25, display_mid=0.17, density=0.45, shadow_share=0.5,
        display_white=1.0, vignette=0.0, glow=0.0,
        palettes={"natural": 0.7, "warm_neutral": 1.0, "complementary": 1.0, "mono_warm": 0.7,
                  "mono_cool": 0.6, "mono_free": 0.7},
    ),
    TonalStyle(
        "day_soft", "Soft or overcast daylight: gentle contrast, open shadows.",
        affinity=[["scene_ev", 9.0, 14.5, 2.0], ["spread", 2.5, 5.5, 1.5], ["haze", 0.0, 0.5, 0.5],
                  ["dark_frac", 0.0, 0.15, 0.5]],
        key=-0.1, spread=4.8, display_contrast=1.15, display_mid=0.17, density=0.35, chroma_scale=0.9, shadow_share=0.5,
        display_white=1.0, vignette=0.0, glow=0.0,
        palettes={"natural": 0.9, "warm_neutral": 0.8, "complementary": 0.8, "mono_warm": 0.7,
                  "mono_cool": 0.8, "mono_free": 0.8, "dusty_accent": 0.7},
    ),
    TonalStyle(
        "atmosphere", "Haze, fog, smoke: lifted blacks, compressed range, depth from tone.",
        affinity=[["haze", 0.5, 1.0, 2.5], ["spread", 0.0, 4.5, 1.0], ["scene_ev", 6.0, 16.0, 0.5]],
        key=-0.3, spread=3.9, contrast_limit=(0.8, 1.5), display_contrast=1.15, display_mid=0.17, shadow_share=0.5, local_contrast=1.0, highlight_desat=0.0,
        density=0.25, chroma_scale=0.85, display_white=1.0, display_black=0.0, vignette=0.0, glow=0.0,
        palettes={"natural": 0.6, "mono_warm": 1.0, "mono_cool": 1.0, "mono_free": 0.9, "dusty_accent": 0.6},
    ),
    TonalStyle(
        "dusk", "Low sun, twilight, dim interiors: lowered key, long shadows.",
        affinity=[["scene_ev", 5.5, 9.5, 2.5], ["dark_frac", 0.05, 0.5, 1.0], ["spread", 4.5, 9.0, 1.0],
                  ["haze", 0.0, 0.4, 0.5]],
        key=-0.8, spread=5.2, exposure_limit=(-2.0, 1.5), display_contrast=1.25, display_mid=0.17, density=0.45,
        shadow_share=0.5, light_keep=0.8,
        display_white=1.0, vignette=0.0, glow=0.0,
        palettes={"natural": 0.6, "complementary": 1.0, "mono_warm": 0.9, "mono_cool": 0.9, "mono_free": 0.8,
                  "fire_ramp": 1.0, "dusty_accent": 0.7, "neon": 1.0},
    ),
    TonalStyle(
        "night", "Night: deep key that stays readable, colour carried by the light sources.",
        affinity=[["scene_ev", -10.0, 5.5, 2.5], ["dark_frac", 0.3, 1.0, 1.5], ["haze", 0.0, 0.4, 0.5]],
        key=-1.9, spread=4.6, exposure_limit=(-3.0, 1.0), display_contrast=1.25, display_mid=0.15, density=0.45,
        shadow_share=0.5, light_keep=0.8,
        display_white=1.0, vignette=0.0, glow=0.0,
        palettes={"natural": 0.5, "complementary": 1.0, "mono_warm": 0.9, "mono_cool": 1.0, "mono_free": 0.9,
                  "fire_ramp": 1.0, "dusty_accent": 0.9, "neon": 1.0},
    ),
]}

PALETTES = {p.name: p for p in [
    PaletteGrade(
        "natural", "Keep the photo's own palette; only clean and balance it.",
        affinity=[["mono_fit", 0.0, 0.6, 1.0], ["comp_gain", 0.0, 0.2, 1.0]],
        anchors=(0.0,), pull=0.0, off_desat=0.0, chroma_p95=0.15, chroma_limit=(0.9, 1.15),
        wb_neutralize=0.25, skin_protect=0.5, split=0.018,
    ),
    PaletteGrade(
        "mono_warm", "One warm hue family floods the frame.",
        affinity=[["warm_frac", 0.6, 1.0, 2.0], ["hue_conc", 0.6, 1.0, 1.5]],
        anchors=(0.0,), anchor_range=(40.0, 80.0), pull=0.5, off_desat=0.45, chroma_p95=0.16, skin_protect=0.5,
        # reduced shadow/mid wash (assumption: avoids flat brown muddiness in deep shadows)
        tint_shadows=(0.0, 0.020), tint_mids=(0.0, 0.020), tint_highlights=(10.0, 0.034),
    ),
    PaletteGrade(
        "mono_cool", "One cool hue family; neutrals lean cold.",
        # not when the light on the subject is warm, however much blue sky the frame has
        affinity=[["cool_frac", 0.6, 1.0, 2.0], ["hue_conc", 0.6, 1.0, 1.5], ["subject_cool", 0.9, 1.0, 4.0]],
        anchors=(0.0,), anchor_range=(215.0, 255.0), pull=0.6, off_desat=0.5, chroma_p95=0.11,
        wb_neutralize=0.25, tint_shadows=(0.0, 0.045), tint_mids=(0.0, 0.020), tint_highlights=(0.0, 0.0),
        skin_protect=0.5,
    ),
    PaletteGrade(
        "mono_free", "One hue family, whichever the photo is built on (green, magenta, ...).",
        affinity=[["hue_conc", 0.75, 1.0, 2.0], ["warm_frac", 0.0, 0.4, 1.0], ["cool_frac", 0.0, 0.4, 1.0],
                  ["mean_chroma", 0.03, 0.3, 0.5]],
        anchors=(0.0,), anchor_range=FREE, pull=0.7, off_desat=0.5, chroma_p95=0.14,
        tint_shadows=(0.0, 0.025), tint_mids=(0.0, 0.020), tint_highlights=(0.0, 0.006), skin_protect=0.75,
    ),
    PaletteGrade(
        "complementary", "Warm and cool pushed apart; the exact pair is fitted to the photo. The pair stays on "
        "the warm/cool axis because skin sits on its warm side.",
        affinity=[["comp_gain", 0.2, 1.0, 2.5], ["warm_cool_mix", 0.25, 1.0, 1.5], ["mean_chroma", 0.03, 0.3, 0.5]],
        anchors=(0.0, 180.0), anchor_range=(40.0, 75.0), pull=0.4, off_desat=0.35, chroma_p95=0.19,
        wb_neutralize=0.25, skin_protect=0.6,
        # separation by tone along the skin axis, direction read from the scene (planner)
        split=0.038,
    ),
    PaletteGrade(
        "warm_neutral", "Warm neutrals with the blue drained from the sky.",
        affinity=[["sky_frac", 0.08, 0.6, 2.0], ["warm_frac", 0.35, 1.0, 1.5]],
        anchors=(0.0,), anchor_range=(60.0, 85.0), pull=0.35, off_desat=0.3, chroma_p95=0.10,
        wb_neutralize=0.15, tint_shadows=(0.0, 0.0), tint_mids=(0.0, 0.012), tint_highlights=(0.0, 0.022),
        # keep shadows clean + subtle warm/cool separation (split=0.018) to avoid sepia flattening
        sky_desat=0.55, skin_protect=0.7, split=0.018,
    ),
    PaletteGrade(
        "fire_ramp", "Hue climbs with brightness: red shadows, orange mids, yellow highlights.",
        affinity=[["warm_frac", 0.7, 1.0, 2.0], ["hue_conc", 0.7, 1.0, 1.0], ["mean_chroma", 0.04, 0.3, 1.0]],
        anchors=(0.0,), anchor_range=(45.0, 65.0), pull=0.7, off_desat=0.5, chroma_p95=0.20,
        tint_shadows=(-25.0, 0.040), tint_mids=(0.0, 0.030), tint_highlights=(35.0, 0.030),
    ),
    PaletteGrade(
        "dusty_accent", "Dusty, mostly neutral frame; the photo's one strong colour is kept as accent.",
        affinity=[["neutral_frac", 0.5, 1.0, 2.0], ["mean_chroma", 0.0, 0.04, 1.0]],
        anchors=(0.0,), anchor_range=FREE, pull=0.25, off_desat=0.55, chroma_p95=0.11,
        wb_neutralize=0.2, skin_protect=0.7, split=0.022,
    ),
    PaletteGrade(
        "neon", "Night lit by coloured light: the lights gather into a few strong hues (pink, cyan, amber, "
        "violet, whichever the photo has) over a quiet, cool-teal dark. Hues and amounts are assumptions.",
        # lights are a minority of the frame, and they come in more than one hue
        affinity=[["light_frac", 0.012, 0.30, 2.0], ["light_variety", 5.0, 12.0, 3.0], ["chroma_p95", 0.07, 0.4, 1.0]],
        anchors=(0.0,), pull=0.0, off_desat=0.0, chroma_p95=0.20, chroma_limit=(0.95, 1.4),
        wb_neutralize=0.0, skin_protect=0.35, hue_drift_scale=0.0, sat_highlights_scale=0.0, density_scale=0.0,
        chroma_knee=0.33, display_desat_start=0.8,
        # pink, cyan, amber, violet, acid green: offered; the photo's own lights pick which are used
        light_anchors=(350.0, 205.0, 62.0, 300.0, 138.0), light_pull=0.65, light_boost=0.35,
        ambient=(205.0, 0.034), ambient_desat=0.4,
    ),
]}


def compose(tonal: TonalStyle, palette: PaletteGrade) -> StyleSpec:
    """Merge a tonal style and a palette grade into the StyleSpec the planner solves."""
    k = tonal.chroma_scale

    def wash(t):
        return (t[0], t[1] * k)

    return StyleSpec(
        name=f"{tonal.name}+{palette.name}", title=f"{tonal.name} / {palette.name}",
        description=f"{tonal.description} {palette.description}",
        key=tonal.key, spread=tonal.spread, exposure_limit=tonal.exposure_limit,
        highlight_ceiling=tonal.highlight_ceiling, contrast_limit=tonal.contrast_limit,
        display_contrast=tonal.display_contrast, highlight_desat=tonal.highlight_desat,
        density=tonal.density * palette.density_scale,
        chroma_knee=tonal.chroma_knee if palette.chroma_knee is None else palette.chroma_knee,
        display_white=tonal.display_white, display_black=tonal.display_black,
        display_desat_start=palette.display_desat_start, light_anchors=palette.light_anchors,
        light_pull=palette.light_pull, light_boost=palette.light_boost, ambient=palette.ambient,
        light_keep=0.0 if (palette.light_anchors or palette.role_targets) else tonal.light_keep,
        ambient_desat=palette.ambient_desat, role_targets=palette.role_targets, role_reach=palette.role_reach, role_cast=palette.role_cast,
        tone_target=palette.tone_target, tone_reach=palette.tone_reach,
        vignette=tonal.vignette, glow=tonal.glow, display_mid=tonal.display_mid,
        hue_drift=tonal.hue_drift * palette.hue_drift_scale, skin_compress=tonal.skin_compress,
        sat_shadows=tonal.sat_shadows, sat_highlights=tonal.sat_highlights * palette.sat_highlights_scale,
        shadow_share=tonal.shadow_share, split=palette.split * k,
        local_tone=tonal.local_tone, local_contrast=tonal.local_contrast,
        wb_neutralize=palette.wb_neutralize, anchors=palette.anchors, anchor_range=palette.anchor_range,
        pull=palette.pull, off_desat=palette.off_desat, chroma_p95=palette.chroma_p95 * k,
        chroma_limit=palette.chroma_limit, tint_shadows=wash(palette.tint_shadows),
        tint_mids=wash(palette.tint_mids), tint_highlights=wash(palette.tint_highlights),
        sky_desat=palette.sky_desat, skin_protect=palette.skin_protect,
    )
