"""A style is DATA: what light it needs, and what tone and palette it aims for.

It never contains fixed grade parameters. The planner (planner/tonalgrade.py) reads the photo's
measurements and solves the parameters that bring THIS photo to the style's targets.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class StyleSpec:
    name: str
    title: str = ""
    description: str = ""
    # --- which photos suit it: [feature, lo, hi, weight]; feature names from ImageStats.features()
    affinity: list = field(default_factory=list)
    # --- tone targets (stops relative to 18% grey)
    key: float = 0.0                      # where the median should sit
    spread: float = 6.0                   # p5..p95 range
    exposure_limit: tuple = (-2.0, 2.0)   # how far the planner may move exposure
    highlight_ceiling: float = 4.5        # p99 may not be pushed above this
    contrast_limit: tuple = (0.75, 1.5)
    display_contrast: float = 1.4
    wb_neutralize: float = 0.0            # 0 keep the photo's cast .. 1 neutralise it first
    # --- palette
    anchors: tuple = (0.0,)               # template: hue offsets from the primary anchor
    anchor_range: tuple = (0.0, 360.0)    # Oklch degrees the primary anchor may be fitted within
    pull: float = 0.0                     # hue pull toward the palette, 0..1
    off_desat: float = 0.0                # desaturate off-palette hues, 0..1
    chroma_p95: float = 0.14              # target 95th-percentile Oklab chroma
    chroma_limit: tuple = (0.7, 1.3)
    # --- zone washes: (hue offset from primary anchor, chroma)
    tint_shadows: tuple = (0.0, 0.0)
    tint_mids: tuple = (0.0, 0.0)
    tint_highlights: tuple = (0.0, 0.0)
    hue_vs_hue: tuple = ()                # optional [(hue_deg, delta_deg), ...] scaled by strength
    skip_editor_warm: bool = False        # suppress generic EDITOR_WARM wash on intentional cool looks
    # --- other moves
    sky_desat: float = 0.0                # 0..1, pull chroma out of blue sky when sky is present
    skin_protect: float = 0.0             # 0..1, how much skin is shielded from the Oklab stage
    highlight_desat: float = 0.0
    density: float = 0.0
    chroma_knee: float = 0.0              # soft ceiling on Oklab chroma (0 = off)
    hue_drift: float = 0.0                # intensity-dependent hue drift
    skin_compress: float = 0.0            # gather hues around the skin axis
    sat_shadows: float = 0.0              # chroma removed toward black
    sat_highlights: float = 0.0           # chroma removed toward white
    local_tone: float = 0.0               # zones follow the edge-aware base layer
    local_contrast: float = 1.0           # detail gain about the base layer
    shadow_share: float = 0.5             # share of the tonal range placed below the key (0.5 = symmetric)
    split: float = 0.0                    # warm/cool separation by tone: Oklab chroma at full strength
    display_mid: float = 0.18             # display-linear level of scene 18% grey
    display_desat_start: float = 0.55     # display luminance where colour starts giving way to white
    # --- light sources against ambient (night looks)
    light_anchors: tuple = ()             # hues the light sources may gather to; the photo picks which
    light_pull: float = 0.0
    light_boost: float = 0.0
    ambient: tuple = (0.0, 0.0)           # (hue, chroma) wash on the non-light part of the frame
    ambient_desat: float = 0.0
    light_keep: float = 0.0               # light sources keep their hue (night looks without light anchors)
    # --- palette design: ambient colour the look wants in shadows / mids / highlights, Oklab (a, b)
    role_targets: tuple = ()
    role_reach: float = 0.0               # fraction of the way the photo's own zone colour is moved
    tone_target: tuple = ()               # palette design: reference [key, p5, p95] in DISPLAY stops
    role_cast: float = 1.0                # 1 = take the design's overall cast too; 0 = only its separation
                                          # between tonal zones, laid over the photo's own balance
    cine: float = 0.0                     # cinema dial: 0 = photo-editor tone, 1 = the film median for this light
    tone_reach: float = 0.0               # fraction of the way the look's own tone moves to the reference's
    # --- finishing (display and spatial)
    display_white: float = 1.0            # display-linear level of peak white
    display_black: float = 0.0            # display-linear floor under black
    vignette: float = 0.0                 # stops at the corners
    glow: float = 0.0                     # diffusion glow mix

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "StyleSpec":
        kw = dict(d)
        for k in ("exposure_limit", "contrast_limit", "anchors", "anchor_range", "chroma_limit",
                  "tint_shadows", "tint_mids", "tint_highlights", "light_anchors", "ambient", "tone_target"):
            if k in kw:
                kw[k] = tuple(kw[k])
        if "role_targets" in kw:
            kw["role_targets"] = tuple(tuple(r) for r in kw["role_targets"])
        if "hue_vs_hue" in kw:
            kw["hue_vs_hue"] = tuple(tuple(p) for p in kw["hue_vs_hue"])
        return cls(**kw)

    @classmethod
    def from_json(cls, text: str) -> "StyleSpec":
        return cls.from_dict(json.loads(text))
