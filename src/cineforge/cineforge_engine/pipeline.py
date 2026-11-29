"""The fixed node stack. Styles change parameters, never structure.

Order (scene-referred, working space BT.2020):
  exposure -> CDL primaries -> contrast -> [Oklab stage: hue curves -> palette map -> tints ->
  chroma/density -> highlight desaturation, optionally protected by a mask] -> glow -> vignette
  -> display render
Hue curves run first so they select on source hues; tints run after the palette map so a
hue-vs-tone ramp (e.g. red shadows -> yellow highlights) is not pulled back to the anchor.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from .color.spaces import WORKING, RGBSpace, from_oklab, to_oklab
from .display import DisplayParams, render_display
from .ops.secondary import SKIN_HUE, skin_not_light, toe_taper
from .ops import (
    cdl, chroma_density, exposure, glow, highlight_desat, hue_curves, log_contrast, luminance_masks,
    light_mask, light_split, local_contrast, palette_map, skin_compress, tint, tonal_saturation, tone_base,
    hue_drift, vignette, zone_exposure,
)

STACK = (
    "exposure", "cdl", "contrast", "zone_exposure", "local_contrast", "hue_curves", "skin_compress", "hue_drift",
    "palette_map", "light_split", "tint", "chroma_density", "tonal_saturation",
    "highlight_desat", "glow", "vignette", "display",
)


@dataclass
class GradeParams:
    exposure: float = 0.0
    slope: tuple = (1.0, 1.0, 1.0)
    offset: tuple = (0.0, 0.0, 0.0)
    power: tuple = (1.0, 1.0, 1.0)
    saturation: float = 1.0
    contrast: float = 1.0
    pivot: float = 0.18
    contrast_channel_mix: float = 0.0
    shadows_ev: float = 0.0               # zone exposure in stops: shadows and highlights placed separately
    highlights_ev: float = 0.0
    local_tone: float = 0.0               # 0..1: zones follow the edge-aware base layer (regions, not pixels)
    local_contrast: float = 1.0           # detail gain about the edge-aware base layer (1 = off)
    local_radius: float = 0.03            # base layer window, fraction of the frame diagonal
    tint_shadows: tuple = (0.0, 0.0)      # (hue_deg, chroma) in Oklch
    tint_mids: tuple = (0.0, 0.0)
    tint_highlights: tuple = (0.0, 0.0)
    hue_vs_hue: list = field(default_factory=list)   # [(hue_deg, delta_deg), ...]
    hue_vs_sat: list = field(default_factory=list)   # [(hue_deg, delta_fraction), ...]
    hue_vs_lum: list = field(default_factory=list)   # [(hue_deg, delta_L), ...]
    palette_anchors: list = field(default_factory=list)  # Oklch hue angles, degrees
    palette_pull: float = 0.0
    palette_off_desat: float = 0.0
    light_anchors: list = field(default_factory=list)   # hues the light sources gather to
    light_pull: float = 0.0
    light_boost: float = 0.0              # chroma gain on light sources
    ambient: tuple = (0.0, 0.0)           # (hue_deg, chroma) wash on everything that is not a light
    ambient_mid: tuple = (0.0, 0.0)       # with ambient_high: washes by tonal zone (ambient = shadows)
    ambient_high: tuple = (0.0, 0.0)
    ambient_desat: float = 0.0            # chroma removed from everything that is not a light
    light_keep: float = 0.0               # 0..1: light sources keep their own HUE through the colour stage
    chroma: float = 1.0
    density: float = 0.0
    chroma_knee: float = 0.0              # 0 = off; else soft ceiling on Oklab chroma
    hue_drift: float = 0.0                # intensity-dependent hue drift (ops.secondary.HUE_DRIFT)
    skin_compress: float = 0.0            # 0..1 gather hues around the skin axis
    skin_protect: float = 0.0             # 0..1 post-tone parallel skin protection against palette/tints
    sat_shadows: float = 0.0              # 0..1 chroma removed toward black
    sat_highlights: float = 0.0           # 0..1 chroma removed toward white
    highlight_desat: float = 0.0
    # --- depth separation (needs a nearness map passed to render; without one these do nothing).
    # Everything is measured from the subject's plane: nothing moves AT the subject.
    depth_subject: float = 0.5            # nearness (0 far .. 1 near) of the subject's plane
    depth_ev: float = 0.0                 # stops the farthest background is lowered
    depth_fg_ev: float = 0.0              # stops the nearest foreground (in front of the subject) is lowered
    depth_cool: float = 0.0               # Oklab chroma of the cool shift at the farthest background
    depth_desat: float = 0.0              # 0..1 chroma removed at the farthest background
    depth_subj_warm: float = 0.0          # Oklab chroma of subtle warmth on the subject plane (warmth masking)
    glow: float = 0.0                     # 0..1 mix of a wide scene-linear blur (2-D images only)
    glow_radius: float = 0.012            # Gaussian sigma, fraction of the diagonal
    vignette: float = 0.0                 # stops of darkening at the corners (2-D images only)
    display: DisplayParams = field(default_factory=DisplayParams)

    def oklab_stage_is_neutral(self) -> bool:
        return (
            self.tint_shadows[1] == 0.0 and self.tint_mids[1] == 0.0 and self.tint_highlights[1] == 0.0
            and not (self.hue_vs_hue or self.hue_vs_sat or self.hue_vs_lum)
            and not (self.palette_anchors and (self.palette_pull or self.palette_off_desat))
            and not (self.light_anchors and self.light_pull) and self.light_boost == 0.0
            and self.ambient[1] == 0.0 and self.ambient_desat == 0.0
            and self.ambient_mid[1] == 0.0 and self.ambient_high[1] == 0.0
            and self.chroma == 1.0 and self.density == 0.0 and self.highlight_desat == 0.0
            and self.chroma_knee == 0.0 and self.hue_drift == 0.0 and self.skin_compress == 0.0
            and self.sat_shadows == 0.0 and self.sat_highlights == 0.0
        )

    def depth_is_neutral(self) -> bool:
        return (self.depth_ev == 0.0 and self.depth_fg_ev == 0.0 and self.depth_cool == 0.0
                and self.depth_desat == 0.0 and self.depth_subj_warm == 0.0)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "GradeParams":
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown grade parameters: {sorted(extra)}")
        kw = dict(d)
        for k in ("slope", "offset", "power", "tint_shadows", "tint_mids", "tint_highlights", "ambient",
                  "ambient_mid", "ambient_high"):
            if k in kw:
                kw[k] = tuple(kw[k])
        for k in ("hue_vs_hue", "hue_vs_sat", "hue_vs_lum"):
            if k in kw:
                kw[k] = [tuple(p) for p in kw[k]]
        if "display" in kw:
            kw["display"] = DisplayParams(**kw["display"])
        return cls(**kw)

    @classmethod
    def from_json(cls, text: str) -> "GradeParams":
        return cls.from_dict(json.loads(text))


def grade_linear(rgb, p: GradeParams, working: RGBSpace = WORKING, protect=None, near=None):
    """Apply the grading stages (everything before display rendering).

    protect: optional (H, W) or (...,) array in 0..1; where it is 1 the Oklab-stage moves are
    suppressed (use for skin or other memory colours).
    """
    x = _tone_stage(rgb, p, working)
    if near is None or p.depth_is_neutral() or np.ndim(x) != 3:
        near = None
    if not p.oklab_stage_is_neutral() or near is not None:
        x = _oklab_stage(x, p, working, protect, near)
    return vignette(glow(x, p.glow, p.glow_radius), p.vignette)


def _tone_stage(rgb, p: GradeParams, working: RGBSpace):
    """Exposure, CDL, contrast and the (spatial, edge-aware) zone and local-contrast moves."""
    x = exposure(rgb, p.exposure)
    x = cdl(x, p.slope, p.offset, p.power, p.saturation, working)
    x = log_contrast(x, p.contrast, p.pivot, working, p.contrast_channel_mix)
    base = None
    if np.ndim(x) == 3 and (p.local_tone > 0.0 or p.local_contrast != 1.0) and (
            p.shadows_ev or p.highlights_ev or p.local_contrast != 1.0):
        ly = np.log2(np.maximum(x @ working.luma.astype(x.dtype), 1e-9) / p.pivot)
        base = tone_base(ly, p.local_radius)
    x = zone_exposure(x, p.pivot, p.shadows_ev, p.highlights_ev, working, base, p.local_tone)
    if base is not None and p.local_contrast != 1.0:
        ly = np.log2(np.maximum(x @ working.luma.astype(x.dtype), 1e-9) / p.pivot)
        x = local_contrast(x, ly, tone_base(ly, p.local_radius), p.local_contrast)
    return x


DEPTH_COOL_HUE = 230.0      # the cool end of the warm/cool axis (opposite the skin axis, 50 deg)


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _oklab_stage(x, p: GradeParams, working: RGBSpace, protect, near=None):
    far = None
    if near is not None:                   # distance from the subject's plane, eased: 0 at the subject
        n = np.asarray(near, dtype=x.dtype)
        far = _ease((p.depth_subject - n) / max(p.depth_subject, 1e-3))
        fg = _ease((n - p.depth_subject) / max(1.0 - p.depth_subject, 1e-3))
        if p.depth_ev or p.depth_fg_ev:
            x = x * (2.0 ** -(p.depth_ev * far + p.depth_fg_ev * fg))[..., None].astype(x.dtype)
    lab0 = to_oklab(x, working)
    y = np.maximum(x @ working.luma.astype(x.dtype), 1e-9)
    sh, mid, hi = luminance_masks(y, p.pivot)
    stops = np.log2(y / p.pivot)
    lab = hue_curves(lab0, p.hue_vs_hue, p.hue_vs_sat, p.hue_vs_lum)
    lab_skin = skin_compress(lab, p.skin_compress)
    lab = hue_drift(lab_skin, stops, p.hue_drift)
    lab = palette_map(lab, p.palette_anchors, p.palette_pull, p.palette_off_desat)
    lab = light_split(lab, stops, p.light_anchors, p.light_pull, p.light_boost, p.ambient, p.ambient_desat,
                      ambient_mid=p.ambient_mid, ambient_high=p.ambient_high)
    lab = tint(lab, (sh, mid, hi), p.tint_shadows, p.tint_mids, p.tint_highlights)
    lab = chroma_density(lab, p.chroma, p.density, p.chroma_knee)
    lab = tonal_saturation(lab, stops, p.sat_shadows, p.sat_highlights)
    lab = highlight_desat(lab, hi, p.highlight_desat)
    if p.light_keep > 0.0:                 # a lit sign is not repainted by a palette: hue back, chroma kept
        m = (light_mask(lab0, stops) * p.light_keep)[..., None]
        c0 = np.maximum(np.hypot(lab0[..., 1], lab0[..., 2]), 1e-9)[..., None]
        c1 = np.hypot(lab[..., 1], lab[..., 2])[..., None]
        lab = np.array(lab, copy=True)
        lab[..., 1:] = lab[..., 1:] + (lab0[..., 1:] / c0 * c1 - lab[..., 1:]) * m
    if far is not None and (p.depth_cool or p.depth_desat or p.depth_subj_warm):
        lab = np.array(lab, copy=True)
        lab[..., 1:] *= (1.0 - p.depth_desat * far)[..., None]
        toe = toe_taper(lab[..., 0])           # lightness is not changed below: one taper serves both shifts
        w = (far * (1.0 - hi) * toe * p.depth_cool).astype(lab.dtype)      # whites and blacks stay neutral
        lab[..., 1] += w * float(np.cos(np.radians(DEPTH_COOL_HUE)))
        lab[..., 2] += w * float(np.sin(np.radians(DEPTH_COOL_HUE)))
        if p.depth_subj_warm != 0.0:
            subj_m = ((1.0 - far) * (1.0 - fg) * (1.0 - hi) * toe).astype(lab.dtype)
            lab[..., 1] += subj_m * p.depth_subj_warm * float(np.cos(np.radians(SKIN_HUE)))
            lab[..., 2] += subj_m * p.depth_subj_warm * float(np.sin(np.radians(SKIN_HUE)))
    if protect is not None:
        keep = (1.0 - np.asarray(protect))[..., None]
        lab = lab0 + (lab - lab0) * keep
    elif p.skin_protect > 0.0:             # post-tone, parallel-strip skin shield; preserves skin_compress
        prot_auto = (skin_not_light(lab0, stops) * p.skin_protect)[..., None]
        lab = lab_skin + (lab - lab_skin) * (1.0 - prot_auto)
    return from_oklab(lab, working)


def render(rgb, p: GradeParams, working: RGBSpace = WORKING, protect=None, near=None):
    """Grade + display render: scene-referred linear in, display-encoded [0, 1] out.

    Large images run the per-pixel stages (Oklab stage, display transform, gamut mapping) in
    horizontal strips on several threads. Those stages have no spatial component, so the result is
    the same as the single pass; the spatial tone stage always runs on the whole frame first.
    """
    x = np.asarray(rgb)
    if x.ndim != 3 or x.shape[0] * x.shape[1] < PARALLEL_MIN_PIXELS or p.glow != 0.0 or p.vignette != 0.0:
        return render_display(grade_linear(x, p, working, protect, near), p.display, working)
    x = _tone_stage(x, p, working)
    near = None if (near is None or p.depth_is_neutral()) else np.asarray(near)
    neutral = p.oklab_stage_is_neutral() and near is None
    prot = None if protect is None else np.asarray(protect)
    h = x.shape[0]
    n = max(1, min(os.cpu_count() or 1, 12))
    edges = np.linspace(0, h, min(h, n * 3) + 1).astype(int)
    out = np.empty(x.shape, dtype=np.float32)

    def work(i):
        a, b = edges[i], edges[i + 1]
        y = x[a:b]
        if not neutral:
            y = _oklab_stage(y, p, working, None if prot is None else prot[a:b],
                             None if near is None else near[a:b])
        out[a:b] = render_display(y, p.display, working)

    with ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(work, range(len(edges) - 1)))
    return out


PARALLEL_MIN_PIXELS = 3_000_000
