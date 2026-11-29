"""Palette design read from reference pictures.

A reference is not copied. It is measured into a small design a colorist would recognise:

  roles    what colour the NON-light part of the frame has in its shadows, mids and highlights
           (mean Oklab a, b per tonal zone): the tonal colour separation of the look;
  accents  which hue families the light sources carry, and how strongly;
  tone     where the key sits and how wide the range is (reported, not imposed).

The planner then grades a photo TOWARD the design: each tonal zone of the photo's ambient moves a
fraction of the way from its own colour to the role's colour, and each of the photo's own light
families is offered the nearest accent. A photo with no pink light never gets pink.

Reference files stay local; only these numbers are kept.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..analysis.stats import HUE_BINS, make_proxy
from ..color.spaces import WORKING, to_oklab
from ..imageio import load_image
from ..ops.secondary import luminance_masks

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


@dataclass
class PaletteDesign:
    name: str
    sources: list = field(default_factory=list)
    roles: list = field(default_factory=list)        # [(a, b)] x 3: ambient colour in shadows, mids, highlights
    role_share: list = field(default_factory=list)   # how much of the ambient sits in each zone
    accents: list = field(default_factory=list)      # [(hue_deg, share, chroma)] of the light sources, strongest first
    chroma_p95: float = 0.15
    key: float = 0.0                                 # median, stops about 18% grey (display-referred reference)
    spread: float = 6.0
    tone: list = field(default_factory=list)          # display-referred stops: [key, p5, p95]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "PaletteDesign":
        d = json.loads(text)
        d["roles"] = [tuple(r) for r in d.get("roles", [])]
        d["accents"] = [tuple(a) for a in d.get("accents", [])]
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def describe(self) -> str:
        def hue(a, b):
            return f"hue {math.degrees(math.atan2(b, a)) % 360.0:3.0f} chroma {math.hypot(a, b):.3f}"
        lines = [f"design '{self.name}' from {len(self.sources)} reference(s): key {self.key:+.1f} stops, "
                 f"range {self.spread:.1f} stops, chroma p95 {self.chroma_p95:.3f}"]
        for z, r, s in zip(("shadows", "mids", "highlights"), self.roles, self.role_share):
            lines.append(f"  ambient {z:10s} {hue(*r)}  ({s:.0%} of the ambient)")
        for h, s, c in self.accents:
            lines.append(f"  light accent       hue {h:3.0f} chroma {c:.3f}  ({s:.0%} of the light colour)")
        return "\n".join(lines)


def _trim_frame(rgb):
    """Drop rows / columns that are a border: almost all white, or black across their length."""
    y = rgb @ WORKING.luma
    white = (rgb.min(-1) > 0.80)
    keep_r = (white.mean(1) < 0.6) & (y.max(1) > 0.004)
    keep_c = (white.mean(0) < 0.6) & (y.max(0) > 0.004)
    if keep_r.sum() < 8 or keep_c.sum() < 8:
        return rgb
    return rgb[keep_r][:, keep_c]


def _measure(rgb):
    x = _trim_frame(np.asarray(make_proxy(rgb), dtype=np.float64))
    y = np.maximum(x @ WORKING.luma, 1e-9)
    st = np.clip(np.log2(y / 0.18), -10.0, 8.0)
    med = float(np.median(st))
    lab = to_oklab(x, WORKING)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    lit = (st > med + 1.5) & (c > 0.05)
    amb = ~lit
    zones = luminance_masks(y, 0.18 * 2.0 ** med)
    roles, share = [], []
    for m in zones:
        w = m * amb
        tot = max(float(w.sum()), 1e-9)
        ma, mb = float((lab[..., 1] * w).sum() / tot), float((lab[..., 2] * w).sum() / tot)
        # The mean is diluted by the near-black, colourless part of every frame. What reads as
        # 'the colour of the dark' is the coloured part: keep the mean's HUE, take the zone's
        # upper-quartile chroma as its strength.
        sel = w > 0.5
        strength = float(np.percentile(c[sel], 75)) if sel.sum() > 50 else math.hypot(ma, mb)
        n = max(math.hypot(ma, mb), 1e-9)
        roles.append((ma / n * strength, mb / n * strength))
        share.append(tot)
    share = [s / max(sum(share), 1e-9) for s in share]
    hist = np.zeros(HUE_BINS)
    chroma_sum = np.zeros(HUE_BINS)
    if lit.any():
        hist, _ = np.histogram(h[lit], bins=HUE_BINS, range=(0.0, 360.0), weights=c[lit])
        chroma_sum = hist.copy()
        count, _ = np.histogram(h[lit], bins=HUE_BINS, range=(0.0, 360.0))
        chroma_sum = np.where(count > 0, hist / np.maximum(count, 1), 0.0)
    q5, q95 = np.percentile(st, [5, 95])
    return {"roles": roles, "share": share, "hist": hist, "bin_chroma": chroma_sum,
            "chroma_p95": float(np.percentile(c, 95)), "key": med, "spread": float(q95 - q5),
            "p5": float(q5), "p95": float(q95)}


def _accents(hist, bin_chroma, max_n: int = 5, min_share: float = 0.07):
    total = float(hist.sum())
    if total <= 0.0:
        return []
    p = hist / total
    sm = 0.25 * np.roll(p, 1) + 0.5 * p + 0.25 * np.roll(p, -1)
    n = len(p)
    step = 360.0 / n
    peaks = [i for i in range(n) if sm[i] >= sm[i - 1] and sm[i] > sm[(i + 1) % n]]
    out = []
    for i in sorted(peaks, key=lambda j: -sm[j]):
        idx = [(i - 1) % n, i, (i + 1) % n]
        s = float(p[idx].sum())
        if s < min_share:
            continue
        ang = np.radians((np.array(idx) + 0.5) * step)
        hue = math.degrees(math.atan2(float((p[idx] * np.sin(ang)).sum()), float((p[idx] * np.cos(ang)).sum()))) % 360.0
        chroma = float((bin_chroma[idx] * p[idx]).sum() / max(s, 1e-9))
        out.append((round(hue, 1), round(s, 3), round(chroma, 4)))
    return out[:max_n]


def build_design(paths, name: str) -> PaletteDesign:
    """Measure one or more reference pictures into one design (pictures weigh equally)."""
    ms, used = [], []
    for p in paths:
        try:
            ms.append(_measure(load_image(p)))
            used.append(Path(p).name)
        except Exception:
            continue
    if not ms:
        raise ValueError("no readable reference picture")
    roles = [tuple(float(np.mean([m["roles"][i][k] for m in ms])) for k in (0, 1)) for i in range(3)]
    share = [float(np.mean([m["share"][i] for m in ms])) for i in range(3)]
    hist = np.sum([m["hist"] / max(float(m["hist"].sum()), 1e-9) for m in ms], axis=0)
    bin_chroma = np.max([m["bin_chroma"] for m in ms], axis=0)
    return PaletteDesign(name=name, sources=used, roles=roles, role_share=share,
                         accents=_accents(hist, bin_chroma),
                         chroma_p95=float(np.mean([m["chroma_p95"] for m in ms])),
                         key=float(np.mean([m["key"] for m in ms])), spread=float(np.mean([m["spread"] for m in ms])),
                         tone=[float(np.mean([m[q] for m in ms])) for q in ("key", "p5", "p95")])


def build_design_from_folder(folder, name: str | None = None) -> PaletteDesign:
    folder = Path(folder)
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXT)
    return build_design(files, name or folder.name.strip().lower().replace(" ", "_"))


def register(design: PaletteDesign, role_reach: float = 1.0, tone_reach: float = 0.6,
             role_cast: float = 1.0, ambient_desat: float = 0.3) -> str:
    """Make the design available as a palette grade. Returns the palette name to pass to the planner."""
    from ..styles.looks import PALETTES, TONAL, PaletteGrade
    pname = f"design:{design.name}"
    PALETTES[pname] = PaletteGrade(
        pname, f"Graded toward the palette design '{design.name}' (read from {len(design.sources)} reference pictures).",
        anchors=(0.0,), pull=0.0, off_desat=0.0, chroma_p95=design.chroma_p95, chroma_limit=(0.9, 1.4),
        wb_neutralize=0.0, skin_protect=0.85, hue_drift_scale=0.0, sat_highlights_scale=0.0, density_scale=0.3,
        chroma_knee=0.33, display_desat_start=0.8,
        light_anchors=tuple(a[0] for a in design.accents), light_pull=0.7, light_boost=0.4, ambient_desat=ambient_desat,
        role_targets=tuple(tuple(r) for r in design.roles), role_reach=role_reach, role_cast=role_cast,   # 1 = all the way to the design (user: "go max")
        tone_target=tuple(design.tone), tone_reach=tone_reach,
        design=True, design_dark=is_dark(design),
    )
    # offered only to the tonal styles whose light matches the references' light
    offer = ("dusk", "night") if is_dark(design) else ("day_hard", "day_soft", "atmosphere", "dusk")
    for name, t in TONAL.items():
        if name in offer:
            t.palettes[pname] = 1.0
        else:
            t.palettes.pop(pname, None)
    return pname


DARK_KEY = -1.2      # display stops: references keyed lower than this are night / low-key designs


def is_dark(design: PaletteDesign) -> bool:
    return (design.tone[0] if design.tone else design.key) < DARK_KEY


def design_fit(stats, accents, max_deg: float = 40.0) -> float:
    """0..1: how much of this photo's light-source colour sits near one of the design's accents.

    A design whose accents the photo does not have would have to repaint the lights to apply, which
    is what 'grade, do not copy' forbids; such a design scores low and loses to other looks.
    Photos without coloured lights get 0.5 from this term (it says nothing either way).
    """
    hist = np.asarray(stats.light_hue_hist or [], dtype=np.float64)
    if not accents:
        return 0.5
    if hist.size == 0 or hist.sum() <= 0.0 or stats.light_frac < 0.005:
        return 0.5
    centers = (np.arange(hist.size) + 0.5) * (360.0 / hist.size)
    near = np.zeros(hist.size, dtype=bool)
    for h, _share, _c in accents:
        near |= np.abs((centers - h + 180.0) % 360.0 - 180.0) <= max_deg
    return float(hist[near].sum() / hist.sum())


LIBRARY: dict = {}       # palette name -> PaletteDesign, for designs registered from the library


def load_library(ref_root="Ref", looks_dir="looks") -> list:
    """Every sub-folder of `ref_root` becomes a registered design (cached as looks/<name>.json and
    re-read only when a reference picture is newer than the cache). Returns the palette names."""
    ref_root, looks_dir = Path(ref_root), Path(looks_dir)
    names = []
    if not ref_root.is_dir():
        return names
    looks_dir.mkdir(parents=True, exist_ok=True)
    for folder in sorted(p for p in ref_root.iterdir() if p.is_dir()):
        pics = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXT]
        if not pics:
            continue
        name = folder.name.strip().lower().replace(" ", "_")
        cache = looks_dir / f"{name}.json"
        if cache.exists() and cache.stat().st_mtime >= max(f.stat().st_mtime for f in pics):
            des = PaletteDesign.from_json(cache.read_text(encoding="utf-8"))
            if not des.tone:                          # cache from before tone was measured
                des = build_design(pics, name)
        else:
            des = build_design(pics, name)
        cache.write_text(des.to_json() + "\n", encoding="utf-8")
        pname = register(des)
        LIBRARY[pname] = des
        names.append(pname)
    return names
