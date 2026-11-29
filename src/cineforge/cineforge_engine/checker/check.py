"""Checker: measure what a grade did and flag the failures a colorist would reject.

Compares the neutral rendering of the photo with the graded rendering (both display-encoded).
Thresholds are first-pass values.
"""
from __future__ import annotations

import numpy as np

from ..color.spaces import SRGB, srgb_eotf, to_oklab
from ..ops.secondary import skin_not_light

LIMITS = {
    "crushed_added": 0.10,      # extra share of pixels pushed to near-black
    "clipped_added": 0.03,      # extra share pushed to near-white
    "skin_hue_shift": 12.0,     # degrees, mean hue of skin-like pixels
    "skin_chroma_ratio": (0.6, 1.5),
    "chroma_p99": 0.30,         # garish colour
    "gm_cast": 0.018,           # assumption (Sean Dalton Mistake #5): Oklab 'a' drift on near-neutrals
}


def _lab(enc):
    return to_oklab(srgb_eotf(np.clip(np.asarray(enc, dtype=np.float64), 0.0, 1.0)), SRGB)


def check_grade(neutral_enc, graded_enc) -> dict:
    """Returns {"metrics": {...}, "flags": [...]}. Empty flags = nothing objectionable was measured."""
    a, b = _lab(neutral_enc), _lab(graded_enc)
    la, lb = np.asarray(neutral_enc).max(-1), np.asarray(graded_enc).max(-1)
    m = {
        "crushed_before": float((la < 0.02).mean()), "crushed_after": float((lb < 0.02).mean()),
        "clipped_before": float((np.asarray(neutral_enc).min(-1) > 0.985).mean()),
        "clipped_after": float((np.asarray(graded_enc).min(-1) > 0.985).mean()),
        "chroma_p99": float(np.percentile(np.hypot(b[..., 1], b[..., 2]), 99)),
    }
    # display-referred stops about the frame's median lightness (Oklab L ~ cube root of luminance)
    lum = np.maximum(a[..., 0], 1e-4) ** 3
    stops = np.log2(lum / max(float(np.median(lum)), 1e-6))
    skin = skin_not_light(a, stops)
    w = float(skin.sum())
    m["skin_frac"] = w / skin.size
    flags = []
    if m["skin_frac"] > 0.01:
        ha = np.arctan2((a[..., 2] * skin).sum(), (a[..., 1] * skin).sum())
        hb = np.arctan2((b[..., 2] * skin).sum(), (b[..., 1] * skin).sum())
        m["skin_hue_shift"] = float(abs((np.degrees(hb - ha) + 180.0) % 360.0 - 180.0))
        # saturation (chroma relative to lightness), so a deliberately darker grade is not read as
        # skin losing its colour: in Oklab, chroma falls with lightness at constant saturation
        ca = (np.hypot(a[..., 1], a[..., 2]) / np.maximum(a[..., 0], 0.05) * skin).sum() / w
        cb = (np.hypot(b[..., 1], b[..., 2]) / np.maximum(b[..., 0], 0.05) * skin).sum() / w
        m["skin_chroma_ratio"] = float(cb / max(ca, 1e-6))
        if m["skin_hue_shift"] > LIMITS["skin_hue_shift"]:
            flags.append("skin_hue")
        lo, hi = LIMITS["skin_chroma_ratio"]
        if not lo <= m["skin_chroma_ratio"] <= hi:
            flags.append("skin_chroma")
    if m["crushed_after"] - m["crushed_before"] > LIMITS["crushed_added"]:
        flags.append("crushed_blacks")
    if m["clipped_after"] - m["clipped_before"] > LIMITS["clipped_added"]:
        flags.append("clipped_whites")
    if m["chroma_p99"] > LIMITS["chroma_p99"]:
        flags.append("garish")
    ca_pix = np.hypot(a[..., 1], a[..., 2])
    cb_pix = np.hypot(b[..., 1], b[..., 2])
    near_n = ca_pix < 0.025
    if int(near_n.sum()) >= 50:
        gm = float(b[..., 1][near_n].mean() - a[..., 1][near_n].mean())
        m["neutral_gm_drift"] = gm
        if abs(gm) > LIMITS["gm_cast"]:
            flags.append("gm_cast")
    def _disp(lab_arr, c_arr):
        cm = c_arr > 0.02
        if int(cm.sum()) < 50:
            return 0.0
        ang = np.arctan2(lab_arr[..., 2][cm], lab_arr[..., 1][cm])
        w_c = c_arr[cm]
        r_len = np.hypot((w_c * np.cos(ang)).sum(), (w_c * np.sin(ang)).sum()) / max(float(w_c.sum()), 1e-9)
        return float(1.0 - r_len)
    db_disp, da_disp = _disp(a, ca_pix), _disp(b, cb_pix)
    if db_disp > 0.25:
        m["hue_disp_ratio"] = float(da_disp / db_disp)
    return {"metrics": m, "flags": flags}
