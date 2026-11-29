"""Depth separation: grade the subject and what lies behind / in front of it apart.

A colorist separates a subject from its surroundings with shaped masks. Here the mask is the
distance from the subject's plane in a depth map measured by a small model (vision/depth.py).
Deterministic operators then lower, cool and quieten the background and lower the foreground;
nothing moves at the subject's own depth. No blur, no vignette: the shape is the scene's own.

plan_depth()  decides where the subject's plane is and how much to separate
full_map()    brings the small depth map to the photo's size along the photo's own edges
"""
from __future__ import annotations

import cv2
import numpy as np

from ..color.spaces import WORKING, to_oklab
from ..ops import guided_upsample

# Amounts at full strength for a scene with clear depth (ASSUMPTIONS, judged on sheets 2026-11-14).
DEPTH_EV = 0.60        # stops: farthest background below the subject
DEPTH_FG_EV = 0.30     # stops: nearest foreground below the subject
DEPTH_COOL = 0.018     # Oklab chroma of the cool shift at the farthest background
DEPTH_DESAT = 0.22     # share of chroma removed at the farthest background
DEPTH_SUBJ_WARM = 0.006 # assumption (Sean Dalton warmth masking): subtle warmth on subject plane (< EDITOR_WARM mid)
MIN_RELIEF = 0.25      # below this the scene is flat (a wall, a far vista): no separation at all
FULL_RELIEF = 0.60     # from here the full amounts apply


def subject_plane(proxy, near_small, working=WORKING):
    """Nearness (0..1) of the plane the frame's interest sits on: the median of the depth map
    weighted by local tonal contrast and colour, favouring the centre, the farthest 3% (sky) left out."""
    x = np.asarray(proxy, dtype=np.float32)
    h, w = x.shape[:2]
    n = cv2.resize(np.asarray(near_small, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    st = np.log2(np.maximum(x @ working.luma.astype(np.float32), 1e-6) / 0.18)
    lab = to_oklab(x, working)
    c = np.hypot(lab[..., 1], lab[..., 2])
    detail = cv2.GaussianBlur(np.abs(st - cv2.GaussianBlur(st, (0, 0), max(h, w) / 25.0)), (0, 0), max(h, w) / 40.0)
    yy = (np.arange(h)[:, None] / h - 0.5) / 0.38
    xx = (np.arange(w)[None, :] / w - 0.5) / 0.38
    sal = (detail + 2.0 * c) * np.exp(-0.5 * (xx * xx + yy * yy)) * (n > 0.03)
    if float(sal.sum()) <= 0.0:
        return 0.5
    order = np.argsort(n, axis=None)
    cw = np.cumsum(sal.ravel()[order])
    return float(n.ravel()[order][np.searchsorted(cw, 0.5 * cw[-1])])


def plan_depth(proxy, near_small, relief, strength=1.0):
    """GradeParams fields for depth separation (all zero when the scene has no usable depth).

    relief: how much of the scene's distance range the map spans (vision.depth returns it)."""
    k = float(np.clip((relief - MIN_RELIEF) / (FULL_RELIEF - MIN_RELIEF), 0.0, 1.0)) * float(np.clip(strength, 0, 1))
    subj = subject_plane(proxy, near_small)
    # a subject on the far plane has no background to separate from; one on the nearest has no foreground
    back = k * min(1.0, subj / 0.25)
    # Scale background cooling down softly if the far background is already strongly warm (e.g. sunset)
    # so golden backdrops are not muddied grey-brown (Sean Dalton Mistake #4).
    x = np.asarray(proxy, dtype=np.float32)
    h, w = x.shape[:2]
    n = cv2.resize(np.asarray(near_small, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    far_mask = n < max(subj - 0.15, 0.05)
    cool_scale = 1.0
    if int(far_mask.sum()) > 50:
        lab = to_oklab(x, WORKING)
        ux, uy = float(np.cos(np.radians(50.0))), float(np.sin(np.radians(50.0)))
        far_warm = float((lab[..., 1][far_mask] * ux + lab[..., 2][far_mask] * uy).mean())
        cool_scale = float(np.clip(1.0 - 0.5 * max(0.0, (far_warm - 0.015) / 0.03), 0.5, 1.0))
    return {"depth_subject": subj, "depth_ev": DEPTH_EV * back, "depth_fg_ev": DEPTH_FG_EV * k,
            "depth_cool": DEPTH_COOL * back * cool_scale, "depth_desat": DEPTH_DESAT * back,
            "depth_subj_warm": DEPTH_SUBJ_WARM * back}


def full_map(near_small, rgb, working=WORKING):
    """The small nearness map at the photo's resolution, edges following the photo's luminance."""
    x = np.asarray(rgb)
    log_y = np.log2(np.maximum(x @ working.luma.astype(x.dtype), 1e-6) / 0.18)
    return guided_upsample(near_small, np.clip(log_y, -10.0, 8.0))
