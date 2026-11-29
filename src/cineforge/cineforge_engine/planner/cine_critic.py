"""CineCritic: Same-scene pairwise contrastive critic + closed-loop proxy optimizer.

Scores candidate grades rendered on a 384px proxy using:
  1. Batched SigLIP 2 embedding shift (emb(grade) - emb(neutral)) along the learned
     editorial/cinema grading direction (trained purely on same-scene contrast pairs).
  2. Zero-leakage Master Cinema alignment (d_sim_cinema): whether the grade moves the photo
     closer to top-20 matching-scene cinema frames in reference/filmlib.npz.
  3. 12 colorimetric craft features (shadow cleanliness, hue separation gain, chroma & tonal
     spread balance, subject-vs-background warmth/luma/chroma contrast, split contrast,
     neutral G/M balance, deep-shadow chroma cap, skin safety, clip/crush penalties).

Models only measure and rank rendered candidates; deterministic CineForge operators perform
100% of pixel manipulation, and check_grade() hard-vetoes any unsafe candidate.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..analysis.stats import ImageStats
from ..checker.check import check_grade
from ..color.spaces import SRGB, WORKING, srgb_eotf, to_oklab
from ..display import render_display, scene_white
from ..ops.secondary import SKIN_HUE, luminance_masks
from ..pipeline import GradeParams, grade_linear
from ..styles.spec import StyleSpec

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "models" / "cine_critic.npz"  # src/cineforge/data/models
_cache: dict = {}

CRAFT_NAMES = (
    "shadow_clean",
    "hue_disp_gain",
    "chroma_balance",
    "spread_balance",
    "subj_warm_gain",
    "subj_luma_gain",
    "subj_chroma_gain",
    "split_contrast",
    "gm_neutrality",
    "dark_chroma_excess",
    "skin_safety",
    "clip_crush_penalty",
)
BAD_FLAGS = frozenset({"skin_hue", "skin_chroma", "garish", "crushed_blacks", "clipped_whites"})
SWITCH_MARGIN = 0.04   # require at least this score margin over base_cinema to switch recipes
UX_SKIN = math.cos(math.radians(SKIN_HUE))
UY_SKIN = math.sin(math.radians(SKIN_HUE))


def available(path: Path | str | None = None) -> bool:
    return Path(path or MODEL_PATH).exists()


def load_model(path: Path | str | None = None):
    p = Path(path or MODEL_PATH)
    if not p.exists():
        return None
    key = (str(p), p.stat().st_mtime)
    if _cache.get("key") != key:
        z = np.load(p, allow_pickle=False)
        mdl = {k: z[k] for k in z.files}
        mdl["w_emb"] = mdl["w_emb"].astype(np.float64)
        mdl["w_cinema"] = float(mdl["w_cinema"])
        mdl["w_craft"] = mdl["w_craft"].astype(np.float64)
        mdl["scalar_scale"] = mdl["scalar_scale"].astype(np.float64)
        mdl["emb_scale"] = float(z["emb_scale"]) if "emb_scale" in z.files else 1.0
        _cache["mdl"], _cache["key"] = mdl, key
    return _cache["mdl"]


def _fit_side(enc: np.ndarray, max_side: int = 384) -> np.ndarray:
    h, w = enc.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return np.clip(np.asarray(enc, dtype=np.float32), 0.0, 1.0)
    k = max_side / m
    return np.clip(
        cv2.resize(np.asarray(enc, dtype=np.float32), (max(1, round(w * k)), max(1, round(h * k))),
                   interpolation=cv2.INTER_AREA),
        0.0, 1.0,
    )


def _hue_disp(lab: np.ndarray, c: np.ndarray) -> float:
    m = c > 0.02
    if int(m.sum()) < 50:
        return 0.0
    ang = np.arctan2(lab[..., 2][m], lab[..., 1][m])
    w = c[m]
    r_len = np.hypot((w * np.cos(ang)).sum(), (w * np.sin(ang)).sum()) / max(float(w.sum()), 1e-9)
    return float(1.0 - r_len)


def _measure_state(enc: np.ndarray, subj_w: np.ndarray | None = None):
    lab = to_oklab(srgb_eotf(enc.astype(np.float64)), SRGB)
    lum = np.maximum(lab[..., 0], 1e-4) ** 3
    med_y = max(float(np.median(lum)), 1e-6)
    st = np.clip(np.log2(lum / 0.18), -10.0, 8.0)
    c = np.hypot(lab[..., 1], lab[..., 2])
    sh_m, mid_m, hi_m = luminance_masks(lum, med_y)

    c_sh = float((c * sh_m).sum() / max(float(sh_m.sum()), 1e-6))
    c_mid = float((c * mid_m).sum() / max(float(mid_m.sum()), 1e-6))
    deep = lab[..., 0] < 0.30
    c_deep = float(c[deep].mean()) if int(deep.sum()) >= 30 else c_sh

    def zone_ab(m):
        w = max(float(m.sum()), 1e-6)
        return float((lab[..., 1] * m).sum() / w), float((lab[..., 2] * m).sum() / w)

    sh_ab, hi_ab = zone_ab(sh_m), zone_ab(hi_m)
    split_mag = float(math.hypot(hi_ab[0] - sh_ab[0], hi_ab[1] - sh_ab[1]))

    if subj_w is None:
        hh, ww = st.shape
        detail = cv2.GaussianBlur(np.abs(st - cv2.GaussianBlur(st, (0, 0), max(hh, ww) / 25.0)), (0, 0), max(hh, ww) / 40.0)
        yy = (np.arange(hh)[:, None] / hh - 0.5) / 0.38
        xx = (np.arange(ww)[None, :] / ww - 0.5) / 0.38
        sal = (detail + 4.0 * c) * np.exp(-0.5 * (xx * xx + yy * yy))
        sal_n = sal / max(float(sal.max()), 1e-9)
        subj_w = np.clip((sal_n - 0.35) / 0.65, 0.0, 1.0)
    bg_w = 1.0 - subj_w
    sw_sum = max(float(subj_w.sum()), 1e-6)
    bw_sum = max(float(bg_w.sum()), 1e-6)

    warm_pix = lab[..., 1] * UX_SKIN + lab[..., 2] * UY_SKIN
    subj_warm_delta = float((warm_pix * subj_w).sum() / sw_sum - (warm_pix * bg_w).sum() / bw_sum)
    subj_luma_delta = float((lab[..., 0] * subj_w).sum() / sw_sum - (lab[..., 0] * bg_w).sum() / bw_sum)
    subj_c_ratio = float(((c * subj_w).sum() / sw_sum) / max((c * bg_w).sum() / bw_sum, 0.01))

    q5, q95 = np.percentile(st, [5, 95])
    return {
        "c_sh": c_sh,
        "c_mid": c_mid,
        "c_deep": c_deep,
        "c95": float(np.percentile(c, 95)),
        "spread": float(q95 - q5),
        "hue_disp": _hue_disp(lab, c),
        "split_mag": split_mag,
        "subj_warm_delta": subj_warm_delta,
        "subj_luma_delta": subj_luma_delta,
        "subj_c_ratio": subj_c_ratio,
        "subj_w": subj_w,
    }


def extract_craft_features(neutral_enc: np.ndarray, graded_enc: np.ndarray, chk: dict | None = None,
                           neut_state: dict | None = None) -> tuple[np.ndarray, dict]:
    """Extract the 12-d colorimetric craft feature vector plus check_grade output."""
    neut = _fit_side(neutral_enc, 384)
    grad = _fit_side(graded_enc, 384)
    if grad.shape[:2] != neut.shape[:2]:
        grad = np.clip(cv2.resize(grad, (neut.shape[1], neut.shape[0]), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    if chk is None:
        chk = check_grade(neut, grad)
    if neut_state is None:
        neut_state = _measure_state(neut)
    grad_state = _measure_state(grad, neut_state["subj_w"])
    cm = chk["metrics"]

    f_shadow_clean = 1.0 - float(np.clip(grad_state["c_sh"] / max(grad_state["c_mid"], 0.01) - 0.55, 0.0, 1.0))
    f_hue_disp = float(np.clip(grad_state["hue_disp"] / max(neut_state["hue_disp"], 0.08), 0.3, 2.0)) - 1.0
    f_chroma_bal = -abs(grad_state["c95"] - 0.095) / 0.05
    f_spread_bal = -abs(grad_state["spread"] - 5.6) / 2.5
    f_subj_warm = float(np.clip(grad_state["subj_warm_delta"] - neut_state["subj_warm_delta"], -0.03, 0.04)) * 30.0
    f_subj_luma = float(np.clip(grad_state["subj_luma_delta"] - neut_state["subj_luma_delta"], -1.0, 1.5))
    f_subj_chroma = float(np.clip(grad_state["subj_c_ratio"] - neut_state["subj_c_ratio"], -0.5, 0.8))
    f_split = float(np.clip(grad_state["split_mag"] - neut_state["split_mag"], -0.02, 0.04)) * 25.0
    f_gm = -abs(float(cm.get("neutral_gm_drift", 0.0))) / 0.018
    f_dark_c = -max(0.0, grad_state["c_deep"] - 0.035) * 20.0
    f_skin = -float(cm.get("skin_hue_shift", 0.0)) / 12.0 if float(cm.get("skin_frac", 0.0)) > 0.01 else 0.0
    crushed_add = max(0.0, float(cm["crushed_after"]) - float(cm["crushed_before"]))
    clipped_add = max(0.0, float(cm["clipped_after"]) - float(cm["clipped_before"]))
    f_clip_crush = -(crushed_add * 5.0 + clipped_add * 10.0)

    vec = np.array([
        f_shadow_clean, f_hue_disp, f_chroma_bal, f_spread_bal,
        f_subj_warm, f_subj_luma, f_subj_chroma, f_split,
        f_gm, f_dark_c, f_skin, f_clip_crush,
    ], dtype=np.float64)
    return vec, chk


def delta_cinema_sim(emb_neutral: np.ndarray, emb_graded: np.ndarray, tonal_name: str, lib: dict | None) -> float:
    """Measure whether `emb_graded` moved closer to top-20 matching-scene cinema frames
    in filmlib.npz compared to `emb_neutral`. Returns 0.0 if lib is unavailable."""
    if lib is None or emb_neutral is None or emb_graded is None:
        return 0.0
    from ..reference import filmlib
    pool, _ = filmlib.neighbours(emb_neutral, lib, pool=20, per_film=2, classes=filmlib.LIGHT_FOR.get(tonal_name))
    if not pool:
        return 0.0
    ref_embs = lib["emb"][pool]
    return float((ref_embs @ emb_graded).mean() - (ref_embs @ emb_neutral).mean())


def coherent_cinema_spec(base_spec: StyleSpec, tonal_name: str, emb_neutral: np.ndarray | None,
                         lib: dict | None = None) -> StyleSpec | None:
    """Build a candidate StyleSpec pulling ONLY relative shadow/highlight colour separation from
    the most coherent matching cluster in filmlib.npz (preserving photo WB & midtones)."""
    if emb_neutral is None or lib is None:
        return None
    from ..reference import filmlib
    pool, sims = filmlib.neighbours(emb_neutral, lib, pool=18, per_film=2, classes=filmlib.LIGHT_FOR.get(tonal_name))
    if len(pool) < 4:
        return None
    grp = filmlib.coherent_group(pool, lib, size=6)
    w = np.array([max(float(sims[i]), 1e-4) for i in grp], dtype=np.float64)
    w /= w.sum()
    roles = (lib["roles"][grp] * w[:, None, None]).sum(axis=0)  # (3, 2): sh, mid, hi
    sep_sh = roles[0] - roles[1]
    sep_hi = roles[2] - roles[1]
    # Reject monochrome/flat cinema groups with negligible highlight-shadow separation
    if float(np.hypot(*(sep_hi - sep_sh))) < 0.012:
        return None

    def _to_tint(dx, dy, cap=0.024):
        mag = min(float(math.hypot(dx, dy)) * 0.55, cap)
        hue = float(math.degrees(math.atan2(dy, dx)) % 360.0)
        return (hue, round(mag, 4))

    return replace(
        base_spec,
        name=base_spec.name,
        anchors=(0.0,),
        anchor_range=(0.0, 0.0),
        pull=0.0,
        off_desat=0.0,
        tint_shadows=_to_tint(*sep_sh),
        tint_mids=(0.0, 0.0),
        tint_highlights=_to_tint(*sep_hi),
        split=0.0,
        skin_protect=max(base_spec.skin_protect, 0.65),
        sat_shadows=max(base_spec.sat_shadows, 0.30),
    )


def build_candidates(base_spec: StyleSpec, st: ImageStats, tonal_name: str,
                     emb_neutral: np.ndarray | None = None, lib: dict | None = None) -> list[tuple[str, StyleSpec, float]]:
    """Build 5-6 distinct cinema/editorial candidate recipes for closed-loop CineCritic scoring."""
    cands: list[tuple[str, StyleSpec, float]] = [("base_cinema", base_spec, 1.0)]
    if base_spec.light_anchors or base_spec.role_targets:
        cands.append((
            "filmic_depth_drama",
            replace(
                base_spec,
                cine=min(0.85, max(base_spec.cine, 0.80)),
                display_contrast=min(base_spec.display_contrast + 0.05, 1.32),
                sat_shadows=max(base_spec.sat_shadows, 0.36),
                local_contrast=max(base_spec.local_contrast, 1.12),
            ),
            1.20,
        ))
        return cands

    # Warm-dominant scenes (sunset, tungsten night, golden foliage, warm interiors with minimal cool tones):
    # preserve the scene's natural warmth instead of forcing blue/cool shadow overrides (learned from A/B).
    if st.warm_frac > 0.72 and st.cool_frac < 0.12:
        cands.append((
            "golden_atmosphere",
            replace(
                base_spec,
                hue_vs_hue=((20.0, -4.0), (50.0, 0.0), (95.0, +4.5), (145.0, +3.0), (230.0, 0.0), (320.0, 0.0)),
                sat_shadows=max(base_spec.sat_shadows, 0.32),
                skin_protect=max(base_spec.skin_protect, 0.70),
            ),
            1.10,
        ))
        cands.append((
            "filmic_depth_drama",
            replace(
                base_spec,
                cine=0.82,
                display_contrast=min(base_spec.display_contrast + 0.04, 1.30),
                sat_shadows=max(base_spec.sat_shadows, 0.34),
                local_contrast=max(base_spec.local_contrast, 1.10),
                skin_protect=max(base_spec.skin_protect, 0.65),
            ),
            1.18,
        ))
        return cands

    # Candidate 2: Scene-matched coherent cinema split from filmlib.npz
    cspec = coherent_cinema_spec(base_spec, tonal_name, emb_neutral, lib)
    if cspec is not None:
        cands.append(("cinema_coherent_split", cspec, 1.05))

    # Candidate 3: Editorial Warm Split (Sean Dalton Film Vibes + warm hue separation, skin pinned at 50 deg)
    cands.append((
        "editorial_warm_split",
        replace(
            base_spec,
            anchors=(0.0,),
            anchor_range=(0.0, 0.0),
            pull=0.0,
            off_desat=0.0,
            wb_neutralize=0.15,
            tint_shadows=(232.0, 0.016),
            tint_mids=(58.0, 0.008),
            tint_highlights=(58.0, 0.018),
            split=0.024,
            hue_vs_hue=((20.0, -4.0), (50.0, 0.0), (95.0, +5.0), (145.0, +3.5), (230.0, 0.0), (320.0, 0.0)),
            chroma_p95=max(base_spec.chroma_p95, 0.145),
            sat_shadows=max(base_spec.sat_shadows, 0.32),
            skin_protect=max(base_spec.skin_protect, 0.70),
        ),
        1.05,
    ))

    # Candidate 4: Editorial Crisp Cool (Alsu Leyman cool clarity + compressed clean skin)
    cands.append((
        "editorial_crisp_cool",
        replace(
            base_spec,
            anchors=(0.0,),
            anchor_range=(0.0, 0.0),
            pull=0.0,
            off_desat=0.0,
            wb_neutralize=0.30,
            tint_shadows=(234.0, 0.020),
            tint_mids=(228.0, 0.006),
            tint_highlights=(220.0, 0.004),
            split=0.010,
            skip_editor_warm=True,
            display_contrast=min(base_spec.display_contrast + 0.06, 1.32),
            skin_compress=max(base_spec.skin_compress, 0.40),
            skin_protect=max(base_spec.skin_protect, 0.65),
            chroma_p95=min(base_spec.chroma_p95, 0.12),
            sat_shadows=max(base_spec.sat_shadows, 0.32),
        ),
        1.05,
    ))

    # Candidate 5: Scene-adaptive specialist (Blue Hour for twilight/cool, Emerald Contrast for foliage/day)
    if tonal_name in ("dusk", "night") or st.cool_frac > 0.35:
        cands.append((
            "blue_hour_cinema",
            replace(
                base_spec,
                anchors=(0.0,),
                anchor_range=(0.0, 0.0),
                pull=0.0,
                off_desat=0.0,
                wb_neutralize=0.10,
                tint_shadows=(242.0, 0.024),
                tint_mids=(236.0, 0.008),
                tint_highlights=(56.0, 0.018),
                split=0.026,
                skip_editor_warm=True,
                sat_shadows=max(base_spec.sat_shadows, 0.36),
                skin_protect=max(base_spec.skin_protect, 0.70),
            ),
            1.05,
        ))
    else:
        cands.append((
            "emerald_editorial",
            replace(
                base_spec,
                anchors=(0.0,),
                anchor_range=(0.0, 0.0),
                pull=0.0,
                off_desat=0.0,
                wb_neutralize=0.18,
                tint_shadows=(238.0, 0.018),
                tint_mids=(82.0, 0.010),
                tint_highlights=(145.0, 0.006),
                split=0.0,
                hue_vs_hue=((50.0, 0.0), (95.0, -5.0), (138.0, +7.5), (185.0, 0.0), (240.0, -4.0)),
                chroma_p95=max(base_spec.chroma_p95, 0.145),
                sat_shadows=max(base_spec.sat_shadows, 0.30),
                skin_protect=max(base_spec.skin_protect, 0.75),
            ),
            1.05,
        ))

    # Candidate 6: Rich filmic tone & depth hierarchy on the photo's own recommended palette
    cands.append((
        "filmic_depth_drama",
        replace(
            base_spec,
            cine=0.85,
            display_contrast=min(base_spec.display_contrast + 0.05, 1.32),
            sat_shadows=max(base_spec.sat_shadows, 0.36),
            local_contrast=max(base_spec.local_contrast, 1.12),
            skin_protect=max(base_spec.skin_protect, 0.65),
        ),
        1.22,
    ))
    return cands


def _score_candidate(mdl: dict, craft: np.ndarray, d_emb: np.ndarray | None, d_cine: float) -> float:
    scale = mdl["scalar_scale"]
    # scalar_scale layout: [d_cinema, craft_0 .. craft_11]
    c_scaled = craft / np.maximum(scale[1:], 1e-6)
    score = float(mdl["w_craft"] @ c_scaled)
    if d_emb is not None:
        score += float(mdl["w_emb"] @ (d_emb / max(mdl["emb_scale"], 1e-6))) + float(mdl["w_cinema"]) * (d_cine / max(float(scale[0]), 1e-6))
    return score


def _apply_depth_scale(p: GradeParams, depth_base: dict | None, dscale: float) -> GradeParams:
    if depth_base is None:
        return p
    return replace(
        p,
        depth_subject=depth_base["depth_subject"],
        depth_ev=depth_base["depth_ev"] * dscale,
        depth_fg_ev=depth_base["depth_fg_ev"] * dscale,
        depth_cool=depth_base["depth_cool"] * min(dscale, 1.15),
        depth_desat=depth_base["depth_desat"] * dscale,
        depth_subj_warm=depth_base["depth_subj_warm"] * min(dscale, 1.15),
    )


def select_and_polish(
    proxy: np.ndarray,
    st: ImageStats,
    base_spec: StyleSpec,
    tonal_name: str,
    strength: float,
    base_enc_proxy: np.ndarray,
    near_small: np.ndarray | None = None,
    relief: float = 0.0,
    emb_neutral: np.ndarray | None = None,
    lib: dict | None = None,
    path: Path | str | None = None,
) -> tuple[StyleSpec, GradeParams, dict]:
    """Solve & score candidate recipes quickly on a 160px proxy via CineCritic, pick the cleanest
    high-scoring recipe, re-solve the winner at 384px (`iters=3`), and apply a fast micro-polish."""
    from ..analysis.stats import make_proxy
    from .depthsep import plan_depth
    from .tonalgrade import solve
    from ..vision import embed as embed_model

    mdl = load_model(path)
    if mdl is None or strength <= 0.0:
        p0, _ = solve(proxy, st, base_spec, strength)
        if near_small is not None:
            p0 = replace(p0, **plan_depth(proxy, near_small, relief, strength))
        return base_spec, p0, {"used": False, "recipe": "base_cinema"}

    if lib is None and emb_neutral is not None:
        from ..reference import filmlib
        lib = filmlib.load()

    cands = build_candidates(base_spec, st, tonal_name, emb_neutral, lib)
    depth_base = plan_depth(proxy, near_small, relief, strength) if near_small is not None else None

    # Fast 160px scoring proxy (6x fewer pixels than 384px; solves & checks in ~0.25s sequentially)
    proxy_fast = make_proxy(proxy, 160)
    neut_fast = _fit_side(base_enc_proxy, 160)
    if neut_fast.shape[:2] != proxy_fast.shape[:2]:
        neut_fast = np.clip(cv2.resize(neut_fast, (proxy_fast.shape[1], proxy_fast.shape[0]),
                                       interpolation=cv2.INTER_AREA), 0.0, 1.0)
    neut_state_fast = _measure_state(neut_fast)
    near_fast = (cv2.resize(np.asarray(near_small, np.float32),
                            (proxy_fast.shape[1], proxy_fast.shape[0]), interpolation=cv2.INTER_LINEAR)
                 if near_small is not None else None)

    def _try(cand):                                # recipes are independent: solved side by side
        rname, spec, dscale = cand
        p, _ = solve(proxy_fast, st, spec, strength, iters=1)
        p = _apply_depth_scale(p, depth_base, dscale)
        gl = grade_linear(proxy_fast, p, WORKING, None, near_fast)
        p = replace(p, display=replace(p.display, peak_in=scene_white(gl, WORKING)))
        enc = np.clip(render_display(gl, p.display, WORKING), 0.0, 1.0)
        craft, chk = extract_craft_features(neut_fast, enc, neut_state=neut_state_fast)
        return rname, spec, dscale, enc, craft, chk, bool(set(chk["flags"]) & BAD_FLAGS)

    with ThreadPoolExecutor(max_workers=len(cands)) as pool:
        solved = list(pool.map(_try, cands))

    clean = [x for x in solved if not x[6]]
    if not clean:
        clean = [solved[0]]

    # One batched SigLIP 2 pass over surviving candidates
    use_emb = emb_neutral is not None and embed_model.available()
    cand_embs = None
    if use_emb:
        preps = [embed_model.prepare((x[3] * 255.0 + 0.5).astype(np.uint8)) for x in clean]
        cand_embs = embed_model.embed_images(preps)

    scored = []
    base_score = None
    for idx, x in enumerate(clean):
        rname, spec, dscale, enc, craft, chk, _ = x
        if use_emb and cand_embs is not None:
            d_emb = cand_embs[idx] - emb_neutral
            d_cine = delta_cinema_sim(emb_neutral, cand_embs[idx], tonal_name, lib)
        else:
            d_emb = None
            d_cine = 0.0
        sc = _score_candidate(mdl, craft, d_emb, d_cine)
        if rname == "base_cinema":
            base_score = sc
        scored.append((sc, rname, spec, dscale, craft, d_cine))

    scored.sort(key=lambda t: -t[0])
    win_sc, win_name, win_spec, win_dscale, win_craft, win_dcine = scored[0]
    if base_score is None:
        base_score = scored[0][0]
    elif win_name != "base_cinema" and (win_sc - base_score) < SWITCH_MARGIN:
        for item in scored:
            if item[1] == "base_cinema":
                win_sc, win_name, win_spec, win_dscale, win_craft, win_dcine = item
                break

    # Full 384px precision solve ONCE for the winning recipe
    win_p, _ = solve(proxy, st, win_spec, strength, iters=3)
    win_p = _apply_depth_scale(win_p, depth_base, win_dscale)

    # Fast deterministic craft polish evaluated on the 160px proxy (~15 ms total)
    scale_c = np.maximum(mdl["scalar_scale"][1:], 1e-6)
    gl_w0 = grade_linear(proxy_fast, win_p, WORKING, None, near_fast)
    enc_w0 = np.clip(render_display(gl_w0, win_p.display, WORKING), 0.0, 1.0)
    craft_w0, _ = extract_craft_features(neut_fast, enc_w0, neut_state=neut_state_fast)
    best_craft_sc = float(mdl["w_craft"] @ (craft_w0 / scale_c))

    tweaks = [
        {"sat_shadows": min(win_p.sat_shadows + 0.06, 0.42)},
        {"chroma": min(win_p.chroma * 1.04, 1.45)},
        {"chroma": max(win_p.chroma * 0.96, 0.70)},
    ]
    if near_small is not None and win_p.depth_ev > 0.0:
        tweaks.append({"depth_ev": win_p.depth_ev * 1.15, "depth_subj_warm": min(win_p.depth_subj_warm + 0.002, 0.010)})

    polished = "none"
    for tw in tweaks:
        p_try = replace(win_p, **tw)
        gl_try = grade_linear(proxy_fast, p_try, WORKING, None, near_fast)
        p_try = replace(p_try, display=replace(p_try.display, peak_in=scene_white(gl_try, WORKING)))
        enc_try = np.clip(render_display(gl_try, p_try.display, WORKING), 0.0, 1.0)
        craft_try, chk_try = extract_craft_features(neut_fast, enc_try, neut_state=neut_state_fast)
        if set(chk_try["flags"]) & BAD_FLAGS:
            continue
        csc = float(mdl["w_craft"] @ (craft_try / scale_c))
        if csc > best_craft_sc + 0.015:
            best_craft_sc = csc
            win_p = replace(win_p, **tw)
            polished = "+".join(tw.keys())

    near_384 = (cv2.resize(np.asarray(near_small, np.float32), (proxy.shape[1], proxy.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
                if near_small is not None else None)
    gl_fin = grade_linear(proxy, win_p, WORKING, None, near_384)
    win_p = replace(win_p, display=replace(win_p.display, peak_in=scene_white(gl_fin, WORKING)))

    return win_spec, win_p, {
        "used": True,
        "recipe": win_name,
        "polished": polished,
        "score": round(float(win_sc), 4),
        "margin": round(float(win_sc - base_score), 4),
        "d_cinema": round(float(win_dcine), 5),
        "candidates": {t[1]: round(float(t[0]), 4) for t in scored},
    }
