"""ML prior: predict scene-appropriate tone & colour targets (proprietary trained model).

Proprietary trained model; only weights and embeddings ship (data/models/prior_model.npz), no images. The model only
MEASURES / PREDICTS bounded numerical StyleSpec targets (display key, spread, shadow_share,
chroma_p95, split-tone warmth, shadow/highlight chroma taper); deterministic operators in
tonalgrade.py and pipeline.py do 100% of pixel manipulation.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..analysis.stats import ImageStats
from ..display import DisplayParams
from ..styles.spec import StyleSpec

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "models" / "prior_model.npz"  # src/cineforge/data/models
_cache: dict = {}

# Bounded refinement limits (ASSUMPTIONS chosen to preserve look character & HANDOUT §11 contracts)
DEFAULT_REACH = 0.40       # fraction of distance nudged toward the CV-weighted model prediction
KEY_MAX_DELTA = 0.35       # max key nudge in scene stops
SPREAD_MAX_DELTA = 0.65    # max spread nudge in scene stops
CHROMA_SCALE_BOUNDS = (0.85, 1.18)
SHADOW_SHARE_BOUNDS = (0.46, 0.58)
SPLIT_MAX = 0.042
SAT_SH_BOUNDS = (0.14, 0.42)
SAT_HI_BOUNDS = (0.12, 0.35)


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
        mdl["bank_emb"] = mdl["bank_emb"].astype(np.float32)
        mdl["W"] = mdl["W"].astype(np.float32)
        mdl["b"] = mdl["b"].astype(np.float32)
        mdl["target_idx"] = {str(n): i for i, n in enumerate(mdl["target_cols"])}
        mdl["tonal_idx"] = {str(n): i for i, n in enumerate(mdl["tonal_classes"])}
        _cache["mdl"], _cache["key"] = mdl, key
    return _cache["mdl"]


def _embed(display_rgb) -> np.ndarray:
    from ..vision import embed
    x = np.asarray(display_rgb)
    if x.dtype != np.uint8:
        x = (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return embed.embed_images([embed.prepare(x)])[0]


def predict(stats: ImageStats, tonal_name: str, display_rgb=None, embedding=None,
            path: Path | str | None = None) -> dict:
    """Predict bounded targets from the trained model for a scene. Falls back to tonal-class medians when
    SigLIP 2 is unavailable."""
    mdl = load_model(path)
    if mdl is None:
        return {"available": False}

    ti = mdl["tonal_idx"].get(tonal_name)
    cls_med = mdl["class_medians"][ti].astype(np.float64) if ti is not None else mdl["global_median"].astype(np.float64)

    vec = embedding
    if vec is None and display_rgb is not None:
        from ..vision import embed
        if embed.available():
            vec = _embed(display_rgb)

    if vec is not None:
        v = np.asarray(vec, dtype=np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        y_ridge = v @ mdl["W"] + mdl["b"]

        sims = mdl["bank_emb"] @ v
        kk = min(int(mdl["knn_k"]), len(sims))
        tau = float(mdl["knn_tau"])
        top_idx = np.argpartition(-sims, kk - 1)[:kk]
        top_s = sims[top_idx]
        w = np.exp((top_s - float(top_s.max())) / max(tau, 1e-4))
        w /= max(float(w.sum()), 1e-9)
        y_knn = (mdl["bank_y"][top_idx] * w[:, None]).sum(axis=0)

        alpha = float(mdl["blend_ridge"])
        y_hat = alpha * y_ridge + (1.0 - alpha) * y_knn
        sim_top5 = float(np.sort(top_s)[-min(5, kk):].mean())
        # Smooth confidence ramp calibrated for SigLIP2 unit-vector cosine similarity
        conf = float(np.clip((sim_top5 - 0.52) / 0.24, 0.20, 1.0))
        mode = "siglip_ridge_knn"
    else:
        y_hat = cls_med.copy()
        sim_top5 = 0.0
        conf = 0.35
        mode = "class_fallback"

    y_clipped = np.clip(y_hat, mdl["p05"], mdl["p95"])
    cols = [str(c) for c in mdl["target_cols"]]
    rel = mdl["reliability"]
    preds = {c: float(y_clipped[i]) for i, c in enumerate(cols)}
    rels = {c: float(rel[i]) for i, c in enumerate(cols)}
    cls_vals = {c: float(cls_med[i]) for i, c in enumerate(cols)}
    return {
        "available": True,
        "mode": mode,
        "sim_top5": round(sim_top5, 3),
        "confidence": round(conf, 3),
        "pred": preds,
        "class_median": cls_vals,
        "reliability": rels,
    }


def apply_ml_prior(spec: StyleSpec, stats: ImageStats, tonal_name: str,
                      display_rgb=None, embedding=None, reach: float = DEFAULT_REACH,
                      path: Path | str | None = None) -> tuple[StyleSpec, dict]:
    """Gently refine a StyleSpec's tone and chroma/split targets toward predicted model-predicted
    harmony, weighted by per-target CV reliability and similarity confidence."""
    if reach <= 0.0 or spec.light_anchors or spec.role_targets or not available(path):
        return spec, {"used": False}

    info = predict(stats, tonal_name, display_rgb=display_rgb, embedding=embedding, path=path)
    if not info.get("available"):
        return spec, {"used": False}

    # Combine tonal-class median with semantic SigLIP2 prediction for tone/contrast
    # (CV measured class median R2=0.75 on disp_key, SigLIP2 R2=0.35 on chroma_p95 and 0.28 on warm_mid)
    pred = info["pred"]
    cmed = info["class_median"]
    rel = info["reliability"]
    eff = float(np.clip(reach, 0.0, 0.8)) * info["confidence"]

    from .tonalgrade import _scene_stops_for_display
    disp = replace(DisplayParams(), contrast=spec.display_contrast, mid_out=spec.display_mid)
    k_disp = float(np.clip(0.55 * pred["disp_key"] + 0.45 * cmed["disp_key"], -4.5, 1.2))
    sp_disp = float(np.clip(0.60 * pred["disp_spread"] + 0.40 * cmed["disp_spread"], 2.0, 9.0))
    sh_tgt = float(np.clip(pred["shadow_share"], *SHADOW_SHARE_BOUNDS))

    k_scene = _scene_stops_for_display(k_disp, disp)
    lo_s = _scene_stops_for_display(float(np.clip(k_disp - sh_tgt * sp_disp, -7.5, 2.5)), disp)
    hi_s = _scene_stops_for_display(float(np.clip(k_disp + (1.0 - sh_tgt) * sp_disp, -2.5, 3.8)), disp)
    sp_scene = max(hi_s - lo_s, 1.5)

    dk = float(np.clip(k_scene - spec.key, -KEY_MAX_DELTA, KEY_MAX_DELTA)) * eff * rel.get("disp_key", 1.0)
    dsp = float(np.clip(sp_scene - spec.spread, -SPREAD_MAX_DELTA, SPREAD_MAX_DELTA)) * eff * rel.get("disp_spread", 1.0)

    new_key = spec.key + dk
    new_spread = max(2.0, spec.spread + dsp)
    new_sh = float(np.clip(spec.shadow_share + eff * rel.get("shadow_share", 0.2) * (sh_tgt - spec.shadow_share),
                           *SHADOW_SHARE_BOUNDS))

    # Semantic colourfulness (chroma_p95: SigLIP2 Ridge CV R2 = +0.353 vs class R2 = -0.084)
    c_ratio = float(np.clip(pred["chroma_p95"] / max(spec.chroma_p95, 1e-4), *CHROMA_SCALE_BOUNDS))
    c_target = spec.chroma_p95 * c_ratio
    new_chroma = spec.chroma_p95 + eff * rel.get("chroma_p95", 1.0) * (c_target - spec.chroma_p95)

    # Subtle shadow & highlight chroma roll-off calibrated to the trained zone-chroma ratios
    sat_sh_tgt = float(np.clip(1.0 - pred["sat_sh_ratio"], *SAT_SH_BOUNDS))
    new_sat_sh = float(np.clip(spec.sat_shadows + eff * rel.get("sat_sh_ratio", 0.4) * (sat_sh_tgt - spec.sat_shadows),
                               *SAT_SH_BOUNDS))
    sat_hi_tgt = float(np.clip(0.30 - 0.14 * (pred["sat_hi_ratio"] - 1.0), *SAT_HI_BOUNDS))
    new_sat_hi = float(np.clip(spec.sat_highlights + eff * rel.get("sat_hi_ratio", 0.3) * (sat_hi_tgt - spec.sat_highlights),
                               *SAT_HI_BOUNDS))

    # Warm/cool split refinement (skipped on intentional cool palettes)
    is_cool = spec.skip_editor_warm or (180.0 <= spec.anchor_range[0] and spec.anchor_range[1] <= 290.0)
    new_split = spec.split
    if not is_cool and spec.split > 0.0:
        sp_w = float(np.clip(max(0.0, pred["split_warm"]) * 1.4, 0.0, SPLIT_MAX))
        new_split = float(np.clip(spec.split + eff * rel.get("split_warm", 0.25) * (sp_w - spec.split), 0.0, SPLIT_MAX))

    updated = replace(
        spec,
        key=round(new_key, 4),
        spread=round(new_spread, 4),
        shadow_share=round(new_sh, 4),
        chroma_p95=round(new_chroma, 4),
        sat_shadows=round(new_sat_sh, 4),
        sat_highlights=round(new_sat_hi, 4),
        split=round(new_split, 4),
    )
    return updated, {
        "used": True,
        "mode": info["mode"],
        "sim_top5": info["sim_top5"],
        "confidence": info["confidence"],
        "deltas": {
            "key": round(new_key - spec.key, 4),
            "spread": round(new_spread - spec.spread, 4),
            "shadow_share": round(new_sh - spec.shadow_share, 4),
            "chroma_p95": round(new_chroma - spec.chroma_p95, 4),
            "sat_shadows": round(new_sat_sh - spec.sat_shadows, 4),
            "split": round(new_split - spec.split, 4),
        },
    }
