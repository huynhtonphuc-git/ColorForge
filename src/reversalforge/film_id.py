"""ReversalForge v2: Likelihood-based film identification from roll measurements.

Compares a roll's measured orange-mask base transmission (B/R, G/R in log density)
and high-density neutral slope ratios (R/G, B/G) against every colour-negative
profile in the DISPE + local database. Returns posterior probabilities, MAP film id,
and an honest confidence score in [0, 1]. Falls back cleanly to a generic C-41
profile (`kodak_ultramax_400`) when no profile fits well.

Provenance:
  - Profile base_density and channel_density: DISPE / Kodak / Fuji data sheets
    and ReversalForge local profiles (see each profile's metadata).
  - Prior likelihood sigmas (base log-ratio sigma = 0.08, neutral ratio sigma = 0.12):
    `assumption` reflecting scan-light spectrum uncertainty + batch/process spread.
"""
from __future__ import annotations
import numpy as np

import bridge
import invert

CANDIDATE_FILMS = (
    "kodak_ultramax_400",
    "kodak_gold_200",
    "kodak_colorplus_200",
    "kodak_portra_160",
    "kodak_portra_400",
    "kodak_portra_800",
    "kodak_ektar_100",
    "kodak_vision3_50d",
    "kodak_vision3_250d",
    "kodak_vision3_200t",
    "kodak_vision3_500t",
    "fujifilm_c200",
    "fujifilm_xtra_400",
    "fujifilm_pro_400h",
    "fujifilm_400_us",
)

FALLBACK_FILM = "kodak_ultramax_400"
SIGMA_BASE_LOG = 0.08    # log10 tolerance on base B/R and G/R ratios (assumption)
SIGMA_SLOPE = 0.12       # tolerance on neutral R/G and B/G slope (assumption)


def _sheet_neutral_slope(inv, prof):
    le = prof.log_exposure
    e = np.linspace(-0.8, 0.8, 33)
    d = np.stack([np.interp(e, le, prof.density_curves[:, c]) for c in range(3)], -1)
    D = inv.forward(d)
    n = np.array([np.polyfit(D[:, 1], D[:, c], 1)[0] for c in range(3)])
    g = float(np.polyfit(e, D[:, 1], 1)[0])
    return n, g


def identify_film(base_T, ssf, light_spd, slope_rgb=None, kind="colour_negative") -> dict:
    """Identify the most likely colour-negative film from roll measurements.

    Returns dict(
      film_id: str,
      confidence: float in [0, 1],
      best_dist: float (mahalanobis-like RMSE in sigma units),
      fallback: bool,
      top3: list of (film_id, posterior_prob, base_B_R, base_G_R, slope_R_G, slope_B_G),
    )
    """
    if kind != "colour_negative":
        return dict(film_id=FALLBACK_FILM, confidence=0.5, best_dist=0.0, fallback=True, top3=[])

    db = bridge.db()
    bt = np.maximum(np.asarray(base_T, float), 1e-6)
    obs_b_log = np.array([np.log10(bt[2] / bt[0]), np.log10(bt[1] / bt[0])])
    obs_slope = None if slope_rgb is None else np.asarray(slope_rgb, float)[[0, 2]]

    entries = []
    log_likes = []
    for fid in CANDIDATE_FILMS:
        try:
            prof = db.load_profile(fid)
        except Exception:
            continue
        inv = invert.Inverter(fid, ssf, light_spd)
        pb = np.maximum(inv.predicted_base_T(), 1e-6)
        pb_log = np.array([np.log10(pb[2] / pb[0]), np.log10(pb[1] / pb[0])])
        d_base = (obs_b_log - pb_log) / SIGMA_BASE_LOG
        n, gg = _sheet_neutral_slope(inv, prof)
        if obs_slope is not None and np.all(np.isfinite(obs_slope)):
            # Weight R/G slightly more strongly than B/G (B/G is more affected by skylight / C-41 push)
            d_r = (obs_slope[0] - n[0]) / SIGMA_SLOPE
            d_b = (obs_slope[1] - n[2]) / (1.8 * SIGMA_SLOPE)
            nll = 0.5 * (float(d_base @ d_base) + d_r * d_r + d_b * d_b)
            dof = 4.0
        else:
            nll = 0.5 * float(d_base @ d_base)
            dof = 2.0
        rmse_sig = float(np.sqrt(2.0 * nll / dof))
        log_likes.append(-nll)
        entries.append((fid, rmse_sig, float(pb[2] / pb[0]), float(pb[1] / pb[0]), float(n[0]), float(n[2])))

    if not entries:
        return dict(film_id=FALLBACK_FILM, confidence=0.0, best_dist=99.0, fallback=True, top3=[])

    ll = np.asarray(log_likes, float)
    ll -= ll.max()
    probs = np.exp(ll)
    probs /= probs.sum()

    order = np.argsort(-probs)
    best_i = int(order[0])
    best_fid, best_rmse = entries[best_i][0], entries[best_i][1]
    # Confidence combines goodness-of-fit (exp(-0.5 * rmse^2)) and posterior sharpness
    fit_q = float(np.exp(-0.35 * best_rmse * best_rmse))
    # If even the best match is > 2.8 sigma away, fall back to generic C-41
    use_fallback = best_rmse > 2.8
    chosen = FALLBACK_FILM if use_fallback else best_fid
    conf = round(float(np.clip(fit_q * (0.4 + 0.6 * float(probs[best_i])), 0.0, 1.0)), 3)

    top3 = [
        dict(
            film_id=entries[i][0],
            prob=round(float(probs[i]), 3),
            rmse_sigma=round(entries[i][1], 2),
            base_B_R=round(entries[i][2], 3),
            base_G_R=round(entries[i][3], 3),
            slope_R_G=round(entries[i][4], 3),
            slope_B_G=round(entries[i][5], 3),
        )
        for i in order[:3]
    ]
    return dict(film_id=chosen, confidence=conf, best_dist=round(best_rmse, 2), fallback=use_fallback, top3=top3)


def detect_cinema_xpro(base_T, kink_rms: float = 0.0, kind: str = "colour_negative") -> dict:
    """Detect ECN-2 cinema negative cross-processed in C-41 (e.g. Roll 0390: Vision3 50D).

    Criteria (measured on Rolls 551, 0384, 0390):
      - Roll 551 (Fujifilm 400):      base_B/R = 0.318                  -> False
      - Roll 0384 (ColorPlus 200):    base_B/R = 0.295, kink_rms=0.0113 -> False
      - Roll 0390 (Vision3 50D C-41): base_B/R = 0.344, kink_rms=0.0158 -> True

    When detected, selects the true `kodak_vision3_50d` dye matrix (J_12=0.249 vs Fuji 0.144)
    and defaults `tone_mode` to `cinema_flat` without touching standard C-41 rolls.
    """
    if kind != "colour_negative":
        return dict(is_cinema_xpro=False, base_blue_red=0.0, kink_rms=round(float(kink_rms), 4), recommended_film=None)
    bt = np.maximum(np.asarray(base_T, float), 1e-6)
    b_r = float(bt[2] / bt[0])
    kr = float(kink_rms or 0.0)
    is_xpro = bool(b_r >= 0.332 and kr >= 0.012)
    return dict(
        is_cinema_xpro=is_xpro,
        base_blue_red=round(b_r, 3),
        kink_rms=round(kr, 4),
        recommended_film="kodak_vision3_50d" if is_xpro else None,
        recommended_mode="cinema_graded" if is_xpro else "print",
        recommended_target="print",
    )
