"""Gamut mapping into a display space."""
from __future__ import annotations

import numpy as np

from .spaces import RGBSpace, SRGB, _M1_INV, _M2_INV, from_oklab, to_oklab

# Soft-lightness cusp compression factor (published: Ottosson 2021, MIT license,
# https://bottosson.github.io/posts/gamutclipping/ "adaptive L0 toward L_cusp", alpha=0.05).
CUSP_ALPHA = 0.05


def _bisect_oklch(flat_bad: np.ndarray, space: RGBSpace, iters: int, tol: float) -> np.ndarray:
    lab = to_oklab(flat_bad, space)
    lum = np.clip(lab[:, 0], 0.0, 1.0)
    a, b = lab[:, 1], lab[:, 2]
    lo = np.zeros_like(lum)
    hi = np.ones_like(lum)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        cand = from_oklab(np.stack([lum, a * mid, b * mid], axis=-1), space)
        ok = np.all((cand >= -tol) & (cand <= 1.0 + tol), axis=1)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return from_oklab(np.stack([lum, a * lo, b * lo], axis=-1), space)


def _max_saturation_srgb(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Maximum Oklab S = C/L in linear sRGB for unit hue (a, b) (Ottosson 2021, MIT)."""
    red_m = (-1.88170328 * a - 0.80936493 * b) > 1.0
    green_m = (~red_m) & ((1.81444104 * a - 1.19445276 * b) > 1.0)

    k0 = np.where(red_m, +1.19086277, np.where(green_m, +0.73956515, +1.35733652))
    k1 = np.where(red_m, +1.76576728, np.where(green_m, -0.45954404, -0.00915799))
    k2 = np.where(red_m, +0.59662641, np.where(green_m, +0.08285427, -1.15130210))
    k3 = np.where(red_m, +0.75515197, np.where(green_m, +0.12541070, -0.50559606))
    k4 = np.where(red_m, +0.56771245, np.where(green_m, +0.14503204, +0.00692167))

    wl = np.where(red_m, _M1_INV[0, 0], np.where(green_m, _M1_INV[1, 0], _M1_INV[2, 0]))
    wm = np.where(red_m, _M1_INV[0, 1], np.where(green_m, _M1_INV[1, 1], _M1_INV[2, 1]))
    ws = np.where(red_m, _M1_INV[0, 2], np.where(green_m, _M1_INV[1, 2], _M1_INV[2, 2]))

    S = k0 + k1 * a + k2 * b + k3 * (a * a) + k4 * (a * b)
    k_l = _M2_INV[0, 1] * a + _M2_INV[0, 2] * b
    k_m = _M2_INV[1, 1] * a + _M2_INV[1, 2] * b
    k_s = _M2_INV[2, 1] * a + _M2_INV[2, 2] * b

    l_ = 1.0 + S * k_l
    m_ = 1.0 + S * k_m
    s_ = 1.0 + S * k_s
    l_ds, m_ds, s_ds = 3.0 * k_l * (l_ * l_), 3.0 * k_m * (m_ * m_), 3.0 * k_s * (s_ * s_)
    l_ds2, m_ds2, s_ds2 = 6.0 * (k_l * k_l) * l_, 6.0 * (k_m * k_m) * m_, 6.0 * (k_s * k_s) * s_

    f = wl * (l_ ** 3) + wm * (m_ ** 3) + ws * (s_ ** 3)
    f1 = wl * l_ds + wm * m_ds + ws * s_ds
    f2 = wl * l_ds2 + wm * m_ds2 + ws * s_ds2
    denom = f1 * f1 - 0.5 * f * f2
    return np.where(np.abs(denom) > 1e-18, S - f * f1 / denom, S)


def _clip_srgb_cusp(flat_bad: np.ndarray, tol: float) -> np.ndarray:
    """Analytic cusp-aware Oklab gamut clip for linear sRGB (Ottosson 2021, MIT)."""
    lab = to_oklab(flat_bad, SRGB).astype(np.float64)
    L1 = np.clip(lab[:, 0], 0.0, 1.0)
    a, b = lab[:, 1], lab[:, 2]
    C1 = np.hypot(a, b)

    out = np.empty((len(flat_bad), 3), dtype=np.float64)
    neutral = C1 < 1e-12
    if neutral.any():
        v = np.clip(L1[neutral], 0.0, 1.0) ** 3
        out[neutral] = v[:, None]

    act = ~neutral
    if not act.any():
        return out

    L1a = L1[act]
    C1a = C1[act]
    a_ = a[act] / C1a
    b_ = b[act] / C1a

    # Find cusp (L_cusp, C_cusp) along this hue ray
    S_cusp = _max_saturation_srgb(a_, b_)
    k_l = _M2_INV[0, 1] * a_ + _M2_INV[0, 2] * b_
    k_m = _M2_INV[1, 1] * a_ + _M2_INV[1, 2] * b_
    k_s = _M2_INV[2, 1] * a_ + _M2_INV[2, 2] * b_
    l_at1 = 1.0 + S_cusp * k_l
    m_at1 = 1.0 + S_cusp * k_m
    s_at1 = 1.0 + S_cusp * k_s
    lms3 = np.stack([l_at1 ** 3, m_at1 ** 3, s_at1 ** 3], axis=-1)
    rgb_at1 = lms3 @ _M1_INV.T
    L_cusp = np.cbrt(1.0 / np.maximum(rgb_at1.max(axis=1), 1e-12))
    C_cusp = L_cusp * S_cusp

    # Adaptive lightness anchor L0 toward L_cusp
    Ld = L1a - L_cusp
    k = 2.0 * np.where(Ld > 0.0, 1.0 - L_cusp, L_cusp)
    e1 = 0.5 * k + np.abs(Ld) + CUSP_ALPHA * C1a / np.maximum(k, 1e-12)
    L0 = L_cusp + 0.5 * np.sign(Ld) * (e1 - np.sqrt(np.maximum(e1 * e1 - 2.0 * k * np.abs(Ld), 0.0)))
    L0 = np.clip(L0, 0.0, 1.0)

    # Intersect ray (L0, 0) -> (L1, C1) with sRGB gamut boundary
    dL = L1a - L0
    lower = ((dL * C_cusp) - ((L_cusp - L0) * C1a)) <= 0.0

    t_low = C_cusp * L0 / np.maximum(C1a * L_cusp + C_cusp * (L0 - L1a), 1e-12)
    t_high = C_cusp * (L0 - 1.0) / np.where(
        np.abs(C1a * (L_cusp - 1.0) + C_cusp * (L0 - L1a)) > 1e-12,
        C1a * (L_cusp - 1.0) + C_cusp * (L0 - L1a),
        -1e-12,
    )
    t = np.where(lower, t_low, t_high)

    # Two vectorized Halley steps on upper triangle (where RGB boundary is cubic)
    upper = ~lower
    if upper.any():
        tu = t[upper]
        L0u, dLu, C1u = L0[upper], dL[upper], C1a[upper]
        l_dS = dLu + C1u * k_l[upper]
        m_dS = dLu + C1u * k_m[upper]
        s_dS = dLu + C1u * k_s[upper]
        for _ in range(2):
            l_ = L0u + tu * l_dS
            m_ = L0u + tu * m_dS
            s_ = L0u + tu * s_dS
            l2, m2, s2 = l_ * l_, m_ * m_, s_ * s_
            ldt, mdt, sdt = l_dS * l2, m_dS * m2, s_dS * s2
            ldt2, mdt2, sdt2 = (l_dS * l_dS) * l_, (m_dS * m_dS) * m_, (s_dS * s_dS) * s_
            rgb_v = np.stack([l_ * l2, m_ * m2, s_ * s2], axis=-1) @ _M1_INV.T - 1.0
            rgb_d1 = 3.0 * (np.stack([ldt, mdt, sdt], axis=-1) @ _M1_INV.T)
            rgb_d2 = 6.0 * (np.stack([ldt2, mdt2, sdt2], axis=-1) @ _M1_INV.T)
            denom = rgb_d1 * rgb_d1 - 0.5 * rgb_v * rgb_d2
            step = np.where((rgb_d1 > 0.0) & (np.abs(denom) > 1e-18), rgb_v * rgb_d1 / denom, np.inf)
            # Pick root closest to upper boundary: smallest positive candidate t - step
            cand_t = tu[:, None] - step
            cand_t = np.where(np.isfinite(step) & (cand_t >= 0.0), cand_t, np.inf)
            best_t = cand_t.min(axis=1)
            tu = np.where(np.isfinite(best_t), np.clip(best_t, 0.0, 1.0), tu)
        t[upper] = tu

    t = np.clip(t, 0.0, 1.0)
    L_out = L0 + t * dL
    C_out = t * C1a
    cand_rgb = from_oklab(np.stack([L_out, C_out * a_, C_out * b_], axis=-1), SRGB)

    # Safety net: bisect only residual pixels that fall outside [-tol, 1+tol]
    resid = np.any((cand_rgb < -tol) | (cand_rgb > 1.0 + tol), axis=1)
    if resid.any():
        # Bisect along the same adaptive ray (L0, 0) -> (L1, C1) so lightness trade-off is consistent
        Lr0, Lr1, Cr1 = L0[resid], L1a[resid], C1a[resid]
        ar_, br_ = a_[resid], b_[resid]
        lo = np.zeros_like(Lr0)
        hi = np.ones_like(Lr0)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            Lm = Lr0 + mid * (Lr1 - Lr0)
            Cm = mid * Cr1
            c_rgb = from_oklab(np.stack([Lm, Cm * ar_, Cm * br_], axis=-1), SRGB)
            ok = np.all((c_rgb >= -tol) & (c_rgb <= 1.0 + tol), axis=1)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        Lf = Lr0 + lo * (Lr1 - Lr0)
        Cf = lo * Cr1
        cand_rgb[resid] = from_oklab(np.stack([Lf, Cf * ar_, Cf * br_], axis=-1), SRGB)

    out[act] = cand_rgb
    return out


def gamut_map_oklch(rgb, space: RGBSpace, iters: int = 12, tol: float = 1e-6) -> np.ndarray:
    """Map linear RGB (in `space`) into [0, 1]^3 while holding Oklch hue.

    For sRGB, uses Ottosson's analytic cusp-aware clipping (lightness leans gently toward the cusp,
    avoiding constant-L chalkiness and per-pixel bisection overhead). Other spaces fall back to
    Oklch chroma bisection.
    """
    rgb = np.asarray(rgb)
    flat = rgb.reshape(-1, 3)
    out = flat.copy()
    bad = np.any((flat < -tol) | (flat > 1.0 + tol), axis=1)
    if bad.any():
        if space is SRGB or space.name == "sRGB":
            out[bad] = _clip_srgb_cusp(flat[bad], tol).astype(out.dtype, copy=False)
        else:
            out[bad] = _bisect_oklch(flat[bad], space, iters, tol).astype(out.dtype, copy=False)
    return np.clip(out, 0.0, 1.0).reshape(rgb.shape)
