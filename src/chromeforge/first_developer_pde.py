"""Emulsion optics and first development (ChromeForge v2, Proposal B, approved 2026-11-30). Replaces interimage.py + acutance2.py for
the film cards, in physical order: light spreads in the emulsion before anything develops.

  Stage 1  optics in linear light: Frieser turbidity MTF 1 / (1 + (2 pi K_k f)^2) per layer, plus the red layer's halation ring from total
           internal reflection in the base (n 1.49, critical angle 42.16 deg, ring radius 2 d tan(theta_c); Monte Carlo derived)
  Stage 2  coupled 3-layer first-developer reaction-diffusion, IMEX in Fourier space: interlayer inhibitor diffusion through a Helmholtz
           propagator 1 / (1 + (2 pi l f)^2) (interimage), then same-layer Nelson adjacency (developer exhaustion + bromide) on the
           developed silver. Uniform greys are invariant (< 1e-5 log H), so the sheet's Status A curves stay exact
  Stage 3  lateral colour-developer / coupler dye bleed in dye-amount space; only with Real Film Texture (`texture=True`)

Provenance: base thickness 127 um (E-6) / 135 um (K-14) `datasheet`; n, theta_c, ring radius physics + Monte Carlo (`measured` in sim);
halation strength 0.004 K-14 rem-jet / 0.018 E-6 `assumption`; K_um and A fitted to each sheet's MTF (`datasheet` fit); s_dev, s_br,
w, l_inter, bleed radii `assumption`; couplings C, p fitted to Fuji R&D 49 / the E-6 patent window or Bayesian MAP fits.
"""
import cv2
import numpy as np
from scipy import fft
from scipy.special import j0

import acutance2
import fastops
import film_develop
import interimage

KODACHROME_64_PDE = dict(
    K_um=(7.54 * 1.15, 7.54, 7.54 * 0.85), halation=(0.004, 0.0, 0.0), r_tir_um=244.4, sigma_tir_um=42.0,
    A=0.580, s_dev=11.2, s_br=48.2, w=0.68, sigma_bleed_um=(2.4, 2.0, 1.6), ref_density=1.0, strength=1.0,
    l_inter_um=16.0, p=4.0, target_shift_D05=(0.30, 0.35, 0.30), interimage_strength=0.6, n_steps=2,
    provenance="K-14 MTF sheet fit (2-80 c/mm) with stage 3 bleed; TIR ring by Monte Carlo (base 135 um); interimage as interimage.KODACHROME_64")
E6_BASE_PDE = dict(
    K_um=(6.80, 5.95, 5.10), halation=(0.018, 0.0, 0.0), r_tir_um=230.0, sigma_tir_um=42.0,
    A=0.72, s_dev=11.2, s_br=48.2, w=0.68, sigma_bleed_um=(3.8, 3.2, 2.6), ref_density=1.0, strength=1.0,
    l_inter_um=16.0, p=4.0, target_shift_D05=(0.30, 0.35, 0.30), interimage_strength=1.0, n_steps=2,
    provenance="E-6 MTF sheet fit with stage 3 bleed; TIR ring by Monte Carlo (base 127 um, Fuji AF3-0221E2); E-6 patent window")
# Without Real Film Texture (no stage 3 bleed) the Kodachrome adjacency A is the value that matches the sheet MTF alone (Proposal B, sec. 7.1)
A_NO_BLEED = {"25": 0.95, "64": 0.52, "200": 0.52}


def _radial_freqs(shape, pitch_um):
    fy = fft.fftfreq(shape[0], d=pitch_um / 1000.0)[:, None]; fx = fft.rfftfreq(shape[1], d=pitch_um / 1000.0)[None, :]
    return np.sqrt(fy * fy + fx * fx).astype(np.float32) / np.float32(1000.0)  # cycles / um


def tir_halation_transfer(f_cyc_um, r_tir_um=230.0, sigma_tir_um=42.0):
    """Hankel (J0) transfer of the annular TIR halation ring plus 25 % near-field sub-critical scatter; H(0) = 1."""
    r = np.linspace(0.0, r_tir_um + 4.0 * sigma_tir_um, 256)
    wts = (np.exp(-0.5 * ((r - r_tir_um) / sigma_tir_um) ** 2) + 0.25 * np.exp(-0.5 * (r / (0.35 * r_tir_um)) ** 2)) * (r + 0.5 * (r[1] - r[0]))
    wts /= wts.sum(); fg = np.linspace(0.0, float(f_cyc_um.max()) * 1.01, 256)
    h = np.array([float(np.sum(wts * j0(2.0 * np.pi * q * r))) for q in fg], np.float32); h[0] = 1.0
    return np.interp(f_cyc_um, fg, h).astype(np.float32)


def _fft_filter(x, T, pad, shape):
    xp = cv2.copyMakeBorder(x, pad, shape[0] - x.shape[0] - pad, pad, shape[1] - x.shape[1] - pad, cv2.BORDER_REFLECT)
    return fft.irfft2(fft.rfft2(xp, workers=-1) * T, s=shape, workers=-1)[pad:pad + x.shape[0], pad:pad + x.shape[1]]


def build_params(stock, profile=None, texture=False, interimage_strength=None, micro=1.0, camera_sharp=False):
    """Parameters for one card. profile: the card's film_physics.json entry (E-6) with any Bayesian coupling fit already merged in.
    texture: Real Film Texture (stage 3 bleed and its jointly fitted A / K). interimage_strength: the slider (None = card default)."""
    k14 = stock.process == "K-14"; prm = dict(KODACHROME_64_PDE if k14 else E6_BASE_PDE)
    if k14:
        speed = "25" if "25" in stock.name else ("200" if "200" in stock.name else "64")
        if speed == "25":
            prm["K_um"] = acutance2.KODACHROME_25["K_um"]; prm["A"] = 1.040  # fitted with stage 3 bleed to Kodak's KM 25 MTF
        elif speed == "200":
            prm["K_um"] = acutance2.KODACHROME_200["K_um"]
        if not texture:
            prm["A"] = A_NO_BLEED[speed]
    elif profile is not None:
        a = profile["acutance"]; k = 1.06 if texture else 1.0; g = 0.92 if texture else 1.0
        prm["K_um"] = tuple(k * v for v in a["K_um"]); prm["A"] = float(a["A"]) * g; prm["interimage_strength"] = float(profile["interimage"])
        if profile.get("interimage_fit"):
            prm["C"] = profile["interimage_fit"]["C"]; prm["p"] = profile["interimage_fit"]["p"]
    if film_develop.file(stock).exists():  # user decision 2026-12-16: the simulated development replaces stages 2a and 2b. Card defaults = as simulated
        plain = A_NO_BLEED[speed] if k14 else (float(profile["acutance"]["A"]) if profile else prm["A"])
        prm["sim"] = dict(colour=float(prm["interimage_strength"]), edges=prm["A"] / plain if plain else 1.0)   # the slider's default; more edge where the texture's dye bleed takes some away
    if not texture:
        prm["sigma_bleed_um"] = (0.0, 0.0, 0.0)
    if camera_sharp:
        prm["K_um"] = (0.0, 0.0, 0.0)
    prm["strength"] = float(micro)
    if interimage_strength is not None:
        prm["interimage_strength"] = float(interimage_strength)
    return prm


def linearized_mtf(stock, prm, freqs_cy_mm):
    """Small-signal MTF of the green layer through optics -> adjacency -> bleed at the reference density (no interimage term)."""
    f = np.asarray(freqs_cy_mm, np.float64) / 1000.0; f2 = f * f
    T = 1.0 / (1.0 + (2.0 * np.pi * prm["K_um"][1] * f) ** 2)
    B = prm["w"] * np.exp(-2.0 * np.pi ** 2 * prm["s_dev"] ** 2 * f2) + (1.0 - prm["w"]) * np.exp(-2.0 * np.pi ** 2 * prm["s_br"] ** 2 * f2)
    lh = float(np.interp(prm["ref_density"], stock.D[::-1, 1], stock.loge[::-1])); amax = stock.amounts[:, 1].max()
    s_ref = 1.0 - float(np.interp(lh, stock.loge, stock.amounts[:, 1])) / amax; beta = prm["A"] / max(s_ref, 1e-3) * prm["strength"]
    sb = float(prm["sigma_bleed_um"][1])
    return T * (1.0 + beta * s_ref * (1.0 - B)) * (np.exp(-2.0 * np.pi ** 2 * sb ** 2 * f2) if sb > 0 else 1.0)


def film_resolution(stock, prm, floor=0.10, frame_mm=36.0):
    """The film's resolution as pixels across the frame's long side: twice (Nyquist) the frequency where the modelled green MTF first
    falls to `floor` (10 %), over the 36 mm frame. From the sheet's MTF fit (engine-profile); used by Real Film Texture."""
    f = np.linspace(5.0, 400.0, 3951); m = linearized_mtf(stock, prm, f); below = np.nonzero(m < floor)[0]
    f10 = float(f[below[0]]) if len(below) else 400.0
    return int(round(2.0 * f10 * frame_mm)), f10


def apply(stock, logH, prm, pitch_um, phone=None):
    """Optics (linear light + TIR) -> coupled first-developer PDE -> optional dye bleed. Returns (logH, info)."""
    H, W, _ = logH.shape; logH = np.asarray(logH, np.float32)
    pad_um = max(prm["s_br"] * 2.5, prm["r_tir_um"] + 2.0 * prm["sigma_tir_um"]) if prm["halation"][0] > 0 else prm["s_br"] * 3.0
    pad = int(np.ceil(min(pad_um / pitch_um, max(H, W) * 0.25)))
    shape = (fft.next_fast_len(H + 2 * pad, real=True), fft.next_fast_len(W + 2 * pad, real=True)); f = _radial_freqs(shape, pitch_um); f2 = f * f

    # stage 1: emulsion optics before the first developer
    h_tir = tir_halation_transfer(f, prm["r_tir_um"], prm["sigma_tir_um"]) if any(h > 0 for h in prm["halation"]) else None
    lh = np.empty_like(logH); ln10 = np.float32(np.log(10.0))
    for k in range(3):
        K = prm["K_um"][k]; hk = prm["halation"][k]
        T = 1.0 / (1.0 + np.float32((2.0 * np.pi * K) ** 2) * f2) if K > 0 else np.ones_like(f2)
        if hk > 0 and h_tir is not None:
            T = np.float32(1.0 - hk) * T + np.float32(hk) * h_tir
        if phone is not None:
            T = T * acutance2.phone_wiener(f, pitch_um, k, phone).astype(np.float32)
        if K > 0 or hk > 0 or phone is not None:
            e = np.empty((H, W), np.float32)

            def to_linear(sl, k=k):  # per-pixel steps on row strips, on threads (2026-12-21): the same numbers
                e[sl] = np.exp(logH[sl, :, k] * ln10)
            fastops.by_rows(to_linear, H, W); y = _fft_filter(e, T.astype(np.float32), pad, shape)

            def to_log(sl, k=k, y=y):
                lh[sl, :, k] = np.log10(np.maximum(y[sl], np.float32(1e-8)))
            fastops.by_rows(to_log, H, W)
        else:
            lh[..., k] = logH[..., k]

    # stage 2a: interlayer inhibitor diffusion (interimage), neutral-compensated so greys stay grey
    sim = prm.get("sim")
    if sim:  # baked simulation of the film's own process instead of 2a and 2b; the sliders scale it
        lh = film_develop.apply(stock, lh, pitch_um, colour=float(prm["interimage_strength"]) / sim["colour"], edges=prm["strength"] * sim["edges"])
    cv = fastops.curves(stock); p_exp = float(prm["p"]); C = interimage.couplings(stock, prm) * float(prm["interimage_strength"])
    n_steps = int(prm.get("n_steps", 2)); dt = np.float32(1.0 / n_steps); l_inter = float(prm["l_inter_um"])
    if np.abs(C).max() > 0 and not sim:
        H_inter = (1.0 / (1.0 + np.float32((2.0 * np.pi * l_inter) ** 2) * f2)).astype(np.float32)
        gtab = [np.clip(1.0 - tab / amax, 0.0, 1.0) ** p_exp for tab, amax in zip(cv.a, cv.amax)]
        for _ in range(n_steps):
            gb = [_fft_filter(fastops.table(lh[..., k], cv.x0, cv.step, gtab[k]), H_inter, pad, shape) for k in range(3)]
            nxt = lh.copy()
            for r in range(3):
                for k in range(3):
                    if C[r, k]:
                        nxt[..., r] += np.float32(C[r, k]) * dt * (fastops.table(lh[..., r], cv.x0, cv.step, gtab[k]) - gb[k])
            lh = nxt

    # stage 2b: same-layer adjacency on developed silver; stage 3: dye bleed
    B = None if sim else (np.float32(prm["w"]) * np.exp(np.float32(-2.0 * np.pi ** 2 * prm["s_dev"] ** 2) * f2)
         + np.float32(1.0 - prm["w"]) * np.exp(np.float32(-2.0 * np.pi ** 2 * prm["s_br"] ** 2) * f2)).astype(np.float32)
    lh_ref = float(np.interp(prm["ref_density"], stock.D[::-1, 1], stock.loge[::-1])); sb = prm.get("sigma_bleed_um", (0.0, 0.0, 0.0))
    out = np.empty_like(lh); info = dict(C=C.round(4).tolist(), l_inter_um=l_inter, halation=list(prm["halation"]), r_tir_um=prm["r_tir_um"], sigma_bleed_um=list(sb), layers={})
    for k in range(3):
        if sim and not float(sb[k]) > 0:  # (2026-12-21: before the silver share, which this case never used)
            out[..., k] = lh[..., k]; info["layers"]["RGB"[k]] = dict(K_um=round(prm["K_um"][k], 2), development="simulated"); continue
        amax = cv.amax[k]; s = 1.0 - cv.amount(lh[..., k], k) / np.float32(amax)
        s_ref = 1.0 - float(np.interp(lh_ref, stock.loge, stock.amounts[:, k])) / amax; beta = 0.0 if sim else prm["A"] / max(s_ref, 1e-3) * prm["strength"]
        s_eff = np.clip(s + np.float32(beta) * s * (s - _fft_filter(s, B, pad, shape)), 0.0, 1.0) if beta > 0 else s
        a_eff = np.float32(amax) * (1.0 - s_eff)
        if float(sb[k]) > 0:
            a_eff = np.clip(_fft_filter(a_eff, np.exp(np.float32(-2.0 * np.pi ** 2 * sb[k] ** 2) * f2).astype(np.float32), pad, shape), np.float32(0.0), np.float32(amax))
        out[..., k] = cv.logH(a_eff, k)
        info["layers"]["RGB"[k]] = dict(beta=round(beta, 3), s_ref=round(s_ref, 3), K_um=round(prm["K_um"][k], 2), bleed_um=round(float(sb[k]), 2))
    return out, info
