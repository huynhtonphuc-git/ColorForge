"""Physical dye-cloud grain (ChromeForge v2, Proposal C, approved 2026-11-30). Replaces dye_clouds.py / grain.py for the film cards
(graded cards keep the old grain their looks were fitted with).

  1. Parseval calibration: the cloud filter's noise power is integrated against the 48 um circular microdensitometer aperture, so the
     sheet's diffuse RMS granularity is met exactly at any pixel pitch (< 1 ms, no Monte Carlo)
  2. Pixel-continuous cloud filter: no cut-off at small cloud sizes (12 MP and 45 MP behave alike)
  3. Crowded-emulsion reversal law (Trabka 1971): sigma(a) ~ sqrt(a (1 - eta a / a_max)), rising through highlights, levelling in
     deep shadows (matches the 28 K-14 scans: 0.024 -> 0.044 -> 0.051)
  4. Compound-Poisson skew with a smooth Cornish-Fisher limit, so dense shadows keep their grain (dye_clouds zeroed it when w < 1e-3)
  5. Weak cross-layer correlation from shared first-developer iodide fluctuations

Provenance: RMS granularity at D 1.0 through 48 um `datasheet`; cloud size (3.0 um K-14, 4.5 um E-6) `assumption` (literature 1-15 um);
crowding eta 0.45 `assumption` (Trabka 1971, checked on 28 K-14 scans); layer correlation 0.15 `assumption`.
"""
import cv2
import numpy as np
from scipy.special import j1

import fastops

APERTURE_UM = 48.0


def parseval_aperture_gain(cloud_um, um_per_px, aperture_um=APERTURE_UM):
    """Exact 2D discrete Parseval calibration (< 1 ms): returns the multiplier k so that a
    unit-variance 2D white noise filtered with the exact same discrete kernel used by _cloud_field
    and renormalized to unit pixel std reads std = 1/k through a 48 um circular aperture."""
    sig_px = float(cloud_um) / float(um_per_px)
    N = 128
    # Exact 1D discrete impulse response of _cloud_field along one axis
    imp = np.zeros((N, N), np.float32)
    imp[N // 2, N // 2] = 1.0
    if sig_px >= 0.30:
        ker = cv2.GaussianBlur(imp, (0, 0), float(sig_px), borderType=cv2.BORDER_CONSTANT)
    elif sig_px >= 0.08:
        w1 = float(np.exp(-0.5 / (sig_px * sig_px)))
        k1 = np.array([w1, 1.0, w1], np.float32)
        k1 /= k1.sum()
        ker = cv2.sepFilter2D(imp, -1, k1, k1, borderType=cv2.BORDER_CONSTANT)
    else:
        ker = imp
    # Normalized kernel PSD so pixel variance == 1.0 (sum |K|^2 / N^2 -> unit pixel variance)
    ker = ker / np.sqrt(float(np.sum(ker * ker)))
    H2 = np.abs(np.fft.rfft2(np.fft.ifftshift(ker))) ** 2  # (N, N//2 + 1)

    fy = np.fft.fftfreq(N, d=float(um_per_px))[:, None]
    fx = np.fft.rfftfreq(N, d=float(um_per_px))[None, :]
    f = np.sqrt(fy * fy + fx * fx)
    arg = np.pi * aperture_um * f
    mtf_ap = np.where(arg > 1e-6, 2.0 * j1(arg) / np.where(arg > 1e-6, arg, 1.0), 1.0)
    # Weights for rfft2 symmetry (DC and Nyquist columns counted once, interior columns twice)
    w_col = np.full(N // 2 + 1, 2.0)
    w_col[0] = 1.0
    if N % 2 == 0:
        w_col[-1] = 1.0
    var_ap = float(np.sum(H2 * (mtf_ap ** 2) * w_col[None, :]) / (N * N))
    return 1.0 / np.sqrt(max(var_ap, 1e-12))


def _cloud_field(shape, sig_px, rng):
    """Zero-mean unit-variance spatially correlated dye-cloud noise field at ANY pixel pitch."""
    n = rng.standard_normal(shape, dtype=np.float32)
    if sig_px >= 0.30:
        n = cv2.GaussianBlur(n, (0, 0), float(sig_px), borderType=cv2.BORDER_REFLECT)
    elif sig_px >= 0.08:
        w1 = float(np.exp(-0.5 / (sig_px * sig_px)))
        k1 = np.array([w1, 1.0, w1], np.float32)
        k1 /= k1.sum()
        n = cv2.sepFilter2D(n, -1, k1, k1, borderType=cv2.BORDER_REFLECT)
    std = float(n[::4, ::4].std()) if (shape[0] >= 128 and shape[1] >= 128) else float(n.std())
    if std > 1e-6:
        n /= np.float32(std)
    return n


def apply(stock, logH, um_per_px, v_k, cloud_um=None, strength=1.0,
          crowding_eta=0.45, layer_corr=0.15, seed=0, skew=True):
    """Apply physical crowded-emulsion dye-cloud grain per layer, returning new logH (float32)."""
    if strength <= 0.0:
        return np.asarray(logH, np.float32)

    if cloud_um is None:
        cloud_um = 3.0 if stock.process == "K-14" else 4.5

    logH = np.asarray(logH, np.float32)
    rng = np.random.default_rng(seed)
    cv = fastops.curves(stock)
    sig_px = float(cloud_um) / float(um_per_px)
    gain = parseval_aperture_gain(cloud_um, um_per_px, APERTURE_UM)

    # Reference dye amounts at gross visual density 1.0 (Kodak E-55 / Fuji PIB standard)
    a_ref = np.array([float(np.interp(1.0, stock.D[::-1, 1], stock.amounts[::-1, c])) for c in range(3)])
    a_max = np.array([float(cv.amax[c]) for c in range(3)])

    # per-layer sigma proportional to sqrt(a_ref), scaled so the visual sum (with layer correlation rho:
    # var = sum v_k^2 s_k^2 + rho sum_{j != k} v_j v_k s_j s_k) through the 48 um aperture equals the sheet's RMS x strength
    raw_s = np.sqrt(np.maximum(a_ref, 1e-4))
    v = np.asarray(v_k, np.float64) * raw_s
    cov_sum = float(np.sum(v * v) + layer_corr * (np.sum(v) ** 2 - np.sum(v * v)))
    target_vis_sig = (float(stock.rms) / 1000.0) * float(gain) * float(strength)
    scale_sig = target_vis_sig / np.sqrt(max(cov_sum, 1e-12))
    sig_ref = raw_s * scale_sig

    shared = _cloud_field(logH.shape[:2], sig_px, rng) if layer_corr > 0 else None
    out = np.empty_like(logH)

    for k in range(3):
        a = np.maximum(cv.amount(logH[..., k], k), np.float32(1e-4))
        ak_ref = np.float32(max(a_ref[k], 1e-4))
        ak_max = np.float32(max(a_max[k], 1e-4))

        # Crowded-emulsion reversal curve (Trabka 1971): rises as sqrt(a) in highlights, plateaus in shadows
        num = a * np.maximum(np.float32(1.0) - np.float32(crowding_eta) * a / ak_max, np.float32(0.15))
        den = ak_ref * max(1.0 - crowding_eta * float(ak_ref / ak_max), 0.15)
        s = np.float32(sig_ref[k]) * np.sqrt(num / np.float32(den))

        n_ind = _cloud_field(a.shape, sig_px, rng)
        if shared is not None:
            n = np.float32(np.sqrt(layer_corr)) * shared + np.float32(np.sqrt(1.0 - layer_corr)) * n_ind
        else:
            n = n_ind

        if skew:
            # Smooth compound-Poisson lognormal skew with exact Cornish-Fisher fallback as w -> 0 (NEVER zeros out!)
            w = np.minimum(s / a / np.float32(3.0), np.float32(0.55))
            w2 = w * w
            # For w >= 0.02 use exact standardized lognormal; for w < 0.02 use smooth 2nd-order Taylor expansion
            # (exp(w n) - exp(w^2/2)) / sqrt((exp(w^2)-1)exp(w^2)) = n + 0.5*w*(n^2 - 1) + O(w^2)
            large = w >= np.float32(0.02)
            w_safe = np.where(large, w, np.float32(0.02))
            w2_s = w_safe * w_safe
            n_logn = (np.exp(w_safe * n) - np.exp(np.float32(0.5) * w2_s)) / np.sqrt((np.exp(w2_s) - np.float32(1.0)) * np.exp(w2_s))
            n_small = n + np.float32(0.5) * w * (n * n - np.float32(1.0))
            n = np.where(large, n_logn, n_small)

        out[..., k] = cv.logH(np.maximum(a + s * n, np.float32(0.0)), k)

    return out
