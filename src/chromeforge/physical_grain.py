"""Physical dye-cloud grain (ChromeForge v2, Proposal C, approved 2026-11-30). Replaces dye_clouds.py / grain.py for the film cards
(graded cards keep the old grain their looks were fitted with).

  1. Parseval calibration: the cloud filter's noise power is integrated against the 48 um circular microdensitometer aperture, so the
     sheet's diffuse RMS granularity is met exactly at any pixel pitch (< 1 ms, no Monte Carlo)
  2. Pixel-continuous cloud filter: no cut-off at small cloud sizes (12 MP and 45 MP behave alike)
  3. Crowded-emulsion reversal law (Trabka 1971): sigma(a) ~ sqrt(a (1 - eta a / a_max)), rising through highlights, levelling in
     deep shadows (matches the 28 K-14 scans: 0.024 -> 0.044 -> 0.051)
  4. Compound-Poisson skew with a smooth Cornish-Fisher limit, so dense shadows keep their grain (dye_clouds zeroed it when w < 1e-3)
  5. Weak cross-layer correlation from shared first-developer iodide fluctuations
  6. (2026-12-05) Two scales: fine dye clouds nearly independent per layer plus 15 um grain clumps mostly shared by the layers, fitted
     to private non-JPEG Kodachrome scans (chroma/luma 0.35 at 11 um, was 0.52: the red/green/blue speckle); noise fields in the
     shared core grain_field.py
  7. (2026-12-05) ISO reference: the sheet RMS is met at gross diffuse visual density 1.0 (ISO 5-3, illuminant A x V) with the exact
     visual-density slope per dye there; measured by granularity.py at 0.97-0.99 x the sheet at 2-12 um pitch (was 1.17-1.28 x)

Provenance: RMS granularity at D 1.0 through 48 um `datasheet`; cloud size (3.0 um K-14, 4.5 um E-6) `assumption` (literature 1-15 um);
crowding eta 0.45 `assumption` (Trabka 1971, checked on 28 K-14 scans); layer correlation 0.15 `assumption`;
clumps: see grain_field.py.
"""
import numpy as np

import fastops
import granularity

from grain_field import APERTURE_UM, CLUMP_CORR, CLUMP_UM, CLUMP_WEIGHT, aperture_variance  # noqa: F401  (shared core, 2026-12-05)
from grain_field import cloud_field as _cloud_field


def parseval_aperture_gain(cloud_um, um_per_px, aperture_um=APERTURE_UM):
    """Gain k = 1/sqrt(aperture variance): k x a unit-pixel-variance _cloud_field reads std 1 through the aperture."""
    return 1.0 / np.sqrt(max(aperture_variance(cloud_um, um_per_px, aperture_um), 1e-12))


_ISO_REF = {}


def iso_reference(stock):
    """Neutral-scale dye amounts at gross diffuse visual density 1.0 and d(visual density)/d(amount) per dye there."""
    key = (stock.name, id(stock))
    if key not in _ISO_REF:
        sd = lambda a: stock.base + np.asarray(a) @ stock.dye.T
        V = granularity.visual_density(sd(stock.amounts))
        a_ref = np.array([float(np.interp(1.0, V[::-1], stock.amounts[::-1, c])) for c in range(3)])
        h = 1e-4; v0 = float(granularity.visual_density(sd(a_ref)))
        dv = np.array([(float(granularity.visual_density(sd(a_ref + h * np.eye(3)[c]))) - v0) / h for c in range(3)])
        _ISO_REF[key] = (a_ref, dv)
    return _ISO_REF[key]


def apply(stock, logH, um_per_px, v_k=None, cloud_um=None, strength=1.0,
          crowding_eta=0.45, layer_corr=0.15, seed=0, skew=True,
          clump_um=CLUMP_UM, clump_weight=CLUMP_WEIGHT, clump_corr=CLUMP_CORR):
    """Apply physical crowded-emulsion dye-cloud grain per layer, returning new logH (float32).
    Two scales: fine dye clouds (cloud_um, nearly independent per layer, layer_corr) and grain clumps (clump_um, mostly shared
    across layers, clump_corr) carrying clump_weight of the pixel variance. clump_weight=0 gives the one-scale grain of v2."""
    if strength <= 0.0:
        return np.asarray(logH, np.float32)

    if cloud_um is None:
        cloud_um = 3.0 if stock.process == "K-14" else 4.5

    logH = np.asarray(logH, np.float32)
    rng = np.random.default_rng(seed)
    cv = fastops.curves(stock)
    sig_px = float(cloud_um) / float(um_per_px)
    w_c = float(np.clip(clump_weight, 0.0, 1.0))
    clump_px = float(clump_um) / float(um_per_px)
    v_fine = aperture_variance(cloud_um, um_per_px, APERTURE_UM)
    v_clump = aperture_variance(clump_um, um_per_px, APERTURE_UM) if w_c > 0 else 0.0
    gain = 1.0 / np.sqrt(max((1.0 - w_c) * v_fine + w_c * v_clump, 1e-12))
    # layer correlation as read through the 48 um aperture (the clumps dominate there)
    rho_ap = ((1.0 - w_c) * v_fine * layer_corr + w_c * v_clump * clump_corr) / max((1.0 - w_c) * v_fine + w_c * v_clump, 1e-12)

    # ISO reference (2026-12-05): dye amounts on the neutral scale at gross diffuse visual density 1.0 (ISO 5-3, illuminant A x V),
    # and the local slope of visual density per dye there; v_k (unit-dye visual density) is no longer used: it read 1.17-1.28x high
    a_ref, dv_da = iso_reference(stock)
    a_max = np.array([float(cv.amax[c]) for c in range(3)])

    # per-layer sigma proportional to sqrt(a_ref), scaled so the visual sum (with layer correlation rho:
    # var = sum v_k^2 s_k^2 + rho sum_{j != k} v_j v_k s_j s_k) through the 48 um aperture equals the sheet's RMS x strength
    raw_s = np.sqrt(np.maximum(a_ref, 1e-4))
    v = dv_da * raw_s
    cov_sum = float(np.sum(v * v) + rho_ap * (np.sum(v) ** 2 - np.sum(v * v)))
    target_vis_sig = (float(stock.rms) / 1000.0) * float(gain) * float(strength)
    scale_sig = target_vis_sig / np.sqrt(max(cov_sum, 1e-12))
    sig_ref = raw_s * scale_sig

    shared = _cloud_field(logH.shape[:2], sig_px, rng) if layer_corr > 0 else None
    shared_clump = _cloud_field(logH.shape[:2], clump_px, rng) if (w_c > 0 and clump_corr > 0) else None
    out = np.empty_like(logH)

    H, W = logH.shape[:2]; a_strip = np.empty((H, W), np.float32)
    for k in range(3):
        a = np.maximum(cv.amount(logH[..., k], k), np.float32(1e-4))
        ak_ref = np.float32(max(a_ref[k], 1e-4))
        ak_max = np.float32(max(a_max[k], 1e-4))
        den = ak_ref * max(1.0 - crowding_eta * float(ak_ref / ak_max), 0.15)
        n_ind = _cloud_field(a.shape, sig_px, rng)  # random fields in the same order as before (same grain for the same seed)
        m_ind = _cloud_field(a.shape, clump_px, rng) if w_c > 0 else None

        def strip(sl, a=a, n_ind=n_ind, m_ind=m_ind, ak_max=ak_max, den=den):  # per-pixel steps on row strips, on threads (2026-12-21)
            a = a[sl]
            # Crowded-emulsion reversal curve (Trabka 1971): rises as sqrt(a) in highlights, plateaus in shadows
            num = a * np.maximum(np.float32(1.0) - np.float32(crowding_eta) * a / ak_max, np.float32(0.15))
            s = np.float32(sig_ref[k]) * np.sqrt(num / np.float32(den))
            n = n_ind[sl]
            if shared is not None:
                n = np.float32(np.sqrt(layer_corr)) * shared[sl] + np.float32(np.sqrt(1.0 - layer_corr)) * n
            if w_c > 0:
                m = m_ind[sl]
                if shared_clump is not None:
                    m = np.float32(np.sqrt(clump_corr)) * shared_clump[sl] + np.float32(np.sqrt(1.0 - clump_corr)) * m
                n = np.float32(np.sqrt(1.0 - w_c)) * n + np.float32(np.sqrt(w_c)) * m
            if skew:
                # Smooth compound-Poisson lognormal skew with exact Cornish-Fisher fallback as w -> 0 (NEVER zeros out!)
                w = np.minimum(s / a / np.float32(3.0), np.float32(0.55))
                # For w >= 0.02 use exact standardized lognormal; for w < 0.02 use smooth 2nd-order Taylor expansion
                # (exp(w n) - exp(w^2/2)) / sqrt((exp(w^2)-1)exp(w^2)) = n + 0.5*w*(n^2 - 1) + O(w^2)
                large = w >= np.float32(0.02)
                w_safe = np.where(large, w, np.float32(0.02))
                w2_s = w_safe * w_safe
                n_logn = (np.exp(w_safe * n) - np.exp(np.float32(0.5) * w2_s)) / np.sqrt((np.exp(w2_s) - np.float32(1.0)) * np.exp(w2_s))
                n_small = n + np.float32(0.5) * w * (n * n - np.float32(1.0))
                n = np.where(large, n_logn, n_small)
            a_strip[sl] = np.maximum(a + s * n, np.float32(0.0))

        fastops.by_rows(strip, H, W)
        out[..., k] = cv.logH(a_strip, k)

    return out
