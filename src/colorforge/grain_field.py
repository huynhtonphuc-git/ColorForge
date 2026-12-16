"""Spatially correlated grain noise fields and their exact 48 um aperture calibration, shared by ChromeForge and NegaForge (2026-12-05).

  cloud_field(shape, sig_px, rng)        zero-mean, unit-pixel-variance Gaussian-filtered white noise (dye clouds or clumps), any pitch
  aperture_variance(cloud_um, upx, ap)   variance of that field read through a circular aperture (exact discrete Parseval sum)
  two_scale(shape, n, cloud_um, upx, rng, ...)
                                         n layer fields of two scales: fine dye clouds (nearly independent per layer, layer_corr) plus
                                         grain clumps (clump_um, mostly shared, clump_corr) carrying clump_weight of the pixel variance;
                                         returns the fields, the gain that makes 1 unit of field read 1 unit through the aperture, and the
                                         layer correlation as the aperture reads it
Clump scale 15 um `assumption` (Stephenson & Saunders 2007); weight 0.5 and correlation 0.8 `measured` on private non-JPEG Kodachrome
scans (research/analysis/grain, research/reports/Slide film colour grain physics.md).
"""
import cv2
import numpy as np
from scipy.special import j1

APERTURE_UM = 48.0
CLUMP_UM = 15.0
CLUMP_WEIGHT = 0.5
CLUMP_CORR = 0.8


def cloud_field(shape, sig_px, rng):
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


def aperture_variance(cloud_um, um_per_px, aperture_um=APERTURE_UM):
    """Variance read through the circular aperture of a unit-pixel-variance cloud_field of this cloud size."""
    sig_px = float(cloud_um) / float(um_per_px)
    N = 128 if sig_px < 6 else int(2 ** np.ceil(np.log2(sig_px * 24)))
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
    ker = ker / np.sqrt(float(np.sum(ker * ker)))  # unit pixel variance
    H2 = np.abs(np.fft.rfft2(np.fft.ifftshift(ker))) ** 2
    fy = np.fft.fftfreq(N, d=float(um_per_px))[:, None]
    fx = np.fft.rfftfreq(N, d=float(um_per_px))[None, :]
    arg = np.pi * aperture_um * np.sqrt(fy * fy + fx * fx)
    mtf_ap = np.where(arg > 1e-6, 2.0 * j1(arg) / np.where(arg > 1e-6, arg, 1.0), 1.0)
    w_col = np.full(N // 2 + 1, 2.0)
    w_col[0] = 1.0
    if N % 2 == 0:
        w_col[-1] = 1.0
    return float(np.sum(H2 * (mtf_ap ** 2) * w_col[None, :]) / (N * N))


def two_scale_calibration(cloud_um, um_per_px, layer_corr=0.15, clump_um=CLUMP_UM, clump_weight=CLUMP_WEIGHT, clump_corr=CLUMP_CORR,
                          aperture_um=APERTURE_UM):
    """(gain, rho_ap): gain so that gain x a unit two-scale field reads 1 through the aperture; layer correlation through the aperture."""
    w_c = float(np.clip(clump_weight, 0.0, 1.0))
    v_f = aperture_variance(cloud_um, um_per_px, aperture_um)
    v_c = aperture_variance(clump_um, um_per_px, aperture_um) if w_c > 0 else 0.0
    v = max((1.0 - w_c) * v_f + w_c * v_c, 1e-12)
    return 1.0 / np.sqrt(v), ((1.0 - w_c) * v_f * layer_corr + w_c * v_c * clump_corr) / v


def two_scale(shape, n_layers, cloud_um, um_per_px, rng, layer_corr=0.15, clump_um=CLUMP_UM, clump_weight=CLUMP_WEIGHT, clump_corr=CLUMP_CORR):
    """Generator of n_layers unit-pixel-variance two-scale fields (float32, shape), in layer order."""
    w_c = float(np.clip(clump_weight, 0.0, 1.0))
    sig_px, clump_px = float(cloud_um) / um_per_px, float(clump_um) / um_per_px
    shared = cloud_field(shape, sig_px, rng) if layer_corr > 0 else None
    shared_clump = cloud_field(shape, clump_px, rng) if (w_c > 0 and clump_corr > 0) else None
    for _ in range(n_layers):
        n = cloud_field(shape, sig_px, rng)
        if shared is not None:
            n = np.float32(np.sqrt(layer_corr)) * shared + np.float32(np.sqrt(1.0 - layer_corr)) * n
        if w_c > 0:
            m = cloud_field(shape, clump_px, rng)
            if shared_clump is not None:
                m = np.float32(np.sqrt(clump_corr)) * shared_clump + np.float32(np.sqrt(1.0 - clump_corr)) * m
            n = np.float32(np.sqrt(1.0 - w_c)) * n + np.float32(np.sqrt(w_c)) * m
        yield n
