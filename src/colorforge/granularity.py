"""ISO-style RMS granularity meter, shared by ChromeForge and NegaForge.

Diffuse RMS granularity as film data sheets print it (Kodak, Fujifilm; ISO 10505 / ANSI PH2.40 practice):
the standard deviation of diffuse density read through a 48 um circular aperture on a uniform patch, times 1000.
  - aperture: 48 um circle on the film (`datasheet`: every Kodak/Fuji sheet: "48 um aperture, 12x")
  - reference density: 1.0. Kodak: gross diffuse visual density (slides) or per layer R/G/B (motion-picture sheets);
    Fujifilm: 1.0 above Dmin (`datasheet` wording, see research/reports/Slide film colour grain physics.md)
  - visual density: ISO 5-3 spectral product, CIE illuminant A x V(lambda)

Pure measurement: the engines use it to calibrate and the tests to check that grain reads the sheet's number.
"""
import colour
import numpy as np
from scipy.signal import fftconvolve

import densitometry

APERTURE_UM = 48.0
WL = densitometry.WL
_A = colour.SDS_ILLUMINANTS["A"].copy().align(colour.SpectralShape(380, 780, 5)).values
_V = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(colour.SpectralShape(380, 780, 5)).values[:, 1]
VISUAL_PRODUCT = _A * _V / float((_A * _V).sum())  # ISO 5-3 visual density weighting


def visual_density(spectral_density):
    """Diffuse visual density (ISO 5-3, illuminant A x V) of spectral density (..., 81 wavelengths 380-780 nm)."""
    T = 10.0 ** -np.asarray(spectral_density, np.float64)
    return -np.log10(np.maximum(T @ VISUAL_PRODUCT, 1e-12))


def disc_kernel(um_per_px, aperture_um=APERTURE_UM, ss=8):
    """Area-weighted circular aperture (supersampled edge), sum 1."""
    r = aperture_um / 2.0 / um_per_px
    n = int(np.ceil(r)) + 1
    g = (np.arange(-n * ss, (n + 1) * ss) + 0.5) / ss - 0.5
    yy, xx = np.meshgrid(g, g, indexing="ij")
    m = ((xx * xx + yy * yy) <= r * r).astype(np.float64)
    k = m.reshape(2 * n + 1, ss, 2 * n + 1, ss).mean((1, 3))
    return k / k.sum()


def rms_granularity(D, um_per_px, aperture_um=APERTURE_UM):
    """sigma_D x 1000 through the circular aperture over a uniform patch D (2D, density). Uses only fully covered positions."""
    D = np.asarray(D, np.float64)
    k = disc_kernel(um_per_px, aperture_um)
    if min(D.shape) <= 2 * k.shape[0]:
        raise ValueError("patch too small for the aperture")
    m = fftconvolve(D - D.mean(), k, mode="valid")
    return float(m.std() * 1000.0)


def channel_stats(D3):
    """Grain colour statistics of a uniform 3-channel density patch: channel correlations and chroma/luma RMS ratio."""
    h = np.asarray(D3, np.float64).reshape(-1, 3)
    h = h - h.mean(0)
    C = h.T @ h / len(h)
    s = np.sqrt(np.diag(C))
    r = C / np.outer(s, s)
    M = np.array([[1, 1, 1] / np.sqrt(3), [1, -1, 0] / np.sqrt(2), [1, 1, -2] / np.sqrt(6)])
    O = M @ C @ M.T
    return dict(corr_rg=float(r[0, 1]), corr_rb=float(r[0, 2]), corr_gb=float(r[1, 2]),
                chroma_luma=float(np.sqrt((O[1, 1] + O[2, 2]) / 2 / O[0, 0])))
