"""Spectral exposure (ChromeForge v2, Proposal A, approved 2026-11-30): scene BT.2020 -> film layer log exposure with a natural-reflectance
correction to the 3x3 exposure matrix.

The 3x3 matrix (film.fit_exposure_matrix) misses the film's real spectral exposure because the layers' sensitivities are not a linear
mix of the CIE matching functions; the error is largest in the red layer (~0.08-0.11 log H RMS). Here a smooth Gaussian-RBF correction
log_phi(u_r, u_g) over BT.2020 chromaticity is fitted to the exact spectral exposures of 190 measured natural reflectances
(colour-science rawtoaces_v1 training set), tabulated on a 49x49 grid and pinned to zero at neutral, so greys are unchanged.
Out-of-sample red RMS on Kodachrome 64: 0.111 -> 0.061 log H. One fused Numba pass, ~0.1 s at 12.5 MP.

Provenance: film sensitivities `datasheet` (stock file); 190 reflectances `measured` (colour-science dataset); D55 taking light
`assumption`; RBF sigma 0.12 and ridge 0.20 `assumption` (validated out of sample on ColorChecker N Ohta).
"""
import hashlib
import os
from pathlib import Path

import colour
import numpy as np
from numba import njit, prange

import film

CACHE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ColorForge" / "lut_cache" / "spectral"
_MEM = {}


def build_table(stock, illum=None, grid_n=49, sigma_uv=0.12, lam_reg=0.20, use_cache=True):
    """49x49 chromaticity table of log10 exposure corrections for (stock, taking light). Kept in memory and on disk."""
    illum = film.daylight(5500) if illum is None else illum
    M, _ = film.fit_exposure_matrix(stock, illum)
    h = hashlib.sha1(stock.name.encode() + np.asarray(stock.sens, np.float32).tobytes() + np.asarray(illum, np.float32).tobytes()
                     + f"_{grid_n}_{sigma_uv}_{lam_reg}_rbf1".encode()).hexdigest()[:12]
    if h in _MEM:
        return _MEM[h]
    path = CACHE / f"{stock.name.replace(' ', '_').replace('/', '_')}_{h}.npz"
    if use_cache and path.exists():
        try:
            with np.load(path) as z:
                _MEM[h] = dict(M=z["M"], log_phi=z["log_phi"], grid_n=int(z["grid_n"]))
                return _MEM[h]
        except (OSError, KeyError, ValueError):
            pass

    R = colour.characterisation.read_training_data_rawtoaces_v1().copy().align(film.SHAPE).values
    R = np.c_[R, np.full(len(film.WL), 0.18)]  # exact neutral grey anchor
    white = illum @ film.CMF; wp = white / white[1]
    XYZ = (R * illum[:, None]).T @ film.CMF
    XYZ65 = colour.adaptation.chromatic_adaptation_VonKries(XYZ / white[1], wp, film.D65, "Bradford")
    rgb = np.maximum(XYZ65 @ film.XYZ_TO_BT2020.T, 1e-6); uv = rgb[:, :2] / rgb.sum(1, keepdims=True)
    grey = (np.full(len(film.WL), 0.18) * illum) @ stock.sens
    E_exact = np.maximum(((R * illum[:, None]).T @ stock.sens) / grey[None, :], 1e-6)
    y = np.log10(E_exact / (np.maximum(rgb @ M.T, 1e-6) / 0.18))
    K = np.exp(-np.sum((uv[:, None] - uv[None]) ** 2, -1) / (2 * sigma_uv ** 2))
    alpha = np.linalg.solve(K + lam_reg * np.eye(len(uv)), y)
    us = np.linspace(0.0, 1.0, grid_n); Ur, Ug = np.meshgrid(us, us, indexing="ij"); grid = np.column_stack([Ur.ravel(), Ug.ravel()])
    pred = np.exp(-np.sum((grid[:, None] - uv[None]) ** 2, -1) / (2 * sigma_uv ** 2)) @ alpha
    log_phi = np.clip(pred, -0.35, 0.35).reshape(grid_n, grid_n, 3).astype(np.float32)
    t = (grid_n - 1) / 3.0; i = int(np.floor(t)); f = t - i  # pin neutral (u_r = u_g = 1/3) to exactly zero
    log_phi -= ((1 - f) ** 2 * log_phi[i, i] + f * (1 - f) * (log_phi[i + 1, i] + log_phi[i, i + 1]) + f * f * log_phi[i + 1, i + 1])[None, None]
    out = dict(M=M.astype(np.float32), log_phi=log_phi, grid_n=grid_n)
    try:
        CACHE.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, M=out["M"], log_phi=log_phi, grid_n=np.int32(grid_n)); tmp.replace(path)
    except OSError:
        pass
    _MEM[h] = out
    return out


@njit(parallel=True, nogil=True, cache=True)
def _apply(img, M, log_phi, grid_n, off, out):
    """Fused: M @ rgb -> log10(E / 0.18) + bilinear log_phi(u_r, u_g) + ISO/EV offset."""
    H, W, _ = img.shape; scale = np.float32(grid_n - 1); top = grid_n - 2; inv_ln10 = np.float32(1.0 / np.log(10.0)); tiny = np.float32(1e-6)
    for y in prange(H):
        for x in range(W):
            r = img[y, x, 0]; g = img[y, x, 1]; b = img[y, x, 2]
            rp = max(r, np.float32(0.0)); gp = max(g, np.float32(0.0)); bp = max(b, np.float32(0.0)); s = rp + gp + bp
            ur = rp / s if s > tiny else np.float32(1.0 / 3.0); ug = gp / s if s > tiny else np.float32(1.0 / 3.0)
            fx = min(max(ur * scale, np.float32(0.0)), np.float32(grid_n - 1.0001)); fy = min(max(ug * scale, np.float32(0.0)), np.float32(grid_n - 1.0001))
            ix = min(int(fx), top); iy = min(int(fy), top); tx = fx - ix; ty = fy - iy
            w00 = (1 - tx) * (1 - ty); w10 = tx * (1 - ty); w01 = (1 - tx) * ty; w11 = tx * ty
            for c in range(3):
                e = max(M[c, 0] * r + M[c, 1] * g + M[c, 2] * b, tiny) / np.float32(0.18)
                d = w00 * log_phi[ix, iy, c] + w10 * log_phi[ix + 1, iy, c] + w01 * log_phi[ix, iy + 1, c] + w11 * log_phi[ix + 1, iy + 1, c]
                out[y, x, c] = np.log(e) * inv_ln10 + d + off


def scene_to_logH(img, table, stock, ev=0.0):
    """Scene BT.2020 -> log10 H (lux-s) per layer; same scale as film.scene_to_logH."""
    img = np.ascontiguousarray(img, np.float32); out = np.empty_like(img)
    _apply(img, table["M"], table["log_phi"], int(table["grid_n"]), np.float32(np.log10(10.0 / stock.iso) + ev * np.log10(2.0)), out)
    return out
