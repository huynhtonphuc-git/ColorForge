"""Development of every slide film, fast form of an offline simulation of the K-14 and E-6 processes (research/analysis/chromeforge_k14).

The simulation develops the film in depth, sideways and in time, with greys held to the maker's sheet. The app never runs it; it uses two baked parts:
  table      layer log exposures -> the log exposures at which the sheet's film shows the simulated dyes (even areas; greys map to themselves)
  neighbours what a place gains from its surroundings: developed-silver share minus its blur at three distances, through fitted weights
Data: data/stocks/develop/<film name>.npz, one per film, written by research/analysis/chromeforge_k14/bake.py (provenance inside)."""
from pathlib import Path
import cv2
import numpy as np
from numba import njit, prange

import fastops

DATA = Path(__file__).resolve().parents[2] / "data" / "stocks" / "develop"
_cache = {}


def file(stock):
    """A film's baked development; the film may have none."""
    return DATA / (stock.name.lower().replace(" ", "_") + ".npz")


def load(path):
    path = Path(path)
    if path not in _cache:
        with np.load(path) as z:
            _cache[path] = {k: z[k] for k in z.files}
    return _cache[path]


@njit(parallel=True, fastmath=True, cache=True)
def _tetra(lh, t, x0, step):
    """Tetrahedral lookup of a shift table, so equal exposures (greys) read only grey nodes."""
    H, W, _ = lh.shape; n = t.shape[0]; out = np.empty_like(lh)
    for y in prange(H):
        for x in range(W):
            i = [0, 0, 0]; f = [0.0, 0.0, 0.0]
            for k in range(3):
                v = min(max((lh[y, x, k] - x0) / step, 0.0), n - 1.0); i[k] = min(int(v), n - 2); f[k] = v - i[k]
            a = 0; b = 1; c = 2
            if f[a] < f[b]: a, b = b, a
            if f[b] < f[c]: b, c = c, b
            if f[a] < f[b]: a, b = b, a
            p = [i[0], i[1], i[2]]; w0 = 1.0 - f[a]; w1 = f[a] - f[b]; w2 = f[b] - f[c]; w3 = f[c]
            q0 = t[p[0], p[1], p[2]]; p[a] += 1; q1 = t[p[0], p[1], p[2]]; p[b] += 1; q2 = t[p[0], p[1], p[2]]; p[c] += 1; q3 = t[p[0], p[1], p[2]]
            for k in range(3):
                out[y, x, k] = lh[y, x, k] + w0 * q0[k] + w1 * q1[k] + w2 * q2[k] + w3 * q3[k]
    return out


def share(stock, lh):
    """Developed-silver share of each layer, from the sheet's dye curves: 1 = clear film, 0 = full dye."""
    out = np.empty_like(lh)

    def strip(sl):  # row strips on threads (2026-12-21), the same numbers
        for k in range(3):
            a = stock.amounts[:, k]; out[sl, :, k] = 1 - (np.interp(lh[sl, :, k], stock.loge, a) - a.min()) / (a.max() - a.min())
    fastops.by_rows(strip, *lh.shape[:2])
    return out


@njit(parallel=True, cache=True)
def _edges(out, n, s, w):
    """out[..., r] += sum over k of n[..., k] (w[k, 0, r] + s[..., r] (w[k, 1, r] + s[..., r] w[k, 2, r])), in float32, in the order the
    NumPy form ran it (bit-identical, one pass instead of 27 full-image passes; 2026-12-21)."""
    H, W, _ = out.shape
    for y in prange(H):
        for x in range(W):
            for r in range(3):
                sr = s[y, x, r]; acc = out[y, x, r]
                for k in range(3):
                    acc = acc + n[y, x, k] * (w[k, 0, r] + sr * (w[k, 1, r] + sr * w[k, 2, r]))
                out[y, x, r] = acc


def blur(s, sigma):
    """Gaussian blur; wide ones run on a reduced image."""
    r = int(max(1, sigma // 4))
    if r > 1 and min(s.shape[:2]) > 8 * r:
        H, W = s.shape[:2]; q = cv2.resize(s, (int(np.ceil(W / r)), int(np.ceil(H / r))), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(q, (0, 0), float(np.sqrt(max(sigma ** 2 - r * r / 6, 1e-3)) / r), borderType=cv2.BORDER_REFLECT), (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(s, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT) if sigma > .2 else s


def neighbours(s, sigmas_um, pitch_um):
    """Share minus its surroundings, per distance."""
    return [s - blur(s, v / pitch_um) for v in sigmas_um]


def apply(stock, lh, pitch_um, colour=1.0, edges=1.0, data=None):
    """Layer log exposures after the emulsion's optics -> after development. colour, edges: 1 = as simulated, 0 = off."""
    d = data or load(file(stock)); lh = np.ascontiguousarray(lh, np.float32); out = lh + np.float32(colour) * (_tetra(lh, d["table"], float(d["x0"]), float(d["step"])) - lh)
    if edges:
        s = share(stock, lh); W = d["weights"].astype(np.float32) * np.float32(edges)   # (distance, from layer, basis, to layer)
        for j, v in enumerate(d["sigmas_um"]):  # one distance at a time: the same sums, a third of the memory
            _edges(out, np.ascontiguousarray(s - blur(s, v / pitch_um)), s, np.ascontiguousarray(W[j]))
    return out
