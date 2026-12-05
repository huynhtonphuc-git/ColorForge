"""Scanned slide (ChromeForge v2, Proposal G, approved 2026-11-30): what a 35 mm film scanner records from the slide. Used by Real Film Texture.

  slide_meter_exposure   a camera's centre-weighted mean meter: 18 % grey -> the film's speed point + bias; no highlight-protecting pull-down,
                         so skies and speculars run into the slide's own shoulder and clear film as on a real slide
  bake_scanner_lut       log H -> transmitted light through the developed dyes, condenser Callier Q 1.06, normalised at ISO 2240 white
                         (green Dmin + 0.15 -> Y 1.0) with the scanner's optical floor at D 3.15 subtracted: ~5.2 stops of slide range;
                         clear film > 1.0, left unclipped for the scatter below
  scan_scatter           thin-plastic transmission PSF in linear light before any clipping: scanner lens (2.6 um), gelatin/base forward
                         scatter (11 um) and the cellulose triacetate skirt (85 um), weights from a 400k-photon Monte Carlo; energy kept;
                         then CAM16 lightbox appearance (1270 -> 80 cd/m2, dim -> dim) to linear Display P3, not yet gamut-mapped

Provenance: ISO 2240 white (Dmin + 0.15) and base thickness `datasheet`/standard; Callier Q 1.06, lens 2.6 um, Dmax 3.15 `assumption`
(bounded 1.02-1.08); scatter weights `measured` in the Monte Carlo (data/chromeforge/scanner_mc.json), radii `assumption`.
"""
import json
from pathlib import Path

import colour
import cv2
import numpy as np
from numba import njit, prange

import film
import output

ROOT = Path(__file__).resolve().parents[2]
SCAN_MC = ROOT / "data" / "chromeforge" / "scanner_mc.json"
_SCAN_LUT = {}
_APP_LUT = {}
_MC = None
_XYZ_TO_P3 = np.linalg.inv(output.rgb_to_xyz(output.SPACES["p3"]))


def _mc_weights():
    """Near (< 35 um) and skirt (>= 35 um) scatter fractions per process from the Monte Carlo."""
    global _MC
    if _MC is None:
        if SCAN_MC.exists():
            _MC = {k: (min(0.06, float(v.get("near_scatter_fraction_lt35um", 0.032))), min(0.03, max(0.012, float(v.get("plastic_skirt_fraction_ge35um", 0.005)) * 2.0)))
                   for k, v in json.loads(SCAN_MC.read_text(encoding="utf-8")).items()}
        else:
            _MC = {"E6": (0.035, 0.014), "K14": (0.032, 0.012)}
    return _MC


def slide_meter_exposure(scene, stock, slide_bias_ev=-0.10):
    """Centre-weighted geometric-mean meter (65 % centre two thirds, 35 % whole frame); returns (ev, report) like film.auto_exposure."""
    H, W = scene.shape[:2]; Y = np.array([0.2627, 0.6780, 0.0593], np.float32)
    yc = (scene[H // 6:H - H // 6:8, W // 6:W - W // 6:8].reshape(-1, 3) @ Y); yo = (scene[::12, ::12].reshape(-1, 3) @ Y)
    yc = yc[yc > 1e-5]; yo = yo[yo > 1e-5]
    if not len(yc) or not len(yo):
        return float(slide_bias_ev), dict(ev=round(slide_bias_ev, 2), mode="slide meter (empty frame)")
    lm = 0.65 * float(np.mean(np.log(yc))) + 0.35 * float(np.mean(np.log(yo)))
    ev = float(np.clip(np.log2(0.18 / np.exp(lm)) + slide_bias_ev, -5.0, 5.0))
    return ev, dict(ev=round(ev, 2), mode="slide meter, centre-weighted, no highlight pull-down", bias_ev=slide_bias_ev)


def bake_scanner_lut(stock, callier_q=1.06, d_white_above_dmin=0.15, d_max_scan=3.15, n=65, lo=-3.2, hi=1.0):
    """3D LUT log H -> linear transmitted D65-adapted BT.2020 (white = 1.0, clear film above 1.0, unclipped)."""
    key = (stock.name, round(float(callier_q), 3), round(float(d_white_above_dmin), 3), round(float(d_max_scan), 3), int(n))
    if key in _SCAN_LUT:
        return _SCAN_LUT[key]
    lamp = film.daylight(5000) if stock.process == "E-6" else colour.sd_blackbody(3200, film.SHAPE).values
    g = np.linspace(lo, hi, n); amt = np.stack([np.interp(g, stock.loge, stock.amounts[:, c]) for c in range(3)], 1)
    sd = stock.base[None, None, None, :] + callier_q * (amt[:, None, None, 0, None] * stock.dye[:, 0] + amt[None, :, None, 1, None] * stock.dye[:, 1] + amt[None, None, :, 2, None] * stock.dye[:, 2])
    XYZ = (10.0 ** (-sd) * lamp) @ film.CMF
    base = (10.0 ** (-stock.base) * lamp) @ film.CMF; wp = base / base[1]
    lh_w = float(np.interp(float(stock.D[-1, 1]) + d_white_above_dmin, stock.D[::-1, 1], stock.loge[::-1]))
    amt_w = np.array([np.interp(lh_w, stock.loge, stock.amounts[:, c]) for c in range(3)])
    XYZ_w = (10.0 ** (-(stock.base + callier_q * (amt_w @ stock.dye.T))) * lamp) @ film.CMF
    floor = base[1] * 10.0 ** (-float(d_max_scan))
    XYZ = np.maximum((XYZ - floor * wp[None, None, None, :]) / max(float(XYZ_w[1] - floor), 1e-9), 0.0)
    XYZ = colour.adaptation.chromatic_adaptation_VonKries(XYZ, wp, film.D65, "Bradford")
    out = dict(grid=(lo, hi, n), bt2020=np.maximum(XYZ @ film.XYZ_TO_BT2020.T, 0.0).astype(np.float32), callier_q=callier_q, lh_white=lh_w)
    _SCAN_LUT[key] = out
    return out


@njit(parallel=True, nogil=True, cache=True)
def _lut3d(logH, table, lo, step, out):
    """Trilinear 3D LUT on a uniform log H grid (same result as film.apply_lut_cpu)."""
    H, W, _ = logH.shape; N = table.shape[0]; inv = np.float32(1.0 / step); top = np.float32(N - 1.00001)
    for y in prange(H):
        for x in range(W):
            u = min(max((logH[y, x, 0] - lo) * inv, np.float32(0.0)), top); v = min(max((logH[y, x, 1] - lo) * inv, np.float32(0.0)), top)
            t = min(max((logH[y, x, 2] - lo) * inv, np.float32(0.0)), top)
            i0 = int(u); j0 = int(v); k0 = int(t); fr = u - i0; fg = v - j0; fb = t - k0; omb = 1 - fb
            w00 = (1 - fr) * (1 - fg); w01 = (1 - fr) * fg; w10 = fr * (1 - fg); w11 = fr * fg
            for c in range(3):
                out[y, x, c] = (w00 * (table[i0, j0, k0, c] * omb + table[i0, j0, k0 + 1, c] * fb) + w01 * (table[i0, j0 + 1, k0, c] * omb + table[i0, j0 + 1, k0 + 1, c] * fb)
                                + w10 * (table[i0 + 1, j0, k0, c] * omb + table[i0 + 1, j0, k0 + 1, c] * fb) + w11 * (table[i0 + 1, j0 + 1, k0, c] * omb + table[i0 + 1, j0 + 1, k0 + 1, c] * fb))


def apply_lut(logH, lut, key="bt2020"):
    lo, hi, n = lut["grid"]; lh = np.ascontiguousarray(logH, np.float32); out = np.empty_like(lh)
    _lut3d(lh, np.ascontiguousarray(lut[key], np.float32), np.float32(lo), np.float32((hi - lo) / (n - 1)), out)
    return out


@njit(parallel=True, nogil=True, cache=True)
def _lut_cbrt(img, lut, top, out):
    """Trilinear LUT over u = cbrt(clip(img, 0, top) / top)."""
    H, W, _ = img.shape; N = lut.shape[0]; scale = np.float32(N - 1); inv = np.float32(1.0 / top); third = np.float32(1.0 / 3.0)
    for y in prange(H):
        for x in range(W):
            u = (min(max(img[y, x, 0], np.float32(0.0)), top) * inv) ** third * scale; v = (min(max(img[y, x, 1], np.float32(0.0)), top) * inv) ** third * scale
            t = (min(max(img[y, x, 2], np.float32(0.0)), top) * inv) ** third * scale
            i0 = min(int(u), N - 2); j0 = min(int(v), N - 2); k0 = min(int(t), N - 2); fr = u - i0; fg = v - j0; fb = t - k0; omb = 1 - fb
            w00 = (1 - fr) * (1 - fg); w01 = (1 - fr) * fg; w10 = fr * (1 - fg); w11 = fr * fg
            for c in range(3):
                out[y, x, c] = (w00 * (lut[i0, j0, k0, c] * omb + lut[i0, j0, k0 + 1, c] * fb) + w01 * (lut[i0, j0 + 1, k0, c] * omb + lut[i0, j0 + 1, k0 + 1, c] * fb)
                                + w10 * (lut[i0 + 1, j0, k0, c] * omb + lut[i0 + 1, j0, k0 + 1, c] * fb) + w11 * (lut[i0 + 1, j0 + 1, k0, c] * omb + lut[i0 + 1, j0 + 1, k0 + 1, c] * fb))


def appearance_lut(v_cfg, top, n=33):
    """33^3 LUT: linear BT.2020 (cube-root spaced up to `top`) -> CAM16 appearance -> linear Display P3."""
    key = (json.dumps(v_cfg, sort_keys=True), round(float(top), 3), int(n))
    if key not in _APP_LUT:
        vals = top * np.linspace(0.0, 1.0, n) ** 3; rr, gg, bb = np.meshgrid(vals, vals, vals, indexing="ij")
        xyz = film.appearance(np.stack([rr, gg, bb], -1) @ np.linalg.inv(film.XYZ_TO_BT2020).T, v_cfg)
        _APP_LUT[key] = np.ascontiguousarray((xyz @ _XYZ_TO_P3.T).astype(np.float32))
    return _APP_LUT[key]


def apply_appearance(bt2020, v_cfg, top):
    img = np.ascontiguousarray(bt2020, np.float32); out = np.empty_like(img); _lut_cbrt(img, appearance_lut(v_cfg, top), np.float32(top), out)
    return out


LIGHTBOX_VIEW = dict(flare=0.0, src=dict(L_w=1270.0, surround="Dim"), dst=dict(L_w=80.0, surround="Dim"), match="C")


def _blur(rgb, sig_px, wide=False):
    """Gaussian blur; very wide kernels at 1/8 size (> 20x faster, the skirt has no fine detail)."""
    H, W = rgb.shape[:2]
    if wide and max(H, W) >= 512:
        s = cv2.resize(rgb, (max(32, W // 8), max(32, H // 8)), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(s, (0, 0), max(0.3, sig_px / 8.0), borderType=cv2.BORDER_REFLECT), (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(rgb, (0, 0), sig_px, borderType=cv2.BORDER_REFLECT)


def scan_scatter(bt2020, process="E-6", pitch_um=5.0, sigma_lens_um=2.6, sigma_near_um=11.0, sigma_skirt_um=85.0, scale=1.0):
    """Thin-plastic transmission scatter in linear transmitted light (weights sum to 1), then lightbox appearance -> linear Display P3
    (not gamut-mapped, not clipped)."""
    rgb = np.maximum(np.asarray(bt2020, np.float32), 0.0)
    wn, ws = _mc_weights().get("K14" if process == "K-14" else "E6", (0.035, 0.014))
    wn = float(np.clip(wn * scale, 0.0, 0.12)); ws = float(np.clip(ws * scale, 0.0, 0.06)); wc = 1.0 - wn - ws
    sl = sigma_lens_um / pitch_um; core = _blur(rgb, sl) if sl >= 0.25 else rgb
    sn = sigma_near_um / pitch_um; near = _blur(rgb, sn) if (wn > 0 and sn >= 0.3) else core
    ss = sigma_skirt_um / pitch_um; skirt = _blur(rgb, ss, wide=True) if (ws > 0 and ss >= 1.0) else core
    mixed = np.float32(wc) * core + np.float32(wn) * near + np.float32(ws) * skirt
    return apply_appearance(mixed, LIGHTBOX_VIEW, 1.6)
