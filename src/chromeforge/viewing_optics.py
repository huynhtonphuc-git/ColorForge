"""Projected slide (ChromeForge v2, Proposal E, approved 2026-11-30): the "projector" view.

  bake_viewing_lut        log H -> light through the dyes from a 3200 K tungsten-halogen lamp behind Schott KG3 heat glass, condenser
                          Callier Q 1.03 (bleached dye image), base white = 1.0
  apply_projector_optics  wide-angle lens veiling glare (1.2 % Gaussian halo, 2.5 % of frame width), room-bounce flare that grows with
                          the frame's mean luminance (f = 0.002 + 0.025 x Ymean), then CAM16 dark 100 cd/m2 -> dim 80 cd/m2 to linear
                          Display P3, not yet gamut-mapped

Provenance: lamp 3200 K `datasheet` (projector lamps, e.g. ELH/EHJ); KG3 transmittance, Callier Q 1.03 (literature 1.02-1.05), flare and
veil constants `assumption`.
"""
import colour
import cv2
import numpy as np

import film
import scanner_optics

_LUT = {}


def kg3_filter_transmittance(wl=film.WL):
    """Approximate Schott KG3 (3 mm) heat glass in the visible: ~0.88 at 500 nm, rolling off past 680 nm (assumption)."""
    t_vis = 0.89 - 0.04 * ((wl - 500.0) / 200.0) ** 2
    return np.clip(t_vis / (1.0 + np.exp((wl - 725.0) / 22.0)), 0.05, 0.95)


def projector_lamp_spectrum(cct=3200):
    return colour.sd_blackbody(cct, film.SHAPE).values * kg3_filter_transmittance(film.WL)


def bake_viewing_lut(stock, mode="projector_35mm", n=65, lo=-3.2, hi=1.0, callier_q=1.03):
    """3D LUT log H -> linear D65-adapted BT.2020 for the projector (base white = 1.0)."""
    if mode != "projector_35mm":
        raise ValueError(f"unknown viewing mode: {mode}")
    key = (stock.name, mode, round(float(callier_q), 3), int(n))
    if key in _LUT:
        return _LUT[key]
    lamp = projector_lamp_spectrum(3200)
    g = np.linspace(lo, hi, n); amt = np.stack([np.interp(g, stock.loge, stock.amounts[:, c]) for c in range(3)], 1)
    sd = stock.base[None, None, None, :] + callier_q * (amt[:, None, None, 0, None] * stock.dye[:, 0] + amt[None, :, None, 1, None] * stock.dye[:, 1] + amt[None, None, :, 2, None] * stock.dye[:, 2])
    XYZ = (10.0 ** (-sd) * lamp) @ film.CMF; white = (10.0 ** (-stock.base) * lamp) @ film.CMF
    XYZ = colour.adaptation.chromatic_adaptation_VonKries(XYZ / white[1], white / white[1], film.D65, "Bradford")
    out = dict(grid=(lo, hi, n), bt2020=(XYZ @ film.XYZ_TO_BT2020.T).astype(np.float32), mode=mode, callier_q=callier_q)
    _LUT[key] = out
    return out


PROJECTOR_VIEW = dict(flare=0.0, src=dict(L_w=100.0, surround="Dark"), dst=dict(L_w=80.0, surround="Dim"), match="C")


def apply_projector_optics(bt2020, f_base=0.002, k_room=0.025, lens_veil=0.012):
    """Lens veil + room flare in linear light, then CAM16 dark -> dim; returns linear Display P3 (not gamut-mapped)."""
    rgb = np.maximum(np.asarray(bt2020, np.float32), 0.0)
    H, W = rgb.shape[:2]
    veil = scanner_optics._blur(rgb, max(2.0, 0.025 * max(H, W)), wide=True)
    rgb = np.float32(1.0 - lens_veil) * rgb + np.float32(lens_veil) * veil
    y_mean = float(np.mean(rgb[..., 0] * 0.2627 + rgb[..., 1] * 0.6780 + rgb[..., 2] * 0.0593))
    f_room = float(np.clip(f_base + k_room * y_mean, 0.0, 0.05))
    rgb = (rgb + np.float32(f_room)) / np.float32(1.0 + f_room)
    return scanner_optics.apply_appearance(rgb, PROJECTOR_VIEW, 1.5)
