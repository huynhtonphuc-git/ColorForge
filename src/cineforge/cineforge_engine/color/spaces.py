"""RGB color spaces, transfer functions and Oklab/Oklch.

All image arrays are float arrays shaped (..., 3). Scene-referred data is unbounded:
nothing here clips unless it says so.
"""
from __future__ import annotations

import numpy as np

D65 = (0.3127, 0.3290)
D60 = (0.32168, 0.33767)  # ACES white


def _xy_to_xyz(xy) -> np.ndarray:
    x, y = xy
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def rgb_to_xyz_matrix(primaries, white) -> np.ndarray:
    """RGB->XYZ matrix for the given xy primaries and white point (native white)."""
    p = np.array([_xy_to_xyz(c) for c in primaries]).T
    s = np.linalg.solve(p, _xy_to_xyz(white))
    return p * s


_BRADFORD = np.array(
    [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
)


def bradford(src_white, dst_white) -> np.ndarray:
    s = _BRADFORD @ _xy_to_xyz(src_white)
    d = _BRADFORD @ _xy_to_xyz(dst_white)
    return np.linalg.inv(_BRADFORD) @ np.diag(d / s) @ _BRADFORD


class RGBSpace:
    """Linear RGB space defined by primaries and white. Matrices go through D65 XYZ."""

    def __init__(self, name: str, primaries, white):
        self.name = name
        self.primaries = primaries
        self.white = white
        self.rgb_to_xyz = rgb_to_xyz_matrix(primaries, white)
        self.to_xyz_d65 = bradford(white, D65) @ self.rgb_to_xyz
        self.from_xyz_d65 = np.linalg.inv(self.to_xyz_d65)
        self.luma = self.to_xyz_d65[1].copy()  # Y row: relative luminance weights

    def __repr__(self) -> str:
        return f"RGBSpace({self.name})"


SRGB = RGBSpace("sRGB", ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)), D65)
DISPLAY_P3 = RGBSpace("Display P3", ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)), D65)
REC2020 = RGBSpace("Rec.2020", ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), D65)
ACESCG = RGBSpace("ACEScg", ((0.713, 0.293), (0.165, 0.830), (0.128, 0.044)), D60)
ACES2065_1 = RGBSpace("ACES2065-1", ((0.7347, 0.2653), (0.0, 1.0), (0.0001, -0.0770)), D60)  # AP0

# The grading working space: scene-linear BT.2020, D65 (user decision 2026-11-12; was ACEScg).
# Same primaries and white as ColorForge's CF-Scene, so that data needs no conversion.
WORKING = REC2020

SPACES = {"srgb": SRGB, "display-p3": DISPLAY_P3, "rec2020": REC2020, "acescg": ACESCG}


def convert(rgb, src: RGBSpace, dst: RGBSpace) -> np.ndarray:
    """Convert linear RGB between spaces (Bradford-adapted through D65 XYZ)."""
    rgb = np.asarray(rgb)
    if src is dst:
        return rgb
    m = dst.from_xyz_d65 @ src.to_xyz_d65
    return rgb @ m.T.astype(rgb.dtype if rgb.dtype.kind == "f" else np.float64)


def srgb_eotf(enc):
    """sRGB encoded -> linear. Sign-preserving for out-of-range input."""
    enc = np.asarray(enc)
    a = np.abs(enc)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return np.sign(enc) * lin


def srgb_oetf(lin):
    """Linear -> sRGB encoded. Sign-preserving for out-of-range input."""
    lin = np.asarray(lin)
    a = np.abs(lin)
    enc = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    return np.sign(lin) * enc


# Oklab (Bjorn Ottosson, 2020). Defined on linear sRGB primaries, D65.
_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def to_oklab(rgb, space: RGBSpace) -> np.ndarray:
    """Linear RGB in `space` -> Oklab (L, a, b). Handles unbounded and negative values."""
    srgb = convert(np.asarray(rgb), space, SRGB)
    lms = srgb @ _M1.T.astype(srgb.dtype)
    return np.cbrt(lms) @ _M2.T.astype(srgb.dtype)


def from_oklab(lab, space: RGBSpace) -> np.ndarray:
    lab = np.asarray(lab)
    lms_ = lab @ _M2_INV.T.astype(lab.dtype)
    srgb = (lms_ ** 3) @ _M1_INV.T.astype(lab.dtype)
    return convert(srgb, SRGB, space)


def oklab_to_oklch(lab) -> np.ndarray:
    lab = np.asarray(lab)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    return np.stack([lab[..., 0], c, h], axis=-1)


def oklch_to_oklab(lch) -> np.ndarray:
    lch = np.asarray(lch)
    hr = np.radians(lch[..., 2])
    return np.stack([lch[..., 0], lch[..., 1] * np.cos(hr), lch[..., 1] * np.sin(hr)], axis=-1)
