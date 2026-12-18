"""ReversalForge film model through the scanning camera: dye amounts (C, M, Y) -> scan densities, used by the three-channel
engine for the dyes' cross-talk matrix (trichrome.matrix) and the data sheet's grey scale (trichrome.sheet_line).

Forward model per pixel (DISPE semantics: spectral density = D_cmy . channel_density(l) + base_density(l)):
  x_c(d) = sum_l S_c(l) I(l) 10^-(base(l) + CD(l) d)      S camera sensitivity, I scan light
  D_cam_c(d) = -log10(x_c(d) / x_c(0))                  density above base + fog, as scan.scan_density measures it

Sources: film channel_density and base_density from the film's profile (Kodak data sheet, read by ColorForge); camera
sensitivities from the DISPE database (Jiang et al. 2013 measurements); the scan light is a CIE daylight / Planck spectrum fitted
to the light's raw ratio measured in the sprocket holes (`assumption`: shape; the ratio is measured)."""
import numpy as np
from scipy.optimize import least_squares

import bridge

# Scanning camera -> nearest measured camera in the database (`assumption`: same sensor generation)
CAMERA_MAP = {"NEX-5R": "SONY_NEX-5N", "NEX-5N": "SONY_NEX-5N", "NEX-5T": "SONY_NEX-5N", "NEX-6": "SONY_NEX-5N", "NEX-7": "SONY_NEX-5N"}


def camera_ssf(model):
    """(81, 3) camera sensitivity and its provenance."""
    db = bridge.db(); name = CAMERA_MAP.get(str(model or "").strip())
    if name is None:
        key = str(model or "").replace(" ", "").upper()
        name = next((c for c in db.list_cameras() if c.split("_", 1)[-1].replace("-", "").upper() == key.replace("-", "")), None)
    if name is not None:
        C, _ = db.get_camera_sensitivity(name, use_pca_reconstruction=False)
        return C, f"measured {name} (Jiang et al. 2013, DISPE database)" + ("" if name.split("_", 1)[-1] == str(model) else f"; used for {model}: assumption")
    C, _ = db.get_camera_sensitivity("__mean__")  # PCA mean of 28 cameras
    return C, f"mean of the 28 measured cameras (no data for {model}): assumption"


def fit_light(ssf, light_rgb):
    """Scan light spectrum whose camera response has the measured R/G and B/G ratio: CIE D65 times a smooth tilt
    exp(a u + b u^2), u = (wavelength - 560) / 100 (`assumption`: shape; the two ratios are measured and met exactly)."""
    db = bridge.db(); wl = np.asarray(db.wavelengths, float); u = (wl - 560.0) / 100.0; base = db.reconstruct_scene_illuminant(6504.0, 0.0)
    t = np.log(np.asarray(light_rgb, float)); t = t - t[1]
    spec = lambda p: base * np.exp(p[0] * u + p[1] * u * u)

    def res(p):
        r = np.log(np.maximum(spec(p) @ ssf, 1e-12)); r = r - r[1]; return (r - t)[[0, 2]]
    s = least_squares(res, [0.0, 0.0], bounds=([-6, -6], [6, 6])); I = spec(s.x); I = I / I.mean()
    return I, dict(model="D65 x exp(a u + b u^2)", a=round(float(s.x[0]), 3), b=round(float(s.x[1]), 3), ratio_error_log=float(np.abs(s.fun).max()))


class Inverter:
    def __init__(self, film_id, ssf, light):
        prof = bridge.db().load_profile(film_id); self.film = film_id
        self.CD = np.asarray(prof.channel_density, float); self.base = np.asarray(prof.base_density, float)
        self.W = ssf * light[:, None]; self.x0 = (10.0 ** -self.base) @ self.W

    def forward(self, d):
        """Dye amounts (..., 3) -> D_cam (..., 3)."""
        T = 10.0 ** -(self.base + np.einsum("...k,lk->...l", d, self.CD)); return -np.log10(np.maximum(T @ self.W / self.x0, 1e-12))

    def _jac(self, d, e=1e-3):
        f0 = self.forward(d); J = np.empty(d.shape + (3,))
        for k in range(3):
            dd = d.copy(); dd[..., k] += e; J[..., :, k] = (self.forward(dd) - f0) / e
        return f0, J
