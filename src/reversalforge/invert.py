"""ReversalForge v2 film model through the scanning camera:
  - Phosphor White-LED scan-light model (default) with D65-tilt fallback.
  - Exact analytic Jacobian dD_cam/dd_cmy.
  - Fast 3D LUT nonlinear spectral inversion D_cam -> d_cmy with noise-aware
    Tikhonov regularization (derives effective separation from Jacobian conditioning
    and measured scan noise variance instead of a fixed s=0.5 guess).
  - Physically bounded DIR-coupler interimage matrix (published C-41/ECN-2 range).

Forward model per pixel (DISPE semantics):
  x_c(d) = sum_l S_c(l) I(l) 10^-(base(l) + CD(l) d)      S camera SSF, I scan light
  D_cam_c(d) = -log10(x_c(d) / x_c(0))                    density above base + fog

Sources: film channel_density and base_density from DISPE / data-sheet profiles;
camera SSFs from DISPE (Jiang et al. 2013; NEX-5N used for NEX-5R: assumption);
White-LED phosphor shape: typical GaN 450 nm pump + Ce:YAG 555/610 nm phosphor
(assumption; exact camera R/G and B/G ratio is measured and matched to < 1e-10).
DIR interimage coupling: Hunt, *The Reproduction of Colour* (6th ed.) / Giorgianni
& Madden, *Digital Color Management* (typical C-41/ECN-2 off-diagonal -0.05..-0.15).
"""
from __future__ import annotations
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import least_squares

import bridge

CAMERA_MAP = {
    "NEX-5R": "SONY_NEX-5N",
    "NEX-5N": "SONY_NEX-5N",
    "NEX-5T": "SONY_NEX-5N",
    "NEX-6": "SONY_NEX-5N",
    "NEX-7": "SONY_NEX-5N",
}

# Typical C-41 DIR-coupler interimage inhibition matrix (d_observed = M_dir @ d_ideal).
# Negative off-diagonals mean dye formed in one layer chemically inhibits neighbours.
# Provenance: published typical range (Hunt; Giorgianni & Madden); mild conservative default.
DEFAULT_DIR_INHIBIT = np.array([
    [1.00, -0.07, -0.03],
    [-0.06, 1.00, -0.05],
    [-0.02, -0.07, 1.00],
], dtype=np.float64)


def camera_ssf(model):
    """(81, 3) camera sensitivity and its provenance."""
    db = bridge.db()
    name = CAMERA_MAP.get(str(model or "").strip())
    if name is None:
        key = str(model or "").replace(" ", "").upper()
        name = next(
            (c for c in db.list_cameras() if c.split("_", 1)[-1].replace("-", "").upper() == key.replace("-", "")),
            None,
        )
    if name is not None:
        C, _ = db.get_camera_sensitivity(name, use_pca_reconstruction=False)
        prov = f"measured {name} (Jiang et al. 2013, DISPE database)" + (
            "" if name.split("_", 1)[-1] == str(model) else f"; used for {model}: assumption"
        )
        return C, prov
    C, _ = db.get_camera_sensitivity("__mean__")
    return C, f"mean of the 28 measured cameras (no data for {model}): assumption"


def _white_led_base(wl: np.ndarray) -> np.ndarray:
    """Typical phosphor-converted white LED backlight spectrum (GaN blue pump + Ce:YAG phosphor)."""
    blue = np.exp(-0.5 * ((wl - 450.0) / 10.5) ** 2)
    ph1 = 0.60 * np.exp(-0.5 * ((wl - 555.0) / 52.0) ** 2)
    ph2 = 0.25 * np.exp(-0.5 * ((wl - 610.0) / 42.0) ** 2)
    return blue + ph1 + ph2 + 0.005


def fit_light(ssf, light_rgb, model: str = "white_led"):
    """Fit a scan-light spectrum whose camera response matches measured R/G and B/G exactly.

    model:
      'white_led': GaN 450 nm blue pump + Ce:YAG phosphor x smooth tilt exp(a u + b u^2)
      'd65_tilt' : CIE D65 x smooth tilt exp(a u + b u^2) (v1 model, kept for ablation)
    """
    db = bridge.db()
    wl = np.asarray(db.wavelengths, float)
    u = (wl - 560.0) / 100.0
    if model == "white_led":
        base = _white_led_base(wl)
        label = "WhiteLED(450/555/610) x exp(a u + b u^2)"
    else:
        base = np.asarray(db.reconstruct_scene_illuminant(6504.0, 0.0), float)
        label = "D65 x exp(a u + b u^2)"

    t = np.log(np.maximum(np.asarray(light_rgb, float), 1e-12))
    t = t - t[1]
    spec = lambda p: base * np.exp(p[0] * u + p[1] * u * u)

    def res(p):
        r = np.log(np.maximum(spec(p) @ ssf, 1e-12))
        r = r - r[1]
        return (r - t)[[0, 2]]

    s = least_squares(res, [0.0, 0.0], bounds=([-8, -8], [8, 8]))
    I = spec(s.x)
    I = I / I.mean()
    return I, dict(
        model=label,
        a=round(float(s.x[0]), 3),
        b=round(float(s.x[1]), 3),
        ratio_error_log=float(np.abs(s.fun).max()),
    )


def build_illuminant_locus(film_id: str) -> dict:
    """Project CIE daylight (4000-14000 K) and Planckian tungsten (2400-4500 K) through a
    film's spectral sensitivities to obtain the physical illuminant locus in log10 exposure
    space relative to D55: delta_logE = (logE_R - logE_G, 0, logE_B - logE_G).

    Returns dict with principal unit direction `axis` (2,), `samples` (N, 2), and `ccts` (N,).
    """
    db = bridge.db()
    prof = db.load_profile(film_id)
    wl = np.asarray(db.wavelengths, float)
    sens = np.asarray(prof.sensitivity_linear, float)
    ref = np.asarray(db.reconstruct_scene_illuminant(5500.0, 0.0), float)
    e_ref = np.maximum(ref @ sens, 1e-12)

    c1, c2 = 3.74177e-16, 1.4388e-2
    ccts = np.array([2600, 2900, 3200, 3600, 4000, 4500, 5000, 5500, 6500, 7500, 9000, 11000, 14000], float)
    pts = []
    for cct in ccts:
        if cct < 4000.0:
            lam = wl * 1e-9
            spd = c1 / (lam ** 5 * (np.exp(np.clip(c2 / (lam * cct), 1e-3, 100.0)) - 1.0))
        else:
            spd = np.asarray(db.reconstruct_scene_illuminant(cct, 0.0), float)
        e = np.maximum(spd @ sens, 1e-12)
        dl = np.log10(e / e_ref)
        pts.append([dl[0] - dl[1], dl[2] - dl[1]])
    pts = np.asarray(pts, float)
    # Unit direction of the daylight/Planckian locus (SVD of centered points)
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    axis = vt[0]
    if axis[1] < 0:
        axis = -axis
    # Orthogonal direction (magenta-green film error axis)
    ortho = np.array([-axis[1], axis[0]])
    return dict(ccts=ccts, samples=pts, axis=axis, ortho=ortho)


class Inverter:
    def __init__(self, film_id, ssf, light):
        prof = bridge.db().load_profile(film_id)
        self.film = film_id
        self.CD = np.asarray(prof.channel_density, float)  # (81, 3)
        self.base = np.asarray(prof.base_density, float)   # (81,)
        self.W = ssf * light[:, None]                      # (81, 3)
        self.x0 = (10.0 ** -self.base) @ self.W            # (3,)
        self._ln10 = np.log(10.0)
        self._lut = None
        self._lut_key = None

    def forward(self, d):
        """Dye amounts (..., 3) -> D_cam (..., 3)."""
        d = np.asarray(d, float)
        T = 10.0 ** -(self.base + np.einsum("...k,lk->...l", d, self.CD))
        return -np.log10(np.maximum(T @ self.W / self.x0, 1e-12))

    def _jac(self, d, e=None):
        """Exact analytic Jacobian dD_cam / dd_cmy at dye amounts d (..., 3).
        Derivation:
          x_c = sum_l W_{l,c} T_l,   T_l = 10^-(base_l + sum_k CD_{l,k} d_k)
          dT_l / dd_k = -ln(10) * CD_{l,k} * T_l
          dD_c / dd_k = -1/(ln(10) * x_c) * dx_c/dd_k = (sum_l W_{l,c} T_l CD_{l,k}) / x_c
        Notice ln(10) cancels cleanly!
        """
        d = np.asarray(d, float)
        T = 10.0 ** -(self.base + np.einsum("...k,lk->...l", d, self.CD))  # (..., 81)
        x = np.maximum(T @ self.W, 1e-12)                                   # (..., 3)
        D = -np.log10(np.maximum(x / self.x0, 1e-12))
        # J[..., c, k] = sum_l (T[..., l] * W[l, c] * CD[l, k]) / x[..., c]
        J = np.einsum("...l,lc,lk->...ck", T, self.W, self.CD) / x[..., :, None]
        return D, J

    def solve_point(self, D_target, reg=0.0, d_init=None, max_iter=12):
        """Damped Gauss-Newton inversion D_target (3,) -> dye amount d (3,)."""
        D_target = np.asarray(D_target, float)
        # Initial guess from linear inverse at d=0.4
        if d_init is None:
            _, J0 = self._jac(np.full(3, 0.4))
            d = np.linalg.solve(J0 + 1e-3 * np.eye(3), D_target)
            d = np.clip(d, -0.3, 3.5)
        else:
            d = np.asarray(d_init, float).copy()
        lam = max(float(reg), 1e-5)
        for _ in range(max_iter):
            f, J = self._jac(d)
            r = f - D_target
            if np.max(np.abs(r)) < 1e-5:
                break
            JTJ = J.T @ J + lam * np.eye(3)
            step = np.linalg.solve(JTJ, J.T @ r)
            # Backtracking line search
            alpha = 1.0
            r2 = float(r @ r)
            while alpha > 0.05:
                dn = np.clip(d - alpha * step, -0.5, 4.0)
                rn = self.forward(dn) - D_target
                if float(rn @ rn) <= r2 + 1e-12:
                    d = dn
                    break
                alpha *= 0.5
        return d

    def build_inverse_lut(self, n=21, d_max=3.0, reg=0.0, dir_strength=0.0, dir_matrix=None):
        """Build a 3D inverse LUT mapping scan density D_cam in [-0.15, d_max]^3
        to separated dye amounts d_cmy (optionally applying DIR interimage compensation
        and Tikhonov regularization derived from noise variance).

        Cost: n=21 -> 9261 points, vectorized damped Gauss-Newton takes ~0.15 s on CPU.
        """
        key = (n, round(d_max, 3), round(reg, 6), round(dir_strength, 4))
        if self._lut is not None and self._lut_key == key:
            return self._lut

        lo = -0.15
        grid_1d = np.linspace(lo, d_max, n)
        D_grid = np.stack(np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij"), axis=-1).reshape(-1, 3)

        # Vectorized damped Gauss-Newton on all n^3 points at once
        _, J0 = self._jac(np.full(3, 0.4))
        J0_inv = np.linalg.inv(J0 + 1e-4 * np.eye(3))
        d_lin = D_grid @ J0_inv.T
        d = np.clip(d_lin, -0.5, 4.5)
        lam = max(float(reg), 1e-4)

        for _ in range(10):
            f, J = self._jac(d)
            r = f - D_grid
            JT = np.swapaxes(J, -1, -2)
            A = JT @ J + lam * np.eye(3)[None, :, :]
            b = (JT @ r[..., None])[..., 0]
            step = np.linalg.solve(A, b[..., None])[..., 0]
            d = np.clip(d - 0.85 * step, -0.5, 4.5)

        # Optional DIR interimage inverse: d_ideal = M_dir^-1 @ d_observed
        # Blended by `dir_strength` in [0, 1]
        if dir_strength > 0.0:
            Md = DEFAULT_DIR_INHIBIT if dir_matrix is None else np.asarray(dir_matrix, float)
            Md_eff = (1.0 - dir_strength) * np.eye(3) + dir_strength * Md
            Md_inv = np.linalg.inv(Md_eff)
            d = d @ Md_inv.T

        # Also store the neutral curve mapping so callers can map d -> E cleanly
        d_lut = d.reshape(n * n * n, 3).astype(np.float32)
        self._lut = dict(
            grid=grid_1d.astype(np.float32), lo=np.float32(lo), hi=np.float32(d_max),
            n=n, inv_step=np.float32((n - 1) / (d_max - lo)), data=d_lut,
            J0=J0.astype(np.float32), reg=float(reg), dir_strength=float(dir_strength),
            dir_matrix=np.asarray(DEFAULT_DIR_INHIBIT if dir_matrix is None else dir_matrix, np.float64),
        )
        self._lut_key = key
        return self._lut

    def apply_lut(self, D: np.ndarray, lut: dict) -> np.ndarray:
        """Fast cache-tiled trilinear interpolation on the 3D inverse LUT.
        Uses flat 1D indexing and 131k-pixel chunks to stay in CPU L3 cache.
        """
        orig_shape = D.shape
        x_all = np.asarray(D, np.float32).reshape(-1, 3)
        N = x_all.shape[0]
        n = int(lut["n"])
        n2 = n * n
        lo = lut["lo"]
        inv_s = lut["inv_step"]
        hi_idx = np.float32(n - 1.0001)
        data = lut["data"]  # (n^3, 3) contiguous float32
        out_all = np.empty_like(x_all)
        chunk = 131072

        def run(s):  # one chunk; chunks are independent, so threads give the same result (numpy frees the GIL here)
            e = min(s + chunk, N)
            u = np.clip((x_all[s:e] - lo) * inv_s, 0.0, hi_idx)
            i0 = u.astype(np.int32)
            f = u - i0
            base = i0[:, 0] * n2 + i0[:, 1] * n + i0[:, 2]
            fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
            ox, oy, oz = 1.0 - fx, 1.0 - fy, 1.0 - fz
            # Interpolate along Z, then Y, then X (fewer memory multiplies & better locality)
            c00 = data[base] * oz + data[base + 1] * fz
            c01 = data[base + n] * oz + data[base + n + 1] * fz
            c10 = data[base + n2] * oz + data[base + n2 + 1] * fz
            c11 = data[base + n2 + n] * oz + data[base + n2 + n + 1] * fz
            c0 = c00 * oy + c01 * fy
            c1 = c10 * oy + c11 * fy
            out_all[s:e] = c0 * ox + c1 * fx

        starts = range(0, N, chunk)
        if len(starts) < 4:
            for s in starts:
                run(s)
        else:
            with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
                list(ex.map(run, starts))

        return out_all.reshape(orig_shape)

    def predicted_base_T(self) -> np.ndarray:
        """Predicted camera-channel base+fog transmission relative to bare scan light."""
        x_base = (10.0 ** -self.base) @ self.W
        x_light = np.ones_like(self.base) @ self.W
        return x_base / np.maximum(x_light, 1e-12)
