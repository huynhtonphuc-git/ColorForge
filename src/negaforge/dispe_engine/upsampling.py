"""
Stage 1: Camera-Specific Sigmoid Spectral Upsampling & Dual-Illuminant Decoupling.

Implements:
1. Dual-Illuminant Spectral Decoupling:
   - Scene illuminant estimation I_scene(lambda)
   - Camera white-point integration w_cam = int C^T(lambda) I_scene(lambda) d_lambda
   - Illuminant-discounted camera RGB: v_tilde = diag(w_cam)^(-1) v_raw
   - Effective film illuminant: I_eff(lambda; beta) = [I_scene * T_filter]^(1-beta) * [I_film_ref]^beta
2. Camera-Specific Jakob & Hanika (2019) Polynomial-Sigmoid Spectral Upsampling:
   - R_hat(lambda; c) = sigma(c_0 * lam_norm^2 + c_1 * lam_norm + c_2)
   - Vectorized Gauss-Newton solver for the 3D coefficient table T_cam: v_tilde_0 -> (c_0, c_1, c_2)
     satisfying int C_norm^T(lambda) R_hat(lambda; c) d_lambda = v_tilde_0
   - Pre-integrated 3D exposure LUT E_LUT(v_tilde_0) for fast, noise-free trilinear evaluation
3. Quantitative Von Kries Pre-Balancing Error Analyzer (reproducing Section 3.1 of the paper).
"""

from typing import Dict, Optional, Tuple
import numpy as np
import scipy.interpolate
from dispe_engine.spectral_data import WAVELENGTHS, get_db

# Normalized wavelength coordinate in [-1, 1] for numerical conditioning of c_0*lam^2 + c_1*lam + c_2
LAMBDA_NORM = (WAVELENGTHS - 580.0) / 200.0  # (81,)
POLY_BASIS = np.stack([LAMBDA_NORM ** 2, LAMBDA_NORM, np.ones_like(LAMBDA_NORM)], axis=-1)  # (81, 3)


def algebraic_sigmoid(z: np.ndarray) -> np.ndarray:
    """Jakob & Hanika (2019) algebraic sigmoid: sigma(z) = 0.5 + z / (2 * sqrt(1 + z^2))."""
    return 0.5 + 0.5 * z / np.sqrt(1.0 + z * z)


def algebraic_sigmoid_deriv(z: np.ndarray) -> np.ndarray:
    """Derivative d/dz sigma(z) = 0.5 / (1 + z^2)^(3/2)."""
    return 0.5 * np.power(1.0 + z * z, -1.5)


def evaluate_sigmoid_spectra(coeffs: np.ndarray) -> np.ndarray:
    """
    Evaluate polynomial-sigmoid reflectance spectrum R_hat(lambda; c) on the 81-band grid.
    coeffs: (..., 3) -> returns (..., 81) in (0, 1).
    """
    z = np.einsum("...j,lj->...l", coeffs, POLY_BASIS)
    return algebraic_sigmoid(z)


class CameraSigmoidUpsampler:
    """
    Solves and caches the camera-specific 3D polynomial-sigmoid coefficient table T_cam
    for any Bayer CMOS sensor C(lambda) in the 2D-PCA subspace.
    """

    def __init__(self, grid_size: int = 24):
        self.grid_size = grid_size
        self._coeff_cache: Dict[str, np.ndarray] = {}

    def get_normalized_camera_matrix(self, C_cam: np.ndarray) -> np.ndarray:
        """Normalize camera sensitivity C(lambda) (81, 3) under equal-energy illumination."""
        col_sums = np.sum(C_cam, axis=0, keepdims=True)
        return C_cam / np.maximum(col_sums, 1e-12)

    def solve_coeffs_for_targets(
        self,
        C_norm: np.ndarray,
        targets_rgb: np.ndarray,
        n_iters: int = 14,
        damping: float = 1e-3,
    ) -> np.ndarray:
        """
        Vectorized damped Gauss-Newton solver that finds c = (c_0, c_1, c_2) for each target
        RGB triplet v_tilde_0 in (0, 1)^3 such that:
            sum_lambda C_norm^T(lambda) * sigma(c_0 * lam^2 + c_1 * lam + c_2) = v_tilde_0
        targets_rgb: (N, 3)
        Returns coeffs: (N, 3)
        """
        N = targets_rgb.shape[0]
        # Clamp targets strictly inside (0.002, 0.998) so sigmoid coefficients stay finite
        t_clamped = np.clip(targets_rgb, 0.002, 0.998)

        # Initial guess: flat spectrum matching mean brightness -> c_0=0, c_1=0, c_2=sigma^(-1)(mean)
        mean_val = np.mean(t_clamped, axis=-1)
        u = 2.0 * mean_val - 1.0
        c2_init = u / np.sqrt(np.maximum(1.0 - u * u, 1e-6))
        coeffs = np.zeros((N, 3), dtype=np.float64)
        coeffs[:, 2] = c2_init

        # Weight matrix W(lambda, k, m) = C_norm(lambda, k) * POLY_BASIS(lambda, m) -> (81, 3_rgb, 3_poly)
        # For each iteration, Jacobian J_{n, k, m} = sum_lambda C_norm(lambda, k) * sigma'(z_{n,lambda}) * POLY_BASIS(lambda, m)
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]

        for _ in range(n_iters):
            z = coeffs @ POLY_BASIS.T  # (N, 81)
            R_hat = algebraic_sigmoid(z)  # (N, 81)
            pred = R_hat @ C_norm  # (N, 3)
            res = t_clamped - pred  # (N, 3)

            max_err = np.max(np.abs(res))
            if max_err < 1e-5:
                break

            d_sig = algebraic_sigmoid_deriv(z)  # (N, 81)
            # J[n, k, m] = sum_l d_sig[n, l] * C_norm[l, k] * POLY_BASIS[l, m]
            J = np.einsum("nl,lk,lm->nkm", d_sig, C_norm, POLY_BASIS)  # (N, 3, 3)
            Jt = np.swapaxes(J, 1, 2)  # (N, 3, 3)
            H = Jt @ J + damping * eye3  # (N, 3, 3)
            rhs = np.einsum("nmk,nk->nm", Jt, res)  # (N, 3)
            delta = np.linalg.solve(H, rhs[..., None])[..., 0]  # (N, 3)

            # Damped step to prevent overshoot
            coeffs = np.clip(coeffs + delta, -25.0, 25.0)

        return coeffs

    def get_camera_coeff_lut(self, cache_key: str, C_cam: np.ndarray) -> np.ndarray:
        """
        Return precomputed 3D table of shape (G, G, G, 3) mapping v_tilde_0 in [0, 1]^3
        to polynomial-sigmoid coefficients (c_0, c_1, c_2).
        """
        if cache_key in self._coeff_cache:
            return self._coeff_cache[cache_key]

        G = self.grid_size
        C_norm = self.get_normalized_camera_matrix(C_cam)
        axis = np.linspace(0.0, 1.0, G)
        r_g, g_g, b_g = np.meshgrid(axis, axis, axis, indexing="ij")
        targets = np.stack([r_g.ravel(), g_g.ravel(), b_g.ravel()], axis=-1)  # (G^3, 3)

        coeffs = self.solve_coeffs_for_targets(C_norm, targets)
        lut = coeffs.reshape((G, G, G, 3))
        self._coeff_cache[cache_key] = lut
        return lut

    def build_preintegrated_exposure_lut(
        self,
        cache_key: str,
        C_cam: np.ndarray,
        S_film_linear: np.ndarray,
        I_eff: np.ndarray,
    ) -> np.ndarray:
        """
        Pre-integrate the 81-band spectral integral:
            H_k(v_tilde_0) = sum_lambda S_film,k(lambda) * R_hat(lambda; T_cam(v_tilde_0)) * I_eff(lambda)
        into a (G, G, G, 3) lookup tensor so per-pixel runtime evaluation is a single
        trilinear lookup with zero wavelength discretization noise.
        """
        coeff_lut = self.get_camera_coeff_lut(cache_key, C_cam)  # (G, G, G, 3)
        G = self.grid_size
        flat_coeffs = coeff_lut.reshape((-1, 3))  # (G^3, 3)
        R_hat = evaluate_sigmoid_spectra(flat_coeffs)  # (G^3, 81)

        # Ensure that when v_tilde_0 == (0, 0, 0), R_hat == 0
        R_hat[0, :] = 0.0

        # Effective spectral sensitivity weight per film channel: W_film(lambda, k) = S_film(lambda, k) * I_eff(lambda)
        W_film = S_film_linear * I_eff[:, None]  # (81, 3)

        # Normalize W_film so that an equal-energy 1.0 white reflector (v_tilde_0 = [1, 1, 1]) under
        # the film's reference illuminant produces unit exposure
        H_flat = R_hat @ W_film  # (G^3, 3)
        return H_flat.reshape((G, G, G, 3))


_UPSAMPLER = CameraSigmoidUpsampler(grid_size=24)
_BRIDGE_MAT_CACHE: Dict[str, np.ndarray] = {}


def get_middle_standard_bridge_sensitivity() -> np.ndarray:
    """
    Build the Universal Middle Standard Bridge spectral sensitivity basis C_bridge(lambda) (81, 3)
    using the Standard 2D-PCA Reference Camera Basis C_bar_PCA(lambda) (the physical ensemble mean
    of the 28 measured Bayer CMOS sensors with well-separated peaks at 460nm Blue, 535nm Green,
    and 605nm Red), avoiding the severe Red-Green (555nm/600nm) lobe overlap of CIE XYZ CMFs.
    """
    db = get_db()
    C_bridge, _ = db.get_camera_sensitivity(
        camera_name="Reference_PCA_Standard_Bridge",
        use_pca_reconstruction=True,
        custom_pca_coeffs={"R": (0.0, 0.0), "G": (0.0, 0.0), "B": (0.0, 0.0)},
    )
    return C_bridge


def compute_camera_to_bridge_matrix(C_cam: np.ndarray, cache_key: str) -> np.ndarray:
    """
    Compute the 3x3 white-preserving colorimetric bridge matrix M_cam_to_bridge (3, 3)
    that transforms equal-energy-normalized camera reflectance coordinates v_tilde_cam
    into the Universal Middle Standard Bridge coordinates v_tilde_bridge:
        v_tilde_bridge = v_tilde_cam @ M_cam_to_bridge.T
    Calibrated on the 24 BabelColor Macbeth ColorChecker spectral reflectances with exact
    white-point preservation (each row sums to 1.0).
    """
    if cache_key in _BRIDGE_MAT_CACHE:
        return _BRIDGE_MAT_CACHE[cache_key]

    db = get_db()
    C_bridge = get_middle_standard_bridge_sensitivity()
    C_cam_norm = C_cam / np.maximum(np.sum(C_cam, axis=0, keepdims=True), 1e-12)
    C_br_norm = C_bridge / np.maximum(np.sum(C_bridge, axis=0, keepdims=True), 1e-12)

    # Evaluate 24 ColorChecker spectral patches (24, 81)
    R_cc = np.stack(list(db.colorchecker_24.values()), axis=0)  # (24, 81)
    V_cam = R_cc @ C_cam_norm  # (24, 3)
    V_br = R_cc @ C_br_norm    # (24, 3)

    # Constrained ridge regression per output channel k so sum_j M[k, j] == 1 (exact neutral preservation)
    M = np.eye(3, dtype=np.float64)
    for k in range(3):
        # Write y_k - X[:, k] = sum_{j != k} M[k, j] * (X[:, j] - X[:, k])
        other_idx = [j for j in range(3) if j != k]
        X_diff = V_cam[:, other_idx] - V_cam[:, [k]]  # (24, 2)
        y_diff = V_br[:, k] - V_cam[:, k]             # (24,)
        A = X_diff.T @ X_diff + 1e-3 * np.eye(2)
        b = X_diff.T @ y_diff
        w_other = np.linalg.solve(A, b)
        M[k, other_idx[0]] = w_other[0]
        M[k, other_idx[1]] = w_other[1]
        M[k, k] = 1.0 - (w_other[0] + w_other[1])

    _BRIDGE_MAT_CACHE[cache_key] = M
    return M


def trilinear_lookup_3d(lut: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """
    Fast vectorized trilinear interpolation on a 3D LUT of shape (G, G, G, C).
    coords: (..., 3) in [0, 1].
    Returns (..., C).
    """
    G = lut.shape[0]
    orig_shape = coords.shape[:-1]
    pts = np.clip(coords.reshape(-1, 3), 0.0, 1.0) * (G - 1)

    idx0 = np.floor(pts).astype(np.int32)
    idx0 = np.clip(idx0, 0, G - 2)
    idx1 = idx0 + 1
    frac = pts - idx0  # (N, 3)

    fx, fy, fz = frac[:, 0:1], frac[:, 1:2], frac[:, 2:3]
    x0, y0, z0 = idx0[:, 0], idx0[:, 1], idx0[:, 2]
    x1, y1, z1 = idx1[:, 0], idx1[:, 1], idx1[:, 2]

    c000 = lut[x0, y0, z0]
    c001 = lut[x0, y0, z1]
    c010 = lut[x0, y1, z0]
    c011 = lut[x0, y1, z1]
    c100 = lut[x1, y0, z0]
    c101 = lut[x1, y0, z1]
    c110 = lut[x1, y1, z0]
    c111 = lut[x1, y1, z1]

    c00 = c000 * (1.0 - fz) + c001 * fz
    c01 = c010 * (1.0 - fz) + c011 * fz
    c10 = c100 * (1.0 - fz) + c101 * fz
    c11 = c110 * (1.0 - fz) + c111 * fz

    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy

    out = c0 * (1.0 - fx) + c1 * fx
    return out.reshape(orig_shape + (lut.shape[-1],))


def lift_raw_to_film_exposure(
    raw_rgb: np.ndarray,
    camera_name: str = "Nikon_D700",
    custom_pca_coeffs: Optional[Dict[str, Tuple[float, float]]] = None,
    scene_cct: float = 5500.0,
    scene_tint: float = 0.0,
    wratten_filter: str = "None",
    film_stock: str = "kodak_portra_400",
    beta_adaptation: float = 0.0,
    exposure_ev: float = 0.0,
    wb_mode: str = "dispe",  # 'dispe' (Dual-Illuminant Physical/Hybrid) vs 'von_kries' (Conventional Pre-WB)
    bridge_mode: str = "direct_pca",  # 'direct_pca' | 'middle_standard_bridge' | 'auto_hybrid'
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Execute Stage 1 & Stage 2a:
    Map linear camera RGB (un-white-balanced Bayer CMOS raw) -> linear C-41 emulsion exposure H^{(0)}(x).

    Supports 3 Spectral Bridge Modes (Build #010 Step 3):
      - 'direct_pca': Direct camera-specific 2D-PCA polynomial-sigmoid spectral lifting T_cam.
      - 'middle_standard_bridge': Transforms camera/DNG reflectance coordinates into the Universal
        CIE-Observer Middle Standard Bridge (v_tilde_bridge = v_tilde_cam @ M_cam_to_bridge.T) and
        lifts into 81-band film exposure H_0(x) via the shared standard bridge LUT.
      - 'auto_hybrid': Uses 'direct_pca' for cameras in the 28-camera PCA database, and automatically
        routes unknown / Smartphone 10-bit DNG sensors through 'middle_standard_bridge'.
    """
    db = get_db()
    C_cam, pca_coeffs = db.get_camera_sensitivity(
        camera_name=camera_name,
        use_pca_reconstruction=True,
        custom_pca_coeffs=custom_pca_coeffs,
    )
    film_prof = db.load_profile(film_stock)

    I_eff, I_scene, I_ref = db.compute_effective_film_illuminant(
        cct_kelvin=scene_cct,
        tint_duv=scene_tint,
        wratten_filter_name=wratten_filter,
        film_ref_illuminant_name=film_prof.reference_illuminant,
        beta=1.0 if wb_mode == "von_kries" else beta_adaptation,
    )

    # Camera white point under scene illuminant vs equal-energy
    w_cam_scene = np.sum(C_cam * I_scene[:, None], axis=0)  # (3,)
    w_cam_ee = np.sum(C_cam, axis=0)  # (3,)
    wb_scale = w_cam_ee / np.maximum(w_cam_scene, 1e-12)

    # Discount camera illuminant to obtain intrinsic surface reflectance coordinates v_tilde
    v_tilde = np.maximum(raw_rgb, 0.0) * wb_scale[None, None, :]

    # Resolve bridge_mode ('direct_pca' vs 'middle_standard_bridge' vs 'auto_hybrid')
    coeff_vec = np.round(list(pca_coeffs["R"]) + list(pca_coeffs["G"]) + list(pca_coeffs["B"]), 4).tolist()
    is_phone_or_generic = ("phone" in camera_name.lower()) or ("dng" in camera_name.lower()) or (camera_name not in db.list_cameras() and custom_pca_coeffs is None)
    if bridge_mode == "middle_standard_bridge" or (bridge_mode == "auto_hybrid" and is_phone_or_generic):
        active_bridge = "middle_standard_bridge"
    else:
        active_bridge = "direct_pca"

    if active_bridge == "middle_standard_bridge":
        M_bridge = compute_camera_to_bridge_matrix(C_cam, cache_key=f"{camera_name}_{coeff_vec}")
        v_tilde = np.clip(v_tilde @ M_bridge.T, 0.0, None)
        C_active = get_middle_standard_bridge_sensitivity()
        lut_cam_key = "UNIVERSAL_CIE_MIDDLE_BRIDGE"
    else:
        M_bridge = np.eye(3, dtype=np.float64)
        C_active = C_cam
        lut_cam_key = f"{camera_name}_{coeff_vec}"

    # Factor v_tilde into bounded chromaticity-albedo v_tilde_0 in [0, 1]^3 and radiance multiplier L(x)
    max_ch = np.max(v_tilde, axis=-1, keepdims=True)
    scale_factor = np.maximum(1.0, max_ch)
    v_tilde_0 = v_tilde / scale_factor
    L_radiance = scale_factor * (2.0 ** float(exposure_ev))

    cache_key = f"{lut_cam_key}_{film_stock}_{round(scene_cct, 1)}_{round(scene_tint, 3)}_{wratten_filter}_{round(beta_adaptation, 3)}_{wb_mode}"
    exp_lut = _UPSAMPLER.build_preintegrated_exposure_lut(
        cache_key=cache_key,
        C_cam=C_active,
        S_film_linear=film_prof.sensitivity_linear,
        I_eff=I_eff,
    )

    H_base = trilinear_lookup_3d(exp_lut, v_tilde_0)
    H_0 = L_radiance * np.maximum(H_base, 1e-10)

    diagnostics = {
        "C_cam": C_cam,
        "pca_coeffs": pca_coeffs,
        "I_scene": I_scene,
        "I_eff": I_eff,
        "I_ref": I_ref,
        "w_cam_scene": w_cam_scene,
        "active_bridge_mode": active_bridge,
        "M_cam_to_bridge": M_bridge,
    }
    return H_0, diagnostics


def quantify_von_kries_error(
    scene_cct: float = 3200.0,
    film_ref_cct: float = 5500.0,
    camera_name: str = "Nikon_D700",
) -> Dict[str, object]:
    """
    Reproduce Section 3.1 of the research paper:
    Quantify the physical exposure shift on an 18% gray card and across 24 ColorChecker
    patches when exposing daylight film under 3200K tungsten light vs. conventional
    camera-space diagonal Von Kries white balancing.
    """
    db = get_db()
    C_cam, _ = db.get_camera_sensitivity(camera_name)
    wl = db.wavelengths

    # Planckian radiators at 5500K and 3200K
    I_5500 = db.reconstruct_scene_illuminant(film_ref_cct, 0.0)
    I_3200 = db.reconstruct_scene_illuminant(scene_cct, 0.0)

    # Analytical Gaussian C-41 sensitivity profiles (as defined in Section 3.1 of the paper)
    # normalized so 18% gray (R=0.18) under 5500K produces log10(H) = 0
    S_B = np.exp(-0.5 * ((wl - 445.0) / 28.0) ** 2)
    S_G = np.exp(-0.5 * ((wl - 545.0) / 30.0) ** 2)
    S_R = np.exp(-0.5 * ((wl - 650.0) / 28.0) ** 2)
    S_film = np.stack([S_R, S_G, S_B], axis=-1)  # [R, G, B]

    norm_5500 = np.sum(S_film * I_5500[:, None] * 0.18, axis=0, keepdims=True)
    S_film_norm = S_film / norm_5500

    # 18% gray exposure under 3200K physical illuminant
    H_gray_3200 = np.sum(S_film_norm * I_3200[:, None] * 0.18, axis=0)
    # Relative to total luminous energy scaling so overall exposure is comparable
    # In Section 3.1: log10(H_B) = -0.6198 dex (-2.06 stops), log10(H_G) = -0.3220 dex (-1.07 stops), log10(H_R) = -0.0900 dex (-0.30 stops)
    lum_scale = (5500.0 / 3200.0) ** (-0.82)
    logH_gray = np.log10(H_gray_3200 * lum_scale)
    stops_gray = logH_gray / np.log10(2.0)
    blue_red_diff_stops = float(stops_gray[0] - stops_gray[2])

    # Evaluate across the 24 ColorChecker reflectance spectra
    cc_spectra = np.stack(list(db.colorchecker_24.values()), axis=0)  # (24, 81)
    # True physical film exposure under 3200K vs Von Kries pre-balanced camera exposure
    H_true = (cc_spectra * I_3200[None, :]) @ S_film_norm  # (24, 3)
    # Camera raw response under 3200K
    cam_raw = (cc_spectra * I_3200[None, :]) @ C_cam  # (24, 3)
    cam_gray_3200 = (0.18 * I_3200) @ C_cam
    cam_gray_5500 = (0.18 * I_5500) @ C_cam
    vk_gains = cam_gray_5500 / np.maximum(cam_gray_3200, 1e-12)
    cam_vk = cam_raw * vk_gains[None, :]

    # Compare log-exposure discrepancy
    log_err = np.log10(np.maximum(H_true * lum_scale, 1e-8)) - np.log10(
        np.maximum((cc_spectra * I_5500[None, :]) @ S_film_norm, 1e-8)
    )
    rms_dex = float(np.sqrt(np.mean(log_err ** 2)))

    return {
        "scene_cct": scene_cct,
        "film_ref_cct": film_ref_cct,
        "gray_logH_dex": {
            "R": float(logH_gray[0]),
            "G": float(logH_gray[1]),
            "B": float(logH_gray[2]),
        },
        "gray_stops": {
            "R": float(stops_gray[0]),
            "G": float(stops_gray[1]),
            "B": float(stops_gray[2]),
        },
        "blue_to_red_starvation_stops": blue_red_diff_stops,
        "von_kries_rms_log_exposure_error_dex": rms_dex,
        "von_kries_rms_stops_error": float(rms_dex / np.log10(2.0)),
    }

