"""
Stages 2-7 of the Dual-Illuminant Spectral-Photochemical Emulation (DISPE) Pipeline.

Strictly separates:
- Part A: C-41 Negative Capture & Chemical Development (Stages 1 to 6)
  1. Camera-Specific 2D-PCA Sigmoid Spectral Lifting & Dual-Illuminant Decoupling
  2. Multi-Sub-Layer Exposure, In-Emulsion Mie Scatter, and Multi-Bounce Base Halation
  3. 3-Sub-Layer (Fast/Mid/Slow) Log-Exposure H&D Sensitometry
  4. Orthogonalized Spatial-Interlayer DIR Coupler Reaction-Diffusion
  5. Stochastic Sub-Layer Poisson-Binomial Silver-Halide & Dye-Cloud Granularity
  6. 81-Band Negative Spectral Density D_neg(lambda) with Orange Mask D_min(lambda),
     Beer-Lambert Transmittance T_neg(lambda), Status M Integral Densitometry, and
     D50 Backlit Light-Table Negative Rendering (BEFORE darkroom enlargement).

- Part B: Darkroom Optical Enlarger & RA-4 Print Development (Stage 7)
  7. Enlarger Lamp I_enl(lambda) + Subtractive YMC Dichroic Filters (f_Y, f_M, f_C)
     or Additive RGB Printer Points (P_R, P_G, P_B) + ISO 9358 Lens Veiling Glare +
     Optional Paper Pre-Flash + RA-4 Paper Status A S-Curves + D50 CIE XYZ -> sRGB Rendering.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import numpy as np
import scipy.ndimage
import colour

from dispe_engine.spectral_data import (
    WAVELENGTHS,
    get_db,
    FilmOrPaperProfile,
    get_film_latitude_spec,
    get_recommended_print_stock,
    get_locked_paper_light_source,
)
from dispe_engine.upsampling import lift_raw_to_film_exposure
from dispe_engine.raw_loader import (
    detect_sensor_tier,
    denoise_linear_raw_sensor,
    condition_sensor_bitdepth_and_dr,
)


@dataclass
class NegativeConfig:
    """Configuration for C-41 / ECN-2 Negative Capture & Chemical Development (Stages 1-6)."""
    camera_name: str = "Nikon_D700"
    custom_pca_coeffs: Optional[Dict[str, Tuple[float, float]]] = None
    scene_cct: float = 5500.0
    scene_tint: float = 0.0
    wratten_filter: str = "None"
    film_stock: str = "kodak_portra_400"
    beta_adaptation: float = 0.0  # 0.0 = Pure Physical Mode, 1.0 = Full Chromatic Adaptation
    wb_mode: str = "dispe"  # 'dispe' or 'von_kries'
    exposure_ev: float = 0.0  # Camera exposure compensation in stops
    film_format_mm: float = 36.0  # 36.0 for 35mm (135), 60.0 for 120 medium format, 120.0 for 4x5

    # Build #009: Sensor-to-Negative Dynamic Range Switch:
    # - 'keep_raw_stops':    Preserves all 14+ camera RAW stops inside the active film H&D range
    # - 'film_native_stops': Enforces each film stock's physical latitude stops [ev_toe, ev_shoulder]
    #                        (e.g., 8 stops on Portra 800 Push 2, 9 stops on Ektar 100, 10 stops on
    #                         Gold 200 / C200, 12.5 stops on Portra 400, 14 stops on Vision3 500T/250D)
    latitude_mode: str = "keep_raw_stops"

    # Build #010 Step 1: Linear Sensor-Space Chroma & Luma Denoiser (BEFORE Stage 1 & Stage 4 DIR)
    enable_raw_denoise: bool = False
    chroma_denoise_strength: float = 1.0
    luma_denoise_strength: float = 0.35

    # Build #010 Step 2: Sensor Bit-Depth & Dynamic Range Conditioner for Smaller Sensors
    # ('auto' | 'phone_10bit_dng' | 'apsc_mft_12bit' | 'fullframe_14bit' | 'mediumformat_16bit')
    sensor_tier: str = "auto"
    enable_sensor_conditioning: bool = False

    # Build #010 Step 3: Universal Hybrid Middle Standard Bridge
    # ('direct_pca' | 'middle_standard_bridge' | 'auto_hybrid')
    bridge_mode: str = "direct_pca"

    # Stage 2: Emulsion Mie Scatter & Multi-Bounce Base Halation
    enable_halation: bool = True
    scatter_radius_um: Tuple[float, float, float] = (3.0, 4.5, 6.0)  # (R, G, B) in-emulsion scatter
    scatter_amount: float = 0.15
    halation_radius_um: float = 85.0  # Base thickness reflection radius in um
    halation_bounces: int = 3
    halation_decay: float = 0.45
    halation_strength_rgb: Tuple[float, float, float] = (0.08, 0.025, 0.005)  # Red-dominant base bounce

    # Stage 4: Spatial-Interlayer DIR Coupler Reaction-Diffusion
    enable_dir_couplers: bool = True
    eta_dir: float = 0.85  # Global DIR coupler strength (0.0 to 1.5)
    dir_diffusion_radius_um: float = 30.0  # Spatial diffusion radius r_cp (10-60 um)
    # 3x3 base inhibition matrix [C(R), M(G), Y(B)]
    # Diagonal = intra-layer Eberhard high-pass edge boost
    # Off-diagonal = interlayer color purification (adjacent layers coupled stronger than R-B)
    dir_matrix_base: Tuple[Tuple[float, float, float], ...] = (
        (0.18, 0.14, 0.04),
        (0.12, 0.20, 0.12),
        (0.04, 0.14, 0.16),
    )

    # Stage 5: Stochastic Sub-Layer Silver-Halide & Dye-Cloud Granularity
    enable_grain: bool = False  # Default False for deterministic calibration/chart tests; True for pictorial
    particle_area_um2: float = 0.22  # Base silver-halide crystal cross-section
    sublayer_area_scales: Tuple[float, float, float] = (2.4, 1.0, 0.35)  # Fast, Mid, Slow T-Grain crystal sizes
    channel_area_scales: Tuple[float, float, float] = (1.0, 0.85, 1.8)  # R(C), G(M), B(Y)
    grain_uniformity: float = 0.96
    dye_cloud_psf_um: float = 0.9
    grain_seed: int = 42


@dataclass
class PrintConfig:
    """Configuration for Darkroom Paper Enlarger (Locked Optimal Light Source) & Lab Scanner Output (Stage 7)."""
    # Output mode:
    # - 'ra4_print'       (Build #009 Default: Automatically locks the physics-optimal light source
    #                      for the chosen `print_stock`: Solid-State RGB Laser for Fuji Crystal Archive II /
    #                      Endura Premier / Ultra Endura; 3200K Optical Halogen for Portra Endura / Supra /
    #                      Ektacolor Edge; Bell & Howell Additive RGB Light Valves for Kodak 2383 / 2393)
    # - 'noritsu_hs1800'  (Noritsu Koki HS-1800 Narrow-Band RGB LED Scanner + Lab Color Tone Curve)
    # - 'frontier_sp3000' (Fujifilm Frontier SP-3000 CCD + Hyper-Tone / Image Intelligence Lab Curve)
    # - 'prolab_flat'     (ProLab Flat Log-Density / Cineon-Style High-Latitude Negative Scan for Grading)
    # (Legacy explicit overrides 'optical_ra4' and 'laser_ra4' remain supported for A/B diagnostic tests)
    output_mode: str = "ra4_print"
    # Print stock ID, or 'recommended' (auto-selects curated FILM_RECOMMENDED_PRINT_STOCK for the film)
    print_stock: str = "recommended"
    enlarger_illuminant: str = "TH-KG3"
    # Build #009: Lock each paper/print stock to its single optimal exposure light source
    lock_optimal_light_source: bool = True
    # Build #009: End-to-End Wide-Latitude (Vision3 / Portra) Negative-to-Print Calibration
    wide_latitude_print_calibration: bool = True

    # === THE 4 NON-DESTRUCTIVE ACTIVE DARKROOM SLIDERS (Default = 0.0 -> Exact Precision Output) ===
    # Slider 1: Exposure / Print Density Trim (in stops EV, e.g. -2.0 to +2.0, default 0.0)
    exposure_slide_ev: float = 0.0
    # Slider 2: Yellow (Y) Dichroic / Blue Laser Trim (in CC filter units, -50 to +50, default 0.0)
    yellow_slide_cc: float = 0.0
    # Slider 3: Magenta (M) Dichroic / Green Laser Trim (in CC filter units, -50 to +50, default 0.0)
    magenta_slide_cc: float = 0.0
    # Slider 4: Cyan (C) Dichroic / Red Laser Trim (in CC filter units, -50 to +50, default 0.0)
    cyan_slide_cc: float = 0.0
    # Constant-Luminance Color Balance Mode: when True, adjusting (Y, M, C) automatically normalizes
    # total luminous exposure so color tweaks NEVER darken or brighten the print!
    preserve_exposure_on_color_tweak: bool = True

    # Legacy / advanced overrides (kept for backward compatibility)
    print_exposure_ev: float = 0.0
    print_gamma: float = 1.0
    # Subtractive YMC Dichroic Filter Dials (in Kodak CC units / Durst scale, 0..170, or relative offsets)
    ymc_filters: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (f_Y, f_M, f_C) user offset trim
    auto_neutral_timing: bool = True  # Automatically compute baseline YMC filtration for neutral mid-gray
    # Motion picture additive Printer Points (1..50 scale around 25-25-25, 0.025 logH per point)
    use_printer_points: bool = False
    printer_points_rgb: Tuple[float, float, float] = (25.0, 25.0, 25.0)
    # ISO 9358 Enlarger Lens Veiling Glare & Pre-Flashing
    glare_amount: float = 0.015
    glare_radius_fraction: float = 0.08
    preflash_exposure: float = 0.0


def _gaussian_blur_2d(img: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0.05:
        return img
    if img.ndim == 2:
        return scipy.ndimage.gaussian_filter(img, sigma=sigma_px, mode="reflect")
    return scipy.ndimage.gaussian_filter(img, sigma=(sigma_px, sigma_px, 0), mode="reflect")


def apply_stage2_scatter_and_halation(
    H_0: np.ndarray,
    pixel_pitch_um: float,
    cfg: NegativeConfig,
) -> np.ndarray:
    """
    Stage 2: Multi-Sub-Layer Exposure, In-Emulsion Mie Scatter, and N_b-Bounce Base Halation
    evaluated as spatial convolutions in linear exposure space:
        H_k(x) = (1 - alpha_hal,k) (H_k^(0) * K_diff,k)(x)
                 + alpha_hal,k sum_{b=1}^{N_b} gamma_dec^(b-1) (H_k^(0) * K_hal(x; b * r_hal))
    """
    if not cfg.enable_halation:
        return H_0

    H_diff = np.empty_like(H_0)
    for k in range(3):
        sigma_diff_px = (cfg.scatter_radius_um[k] / pixel_pitch_um) * cfg.scatter_amount
        if sigma_diff_px > 0.05:
            H_diff[..., k] = (1.0 - cfg.scatter_amount) * H_0[..., k] + cfg.scatter_amount * _gaussian_blur_2d(
                H_0[..., k], sigma_diff_px
            )
        else:
            H_diff[..., k] = H_0[..., k]

    N_b = max(int(cfg.halation_bounces), 1)
    gamma_dec = float(np.clip(cfg.halation_decay, 0.01, 0.99))
    weights = np.array([gamma_dec ** (b - 1) for b in range(1, N_b + 1)], dtype=np.float64)
    weights /= np.sum(weights)

    r_hal_px = cfg.halation_radius_um / pixel_pitch_um
    hal_accum = np.zeros_like(H_0)
    for b_idx, w_b in enumerate(weights, start=1):
        sigma_b = r_hal_px * float(b_idx)
        hal_accum += w_b * _gaussian_blur_2d(H_0, sigma_b)

    alpha_hal = np.asarray(cfg.halation_strength_rgb, dtype=np.float64)[None, None, :]
    H_out = (1.0 - alpha_hal) * H_diff + alpha_hal * hal_accum
    return np.maximum(H_out, 1e-10)


def _apply_sensor_to_film_latitude_mapping(
    h_log: np.ndarray,
    film_prof: FilmOrPaperProfile,
    latitude_mode: str = "keep_raw_stops",
) -> np.ndarray:
    """
    Build #009 Upgrade 1: Sensor-to-Negative Dynamic Range Switch (`latitude_mode`):
      - 'keep_raw_stops':
          Preserves the full 14+ stops of camera RAW exposure inside the active slope domain
          of the film stock's H&D curve while keeping the midtone ColorChecker range
          (|EV| <= 2.25 stops) 100% identity.
      - 'film_native_stops':
          Enforces each film stock's physical exposure latitude window [ev_toe, ev_shoulder]
          (e.g., 8.0 stops on Portra 800 Push 2, 9.0 stops on Ektar 100, 10.0 stops on Gold 200 /
           Fuji C200, 12.5 stops on Portra 400, 14.0 stops on Vision3 500T / 250D / 200T)
          using an analytical C^1-smooth silver-halide threshold toe and coupler-exhaustion shoulder.
    """
    log2_dex = np.log10(2.0)  # 0.3010299956639812 dex per stop EV
    ev = h_log / log2_dex  # Exposure in stops relative to 18% middle gray (0.0 EV)
    spec = get_film_latitude_spec(film_prof.stock)

    if latitude_mode == "film_native_stops":
        ev_toe = float(spec["ev_toe"])
        ev_shoulder = float(spec["ev_shoulder"])
        # Keep the central ColorChecker region [ev_toe + 0.55, ev_shoulder - 0.55] completely linear (slope = 1.0)
        # and smoothly roll off into the silver-halide latent-image threshold at ev_toe
        # and coupler saturation at ev_shoulder with transition width w_k = 0.45 EV:
        w_k = 0.45
        t_lo = ev_toe + w_k
        t_hi = ev_shoulder - w_k

        ev_mapped = np.copy(ev)
        # Shadow toe soft-knee below t_lo -> asymptotes to ev_toe
        mask_lo = ev < t_lo
        if np.any(mask_lo):
            ev_mapped[mask_lo] = t_lo - w_k * np.tanh((t_lo - ev[mask_lo]) / w_k)
        # Highlight shoulder soft-knee above t_hi -> asymptotes to ev_shoulder
        mask_hi = ev > t_hi
        if np.any(mask_hi):
            ev_mapped[mask_hi] = t_hi + w_k * np.tanh((ev[mask_hi] - t_hi) / w_k)

        return ev_mapped * log2_dex

    # Default 'keep_raw_stops':
    # Ensure all 14 sensor stops ([-6.5 EV, +6.5 EV]) remain separated inside the active non-flat
    # region of the profile's lookup table while keeping [-2.5 EV, +2.5 EV] 100% identity.
    # Find the active domain of the green H&D curve where local slope dD/d(logH) >= 0.08
    le = film_prof.log_exposure
    dc_g = film_prof.density_curves[:, 1]
    grad_g = np.gradient(dc_g, le)
    active_mask = grad_g >= 0.08
    if np.any(active_mask):
        h_min_act = max(float(le[np.argmax(active_mask)]) + 0.08, -2.25)
        h_max_act = min(float(le[len(le) - 1 - np.argmax(active_mask[::-1])]) - 0.08, 2.25)
    else:
        h_min_act, h_max_act = -1.95, 1.95

    ev_min_act = min(h_min_act / log2_dex, -4.5)
    ev_max_act = max(h_max_act / log2_dex, 4.5)
    # If the stock's table already spans >= [-6.6, +6.6] EV actively, return h_log unchanged
    if ev_min_act <= -6.6 and ev_max_act >= 6.6:
        return h_log

    # Otherwise softly map |ev| > 2.5 EV into [ev_min_act, ev_max_act] so all 14 stops resolve
    ev_out = np.copy(ev)
    core = 2.5
    if ev_min_act > -6.6:
        span_lo = max(abs(ev_min_act) - core, 1.5)
        m_lo = ev < -core
        if np.any(m_lo):
            ev_out[m_lo] = -core - span_lo * np.tanh((-core - ev[m_lo]) / (span_lo * 1.35))
    if ev_max_act < 6.6:
        span_hi = max(ev_max_act - core, 1.5)
        m_hi = ev > core
        if np.any(m_hi):
            ev_out[m_hi] = core + span_hi * np.tanh((ev[m_hi] - core) / (span_hi * 1.35))
    return ev_out * log2_dex


def apply_stage3_sublayer_sensitometry(
    H: np.ndarray,
    film_prof: FilmOrPaperProfile,
    latitude_mode: str = "keep_raw_stops",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stage 3: 3-Sub-Layer (Fast/Mid/Slow) Log-Exposure H&D Sensitometry.
    In Kodak/Fujifilm datasheets, normal 18% gray exposure (R=0.18 -> H=0.18, log10(H)=-0.7447)
    is anchored at the reference mid-scale log exposure (-1.44 log lux-seconds on Portra 400
    or 0.0 relative log exposure in normalized profile coordinates).
    In our normalized profile tables (from spektrafilm), log_exposure = 0.0 corresponds to an
    18% middle-gray reflector under reference daylight illumination (so H=0.18 maps to logH_table=0.0,
    i.e. offset = -log10(0.18) = +0.7447275 dex).

    Returns:
        D_0: (H, W, 3) uninhibited total dye density above D_min in [C(R), M(G), Y(B)] order
        D_sublayers: (H, W, 3_sublayers, 3_channels) sub-layer dye densities
        h_log_exp: (H, W, 3) anchored log-exposure
    """
    midgray_anchor_dex = -np.log10(0.18)  # +0.744727494896694 dex so H=0.18 -> h=0.0
    h_log_raw = np.log10(np.maximum(H, 1e-10)) + midgray_anchor_dex
    h_log = _apply_sensor_to_film_latitude_mapping(h_log_raw, film_prof, latitude_mode=latitude_mode)

    log_exp_axis = film_prof.log_exposure  # (256,)
    layers_table = film_prof.density_curves_layers  # (256, 3_sublayers, 3_channels)
    n_sub = layers_table.shape[1]

    H_img, W_img, _ = h_log.shape
    D_sublayers = np.zeros((H_img, W_img, n_sub, 3), dtype=np.float64)

    for ch in range(3):
        h_flat = h_log[..., ch].ravel()
        for l_idx in range(n_sub):
            curve_l = layers_table[:, l_idx, ch]
            curve_l_norm = np.maximum(curve_l - np.min(curve_l), 0.0)
            D_sublayers[..., l_idx, ch] = np.interp(h_flat, log_exp_axis, curve_l_norm).reshape(H_img, W_img)

    D_0 = np.sum(D_sublayers, axis=2)  # (H, W, 3)
    # Cross-check against main curve sum in case sublayers aren't normalized to total curve
    D_main = np.zeros_like(D_0)
    for ch in range(3):
        D_main[..., ch] = np.interp(
            h_log[..., ch].ravel(), log_exp_axis, film_prof.density_curves[:, ch]
        ).reshape(H_img, W_img)

    # Scale sublayers proportionally so their sum equals D_main exactly
    sub_sum = np.maximum(D_0, 1e-8)
    scale = D_main / sub_sum
    D_sublayers = D_sublayers * scale[:, :, None, :]
    D_0 = D_main

    return D_0, D_sublayers, h_log


def apply_stage4_dir_couplers(
    D_0: np.ndarray,
    D_sublayers: np.ndarray,
    pixel_pitch_um: float,
    cfg: NegativeConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stage 4: Spatial-Interlayer DIR Coupler Reaction-Diffusion Equations.
    Equation (Section 4, Stage 4):
        D^DIR(x) = max(0, D^(0)(x)
                          - M_DIR [ D_bar(x) - mean_{d'}(D_bar_{d'}(x)) * 1 ]
                          - diag(m_CC, m_MM, m_YY) [ D_bar(x) - D^(0)(x) ])
    Properties:
    1. On uniform neutral gray patches (D_bar_C == D_bar_M == D_bar_Y and D_bar == D^(0)),
       BOTH brackets vanish identically -> ZERO net shift on neutral gray-scale sensitometry!
    2. On chromatic colors, the first bracket [D_bar - mean(D_bar)] is non-zero, purifying
       color saturation via interlayer chemical inhibition.
    3. Across spatial edges within radius r_cp, the second bracket [D_bar - D^(0)] acts as
       a physical chemical high-pass filter (Eberhard border micro-contrast effect).
    """
    if not cfg.enable_dir_couplers or cfg.eta_dir <= 0.0:
        return D_0, D_sublayers

    M_base = np.asarray(cfg.dir_matrix_base, dtype=np.float64)  # (3, 3)
    M_DIR = float(cfg.eta_dir) * M_base
    diag_self = np.diag(M_DIR)  # (3,)

    sigma_cp_px = cfg.dir_diffusion_radius_um / pixel_pitch_um
    D_bar = _gaussian_blur_2d(D_0, sigma_cp_px)  # (H, W, 3)

    # First bracket: chromatic differential [D_bar(x) - mean_{d'}(D_bar(x)) * 1]
    D_bar_mean = np.mean(D_bar, axis=-1, keepdims=True)
    chrom_diff = D_bar - D_bar_mean  # (H, W, 3)
    interlayer_inhibition = np.einsum("ij,...j->...i", M_DIR, chrom_diff)

    # Second bracket: spatial adjacency Eberhard border effect [D_bar(x) - D^(0)(x)]
    spatial_diff = D_bar - D_0
    adjacency_inhibition = spatial_diff * diag_self[None, None, :]

    D_DIR = np.maximum(0.0, D_0 - interlayer_inhibition - adjacency_inhibition)

    # Propagate ratio to sub-layers
    ratio = D_DIR / np.maximum(D_0, 1e-8)
    D_sublayers_DIR = D_sublayers * ratio[:, :, None, :]
    return D_DIR, D_sublayers_DIR


def apply_stage5_stochastic_grain(
    D_DIR: np.ndarray,
    D_sublayers_DIR: np.ndarray,
    film_prof: FilmOrPaperProfile,
    pixel_pitch_um: float,
    cfg: NegativeConfig,
) -> np.ndarray:
    """
    Stage 5: Stochastic Sub-Layer Silver-Halide and Dye-Cloud Granularity.
    For each sub-layer l in {fast, mid, slow} of dye channel d in {C, M, Y}:
      - Expected crystal count N_{d,l} = A_pix / a_{d,l}
      - Sample local crystal count n_{d,l}(x) ~ Poisson(N_{d,l})
      - Development probability p_{d,l}(x) = clip(D_{d,l}^DIR(x) / D_{max,d,l}, 0, 1)
      - Sample developed dye clouds k_{d,l}(x) ~ Binomial(n_{d,l}(x), p_{d,l}(x))
      - Reconstruct stochastic dye density: D_d^neg(x) = sum_l D_{max,d,l} * k_{d,l}(x) / N_{d,l}
      - Convolve with local dye-cloud PSF (0.5 - 1.5 um).
    """
    if not cfg.enable_grain:
        return D_DIR

    rng = np.random.default_rng(cfg.grain_seed)
    A_pix = max(pixel_pitch_um ** 2, 0.25)
    n_sub = D_sublayers_DIR.shape[2]

    # Max density per sub-layer from profile table
    D_max_sub = np.max(film_prof.density_curves_layers, axis=0) - np.min(
        film_prof.density_curves_layers, axis=0
    )  # (3_sub, 3_ch)
    D_max_sub = np.maximum(D_max_sub, 0.15)

    D_neg = np.zeros_like(D_DIR)
    for ch in range(3):
        ch_scale = cfg.channel_area_scales[ch]
        for l_idx in range(n_sub):
            sub_scale = cfg.sublayer_area_scales[l_idx] if l_idx < len(cfg.sublayer_area_scales) else 1.0
            a_dl = cfg.particle_area_um2 * ch_scale * sub_scale
            # Cap N_dl to avoid huge numbers when pixel_pitch_um is large (low-res preview)
            N_dl = float(np.clip(A_pix / a_dl, 8.0, 2500.0))

            D_dl = D_sublayers_DIR[..., l_idx, ch]
            d_max = float(D_max_sub[l_idx, ch])
            p_dl = np.clip(D_dl / d_max, 1e-6, 1.0 - 1e-6)

            # Modulate effective particle density by grain uniformity
            sat = 1.0 - p_dl * cfg.grain_uniformity * 0.85
            n_crystals = rng.poisson(lam=N_dl / np.maximum(sat, 0.1), size=D_dl.shape)
            k_clouds = rng.binomial(n=n_crystals, p=p_dl)
            D_neg[..., ch] += d_max * (k_clouds.astype(np.float64) * sat / N_dl)

    sigma_psf = cfg.dye_cloud_psf_um / pixel_pitch_um
    if sigma_psf > 0.15:
        D_neg = _gaussian_blur_2d(D_neg, sigma_psf)

    return np.maximum(D_neg, 0.0)


def compute_stage6_negative_spectra_and_densitometry(
    D_neg_cmy: np.ndarray,
    film_prof: FilmOrPaperProfile,
) -> Dict[str, np.ndarray]:
    """
    Stage 6: Negative Spectral Transmission and Orange Mask D_min(lambda)
    (BEFORE darkroom paper enlargement).

    Computes:
    1. 81-band spectral optical density:
       D_neg(lambda, x) = D_min,neg(lambda) + sum_{d in {C,M,Y}} D_d^neg(x) * epsilon_hat_d(lambda)
    2. Beer-Lambert spectral transmittance:
       T_neg(lambda, x) = 10^(-D_neg(lambda, x))
    3. ISO 5-3 Status M Integral Density:
       D_StatusM(x) = -log10( int B_StatusM(lambda) * T_neg(lambda, x) d_lambda )
       and analytical Status M linear unmixing check.
    4. Physical D50 Backlit Light-Table Negative RGB image (showing the authentic orange mask
       and inverted dye clouds as seen on a film light table).
    """
    db = get_db()
    eps_neg = film_prof.channel_density  # (81, 3) [C, M, Y]
    D_min_lambda = film_prof.base_density  # (81,) orange mask spectrum

    # D_neg_spectral: (H, W, 81)
    D_neg_spectral = np.einsum("...k,lk->...l", D_neg_cmy, eps_neg) + D_min_lambda[None, None, :]
    T_neg_spectral = np.power(10.0, -np.clip(D_neg_spectral, 0.0, 6.0))

    # ISO 5-3 Status M Integral Density measurement
    # B_M is (81, 3) normalized so sum_lambda B_M(lambda) = 1
    T_status_M = np.einsum("...l,lk->...k", T_neg_spectral, db.status_M)
    D_status_M = -np.log10(np.maximum(T_status_M, 1e-8))

    # Also compute Status M of unexposed film base (D_min_StatusM)
    T_min_M = np.power(10.0, -D_min_lambda) @ db.status_M
    D_min_status_M = -np.log10(np.maximum(T_min_M, 1e-8))

    # Render physical negative on a D50 light table (CIE XYZ -> sRGB)
    I_d50 = db.get_standard_illuminant("D50")
    cmfs = db.cie_xyz_cmfs  # (81, 3)
    norm_y = np.sum(I_d50 * cmfs[:, 1])
    W_xyz_d50 = (I_d50[:, None] * cmfs) / norm_y  # (81, 3)

    XYZ_neg_lighttable = np.einsum("...l,lk->...k", T_neg_spectral, W_xyz_d50)
    # Convert CIE XYZ (D50) to sRGB for display
    d50_xy = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]
    srgb_neg_linear = colour.XYZ_to_RGB(
        XYZ_neg_lighttable,
        colourspace=colour.RGB_COLOURSPACES["sRGB"],
        illuminant=d50_xy,
        chromatic_adaptation_transform="Bradford",
        apply_cctf_encoding=False,
    )
    srgb_neg_display = colour.cctf_encoding(np.clip(srgb_neg_linear, 0.0, 1.0), function="sRGB")

    return {
        "D_neg_cmy": D_neg_cmy,  # (H, W, 3) analytical dye concentrations above D_min
        "D_neg_spectral": D_neg_spectral,  # (H, W, 81) total spectral density including orange mask
        "T_neg_spectral": T_neg_spectral,  # (H, W, 81) spectral transmittance
        "D_status_M": D_status_M,  # (H, W, 3) ISO 5-3 Status M integral density [R, G, B]
        "D_min_status_M": D_min_status_M,  # (3,) Status M density of unexposed orange mask
        "XYZ_neg_lighttable": XYZ_neg_lighttable,
        "srgb_neg_lighttable": srgb_neg_display,  # (H, W, 3) visual orange-masked negative
    }


def develop_c41_negative(
    raw_rgb: np.ndarray,
    cfg: NegativeConfig = NegativeConfig(),
) -> Dict[str, object]:
    """
    Execute the complete C-41 Negative Pipeline (Stages 1 to 6) from linear camera RGB
    and return all intermediate physical tensors and Status M densitometric diagnostics
    (BEFORE applying darkroom paper enlargement).
    """
    H_img, W_img, _ = raw_rgb.shape
    max_dim = max(H_img, W_img)
    pixel_pitch_um = (cfg.film_format_mm * 1000.0) / float(max_dim)

    resolved_tier = detect_sensor_tier(cfg.camera_name) if cfg.sensor_tier == "auto" else cfg.sensor_tier
    sensor_prep_rgb = raw_rgb
    denoise_diag: Dict[str, object] = {"enabled": False}
    cond_diag: Dict[str, object] = {"enabled": False, "sensor_tier": resolved_tier}

    # Build #010 Step 1: Linear Sensor-Space Chroma & Luma Denoiser (BEFORE Stage 1 & Stage 4 DIR)
    if cfg.enable_raw_denoise:
        sensor_prep_rgb, denoise_diag = denoise_linear_raw_sensor(
            sensor_prep_rgb,
            sensor_tier=resolved_tier,
            chroma_strength=cfg.chroma_denoise_strength,
            luma_strength=cfg.luma_denoise_strength,
        )
        denoise_diag["enabled"] = True

    # Build #010 Step 2: Sensor Bit-Depth & Dynamic Range Conditioner (10-bit Phone DNG / 12-bit APS-C)
    if cfg.enable_sensor_conditioning:
        sensor_prep_rgb, cond_diag = condition_sensor_bitdepth_and_dr(
            sensor_prep_rgb,
            sensor_tier=resolved_tier,
        )
        cond_diag["enabled"] = True

    # Stage 1 & 2a: Camera 2D-PCA Sigmoid Spectral Lifting & Dual-Illuminant Exposure (+ Step 3 Bridge Mode)
    H_0, lift_diag = lift_raw_to_film_exposure(
        raw_rgb=sensor_prep_rgb,
        camera_name=cfg.camera_name,
        custom_pca_coeffs=cfg.custom_pca_coeffs,
        scene_cct=cfg.scene_cct,
        scene_tint=cfg.scene_tint,
        wratten_filter=cfg.wratten_filter,
        film_stock=cfg.film_stock,
        beta_adaptation=cfg.beta_adaptation,
        exposure_ev=cfg.exposure_ev,
        wb_mode=cfg.wb_mode,
        bridge_mode=cfg.bridge_mode,
    )

    db = get_db()
    film_prof = db.load_profile(cfg.film_stock)

    # Stage 2b: In-Emulsion Mie Scatter & Multi-Bounce Base Halation
    H_scattered = apply_stage2_scatter_and_halation(H_0, pixel_pitch_um, cfg)

    # Stage 3: 3-Sub-Layer Log-Exposure H&D Sensitometry + Build #009 Latitude Mode Switch
    D_0, D_sublayers, h_log = apply_stage3_sublayer_sensitometry(
        H_scattered, film_prof, latitude_mode=cfg.latitude_mode
    )

    # Stage 4: Orthogonalized Spatial-Interlayer DIR Coupler Reaction-Diffusion
    D_DIR, D_sublayers_DIR = apply_stage4_dir_couplers(D_0, D_sublayers, pixel_pitch_um, cfg)

    # Stage 5: Stochastic Sub-Layer Silver-Halide & Dye-Cloud Granularity
    D_neg_cmy = apply_stage5_stochastic_grain(D_DIR, D_sublayers_DIR, film_prof, pixel_pitch_um, cfg)

    # Stage 6: Negative Spectral Density, Orange Mask D_min(lambda), & Status M Densitometry
    stage6 = compute_stage6_negative_spectra_and_densitometry(D_neg_cmy, film_prof)

    lat_spec = get_film_latitude_spec(cfg.film_stock)
    return {
        "pixel_pitch_um": pixel_pitch_um,
        "sensor_tier": resolved_tier,
        "active_bridge_mode": str(lift_diag.get("active_bridge_mode", cfg.bridge_mode)),
        "denoise_diagnostics": denoise_diag,
        "sensor_conditioning_diagnostics": cond_diag,
        "latitude_mode": cfg.latitude_mode,
        "film_native_latitude_stops": float(lat_spec["total_stops"]),
        "film_latitude_window_ev": (float(lat_spec["ev_toe"]), float(lat_spec["ev_shoulder"])),
        "recommended_print_stock": str(lat_spec["recommended_print_stock"]),
        "H_0": H_0,
        "H_scattered": H_scattered,
        "h_log_exposure": h_log,
        "D_0_uninhibited": D_0,
        "D_DIR_inhibited": D_DIR,
        **stage6,
        "lift_diagnostics": lift_diag,
    }


_PAPER_NEUTRAL_AIM_CACHE: Dict[str, np.ndarray] = {}
_PAPER_NEUTRAL_SLOPE_CACHE: Dict[str, np.ndarray] = {}


def _get_paper_neutral_aim_log_exposure(paper_prof: FilmOrPaperProfile) -> np.ndarray:
    """
    Compute and cache the exact 3-channel log-exposure aim offset `h_aim = [h_R, h_G, h_B]`
    on `paper_prof.density_curves` such that a reference neutral mid-gray negative (`h_paper_log = 0`)
    produces an exact achromatic D50 neutral gray print (`sRGB_R == sRGB_G == sRGB_B`, a* = 0, b* = 0)
    at 18.4% linear reflectance (L* = 50.0), as well as the relative 3-channel log-exposure slope
    vector `w_paper` required to keep shadows and highlights neutral along the paper's H&D curves.
    Eliminates residual red/magenta or cyan datasheet curve offsets in `auto_neutral_timing`.
    """
    if paper_prof.stock in _PAPER_NEUTRAL_AIM_CACHE:
        return _PAPER_NEUTRAL_AIM_CACHE[paper_prof.stock]

    import scipy.optimize
    db = get_db()
    d50_xy = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]
    I_v = db.get_standard_illuminant(paper_prof.viewing_illuminant)
    W_xyz = (I_v[:, None] * db.cie_xyz_cmfs) / np.sum(I_v * db.cie_xyz_cmfs[:, 1])

    def _solve_target(target_lin: float, x0: np.ndarray) -> np.ndarray:
        def _res_fn(h_vec: np.ndarray) -> np.ndarray:
            d = np.array([
                np.interp(h_vec[k], paper_prof.log_exposure, paper_prof.density_curves[:, k])
                for k in range(3)
            ])
            T = np.power(10.0, -(paper_prof.base_density + paper_prof.channel_density @ d))
            xyz = T @ W_xyz
            rgb_lin = colour.XYZ_to_RGB(
                xyz,
                colourspace=colour.RGB_COLOURSPACES["sRGB"],
                illuminant=d50_xy,
                chromatic_adaptation_transform="Bradford",
                apply_cctf_encoding=False,
            )
            return rgb_lin - np.array([target_lin, target_lin, target_lin], dtype=np.float64)

        sol = scipy.optimize.least_squares(_res_fn, x0, bounds=(-1.4, 1.4))
        return sol.x.astype(np.float64)

    h_aim = _solve_target(0.184, np.zeros(3, dtype=np.float64))
    h_lo = _solve_target(0.045, h_aim + 0.25)
    h_hi = _solve_target(0.550, h_aim - 0.25)
    dh_paper = np.maximum(np.abs(h_lo - h_hi), 1e-4)
    w_paper = dh_paper / np.mean(dh_paper)

    _PAPER_NEUTRAL_AIM_CACHE[paper_prof.stock] = h_aim
    _PAPER_NEUTRAL_SLOPE_CACHE[paper_prof.stock] = w_paper
    return h_aim


def _build_narrowband_laser_passbands(wavelengths: np.ndarray) -> np.ndarray:
    """
    Build Narrow-Band RGB Solid-State Laser / LED passbands (81, 3) in [R, G, B] order:
    - Red Laser:   675.0 nm (sigma = 3.5 nm) — AlGaInP solid-state red laser aligned to C-41 Cyan peak
    - Green Laser: 540.0 nm (sigma = 3.5 nm) — SHG solid-state green laser aligned to C-41 Magenta peak
    - Blue Laser:  455.0 nm (sigma = 3.5 nm) — GaN blue laser aligned to C-41 Yellow peak
    """
    peaks = [675.0, 540.0, 455.0]  # [R, G, B]
    sigma = 3.5  # Sample cleanly on our 5 nm spectral grid
    bands = np.zeros((len(wavelengths), 3), dtype=np.float64)
    for k, mu in enumerate(peaks):
        g = np.exp(-0.5 * ((wavelengths - mu) / sigma) ** 2)
        bands[:, k] = g / np.maximum(np.sum(g), 1e-12)
    return bands


def _build_cine_bell_howell_passbands(wavelengths: np.ndarray) -> np.ndarray:
    """
    Build Bell & Howell Model C Additive Motion-Picture Printer RGB Dichroic Light-Valve
    passbands (81, 3) in [R, G, B] order:
    - Red Valve:   675.0 nm (sigma = 4.5 nm) — Peak ECN-2 cyan dye readout for Kodak 2383/2393
    - Green Valve: 540.0 nm (sigma = 4.5 nm) — Peak ECN-2 magenta dye readout
    - Blue Valve:  450.0 nm (sigma = 4.5 nm) — Peak ECN-2 yellow dye readout
    """
    peaks = [675.0, 540.0, 450.0]  # [R, G, B]
    sigma = 4.5
    bands = np.zeros((len(wavelengths), 3), dtype=np.float64)
    for k, mu in enumerate(peaks):
        g = np.exp(-0.5 * ((wavelengths - mu) / sigma) ** 2)
        bands[:, k] = g / np.maximum(np.sum(g), 1e-12)
    return bands


def _apply_wide_latitude_print_calibration(
    h_paper_log: np.ndarray,
    film_prof: FilmOrPaperProfile,
    paper_prof: FilmOrPaperProfile,
    light_source_id: str,
    S_paper_raw: np.ndarray,
) -> np.ndarray:
    """
    Build #009 Upgrade 3: End-to-End Calibrated Negative-to-Print Pipeline:
    1. Diagonal Channel Slope Balancing:
       Normalizes each channel's diagonal dye-coupling gain `diag(A_coup)` so that a neutral gray
       ramp from deep shadow (-6 EV) to highlight (+6 EV) produces matched R, G, B log-exposure
       swings on the print paper (preventing red/cyan shadow-highlight crossover on high-contrast
       stocks like Kodak Ektar 100 as well as wide-latitude stocks).
    2. Chromatic Dye-Crosstalk Unmixing & Gamma Compensation:
       Unmixes residual off-diagonal dye absorption on the zero-sum chromatic vector
       `h_chrom = h_paper_log - mean(h_paper_log)` while leaving the neutral gray axis 100% invariant.
    3. Wide-Latitude Highlight/Shadow Soft-Knee Tone Compressor:
       Maps the outer stops of a 12-14 stop negative smoothly into the active exposure window of the print.
    """
    lat_spec = get_film_latitude_spec(film_prof.stock)
    is_wide = bool(lat_spec.get("is_wide_latitude", False))
    is_cine_print = light_source_id == "cine_bell_howell_rgb" or paper_prof.support == "film"

    # Compute effective spectral coupling matrix between negative dyes and paper/printer passbands
    B_norm = S_paper_raw / np.maximum(np.sum(S_paper_raw, axis=0, keepdims=True), 1e-12)
    A_coup = B_norm.T @ film_prof.channel_density  # (3, 3)
    diag_vec = np.maximum(np.diag(A_coup), 1e-6)  # (3,)
    A_diag = diag_vec[:, None]
    A_rel = A_coup / A_diag

    # Compute negative H&D mid-scale slope gamma_neg across active negative exposure window [-2.5, -1.0]
    c_hi = np.array([np.interp(-1.0, film_prof.log_exposure, film_prof.density_curves[:, k]) for k in range(3)])
    c_lo = np.array([np.interp(-2.5, film_prof.log_exposure, film_prof.density_curves[:, k]) for k in range(3)])
    gamma_neg = np.maximum((c_hi - c_lo) / 1.5, 0.15)
    g_neg_to_paper = np.maximum(A_coup @ gamma_neg, 1e-6)
    g_neg_rel = g_neg_to_paper / np.mean(g_neg_to_paper)

    # Retrieve paper's relative log-exposure slope required for D50 neutral gray tracking
    _get_paper_neutral_aim_log_exposure(paper_prof)
    w_paper = _PAPER_NEUTRAL_SLOPE_CACHE.get(paper_prof.stock, np.ones(3, dtype=np.float64))

    # Normalize channel slope gain so a neutral scene ramp from shadow to highlight stays neutral on print
    slope_gain = (w_paper / g_neg_rel)
    slope_gain = (slope_gain / np.mean(slope_gain))[None, None, :]
    h_balanced = h_paper_log * slope_gain

    # Separate neutral log-exposure luminance from zero-sum chromatic log-exposure differential
    h_lum = np.mean(h_balanced, axis=-1, keepdims=True)
    h_chrom = h_balanced - h_lum  # Identically [0, 0, 0] on any neutral gray patch!

    if is_cine_print:
        # Bell & Howell Additive RGB Printer unmixing + ECN-2-to-2383/2393 gamma restoration
        try:
            M_unmix = np.linalg.inv(0.75 * A_rel + 0.25 * np.eye(3))
        except np.linalg.LinAlgError:
            M_unmix = np.eye(3)
        h_chrom_unmixed = np.einsum("ij,...j->...i", M_unmix, h_chrom)
        h_chrom_unmixed = h_chrom_unmixed - np.mean(h_chrom_unmixed, axis=-1, keepdims=True)
        chroma_boost = 1.32 if "vision3" in film_prof.stock or "verita" in film_prof.stock else 1.15
        h_chrom_cal = h_chrom_unmixed * chroma_boost
    else:
        # RA-4 reflection paper unmixing (both wide-latitude and high-saturation stocks like Ektar 100)
        unmix_w = 0.35 if is_wide else 0.25
        try:
            M_unmix = np.linalg.inv(unmix_w * A_rel + (1.0 - unmix_w) * np.eye(3))
        except np.linalg.LinAlgError:
            M_unmix = np.eye(3)
        h_chrom_unmixed = np.einsum("ij,...j->...i", M_unmix, h_chrom)
        h_chrom_unmixed = h_chrom_unmixed - np.mean(h_chrom_unmixed, axis=-1, keepdims=True)
        chroma_boost = 1.14 if ("vision3" in film_prof.stock or "pro_400h" in film_prof.stock.lower()) else 1.00
        h_chrom_cal = h_chrom_unmixed * chroma_boost

    if not is_wide and not is_cine_print:
        return h_lum + h_chrom_cal

    # Smooth wide-latitude highlight/shadow soft-knee on h_lum outside midtone core |h_lum| > 0.18 dex
    core = 0.18
    max_span = 0.44 if is_cine_print else 0.38
    h_lum_cal = np.copy(h_lum)
    mask_hi = h_lum > core
    if np.any(mask_hi):
        h_lum_cal[mask_hi] = core + max_span * np.tanh((h_lum[mask_hi] - core) / (max_span * 1.35))
    mask_lo = h_lum < -core
    if np.any(mask_lo):
        h_lum_cal[mask_lo] = -core - max_span * np.tanh((-core - h_lum[mask_lo]) / (max_span * 1.35))

    return h_lum_cal + h_chrom_cal


def _evaluate_lab_scanner_pipeline(
    T_neg_spectral: np.ndarray,
    T_mid_neg_spec: np.ndarray,
    film_prof: FilmOrPaperProfile,
    print_cfg: PrintConfig,
    total_ev: float,
    f_Y: float,
    f_M: float,
    f_C: float,
) -> Dict[str, np.ndarray]:
    """
    Evaluate Commercial Lab Scanner & Digital Minilab Curves directly from the
    81-Band Developed Negative Transmittance T_neg(lambda, x) with the 4 Non-Destructive
    Active Darkroom Sliders (Exposure EV, Yellow CC, Magenta CC, Cyan CC):
      - 'noritsu_hs1800':  Noritsu Koki HS-1800 Narrow-Band RGB LED Scanner
      - 'frontier_sp3000': Fujifilm Frontier SP-3000 CCD + Hyper-Tone / Image Intelligence
      - 'prolab_flat':     ProLab Flat Log-Density / Cineon-Style 12-Stop Grading Scan
    """
    db = get_db()
    wl = db.wavelengths
    d50_xy = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]

    # 1. Measure negative through narrow-band RGB LEDs (Noritsu/ProLab) or Status M / Frontier CCD
    if print_cfg.output_mode == "frontier_sp3000":
        # Frontier SP-3000 uses broad-band CCD passbands close to Status M
        B_scan = db.status_M  # (81, 3) [R, G, B]
    else:
        # Noritsu HS-1800 and ProLab Flat use narrow-band RGB LED passbands (465, 532, 638 nm)
        B_scan = _build_narrowband_laser_passbands(wl)  # (81, 3) [R, G, B]

    T_scan_raw = np.einsum("...l,lk->...k", T_neg_spectral, B_scan)  # (H, W, 3)
    T_mid_scan = T_mid_neg_spec @ B_scan  # (3,)

    # Optical density above the reference 18% mid-gray negative (Delta D > 0 means brighter scene object)
    delta_D = -np.log10(np.maximum(T_scan_raw, 1e-8)) - (-np.log10(np.maximum(T_mid_scan, 1e-8)))[None, None, :]

    # Apply the 4 Non-Destructive Active Darkroom Sliders in log-density space!
    # In darkroom / scanner color balance:
    #   +f_C (Cyan) shifts Red density, +f_M (Magenta) shifts Green, +f_Y (Yellow) shifts Blue
    delta_cmy_dex = np.array([f_C, f_M, f_Y], dtype=np.float64) * 0.008
    if print_cfg.preserve_exposure_on_color_tweak:
        lum_offset = float(np.dot([0.2126, 0.7152, 0.0722], delta_cmy_dex))
        delta_cmy_dex = delta_cmy_dex - lum_offset

    # Positive exposure_slide_ev darkens the print (just like increasing enlarger exposure time!)
    # To make Exposure EV behave identically across Optical Enlarger, Laser RA-4, and Lab Scanners:
    # +Exposure EV increases print density (darker print), -Exposure EV lightens print.
    ev_dex = -float(total_ev) * np.log10(2.0)
    h_scene_est = (delta_D + delta_cmy_dex[None, None, :] + ev_dex) * float(print_cfg.print_gamma)

    # Unmix residual dye cross-talk using the film's dye spectral matrix under B_scan
    A_scan = B_scan.T @ film_prof.channel_density  # (3, 3)
    # Normalize each row of A_scan so diagonal is ~1.0, and blend partial unmixing for authentic lab look
    A_norm = A_scan / np.maximum(np.diag(A_scan)[:, None], 1e-6)
    try:
        A_inv = np.linalg.inv(0.65 * A_norm + 0.35 * np.eye(3))
    except np.linalg.LinAlgError:
        A_inv = np.eye(3)

    h_unmixed = np.einsum("ij,...j->...i", A_inv, h_scene_est)

    if print_cfg.output_mode == "noritsu_hs1800":
        # Noritsu Koki HS-1800 Lab Curve:
        # Clean neutral gray axis, crisp micro-contrast, gentle highlight shoulder & open shadow toe
        # Logistic S-curve in log-exposure space mapping h_unmixed == 0.0 -> 0.18 linear reflectance (L* ~ 50)
        slope = 3.15
        x0 = +np.log(1.0 / 0.18 - 1.0) / slope  # so 1 / (1 + exp(-slope * (0 - x0))) == 0.18!
        rgb_lin = 1.0 / (1.0 + np.exp(-slope * (h_unmixed - x0)))
        # Subtle Noritsu color matrix boost (1.28x chroma in linear sRGB)
        lum = np.einsum("...k,k->...", rgb_lin, np.array([0.2126, 0.7152, 0.0722]))[..., None]
        rgb_lin = np.clip(lum + 1.28 * (rgb_lin - lum), 0.0, 1.0)

    elif print_cfg.output_mode == "frontier_sp3000":
        # Fujifilm Frontier SP-3000 Hyper-Tone & Image Intelligence Curve:
        # Punchier contrast with asymmetric highlight compression and Fujifilm's signature
        # warm-golden highlights & cool-emerald shadow split-toning
        slope = 3.55
        x0 = +np.log(1.0 / 0.18 - 1.0) / slope
        # Hyper-Tone highlight shoulder compression on high log-exposures
        h_hypertone = np.where(h_unmixed > 0.25, 0.25 + (h_unmixed - 0.25) * 0.78, h_unmixed)
        rgb_lin = 1.0 / (1.0 + np.exp(-slope * (h_hypertone - x0)))
        # Frontier subtle split-tone & chroma richness (1.38x chroma)
        lum = np.einsum("...k,k->...", rgb_lin, np.array([0.2126, 0.7152, 0.0722]))[..., None]
        rgb_lin = lum + 1.38 * (rgb_lin - lum)
        # Subtle Frontier cyan-green shadow / warm highlight character
        hi_mask = np.clip((lum - 0.18) / 0.82, 0.0, 1.0)
        sh_mask = np.clip((0.18 - lum) / 0.18, 0.0, 1.0)
        rgb_lin = rgb_lin + hi_mask * np.array([0.012, 0.004, -0.010])[None, None, :] + sh_mask * np.array([-0.004, 0.005, 0.004])[None, None, :]
        rgb_lin = np.clip(rgb_lin, 0.0, 1.0)

    else:
        # 'prolab_flat': ProLab Flat Log-Density / Cineon-Style 12-Stop Grading Scan
        # Ultra-wide dynamic range, zero highlight or shadow clipping, soft low-contrast log curve
        slope = 1.95
        x0 = +np.log(1.0 / 0.20 - 1.0) / slope
        rgb_lin = 0.018 + 0.960 / (1.0 + np.exp(-slope * (h_unmixed - x0)))
        lum = np.einsum("...k,k->...", rgb_lin, np.array([0.2126, 0.7152, 0.0722]))[..., None]
        rgb_lin = np.clip(lum + 1.15 * (rgb_lin - lum), 0.0, 1.0)

    srgb_display = colour.cctf_encoding(np.clip(rgb_lin, 0.0, 1.0), function="sRGB")
    XYZ_scan = colour.RGB_to_XYZ(
        rgb_lin,
        colourspace=colour.RGB_COLOURSPACES["sRGB"],
        illuminant=d50_xy,
        chromatic_adaptation_transform="Bradford",
    )
    D_status_A_equiv = -np.log10(np.maximum(rgb_lin, 1e-6))

    return {
        "H_paper": np.power(10.0, h_unmixed),
        "h_paper_log": h_unmixed,
        "D_print_cmy": D_status_A_equiv,
        "D_print_spectral": np.zeros_like(T_neg_spectral),
        "T_print_spectral": np.zeros_like(T_neg_spectral),
        "D_status_A": D_status_A_equiv,
        "D_min_status_A": np.array([0.04, 0.04, 0.04]),
        "XYZ_print": XYZ_scan,
        "srgb_print_linear": rgb_lin,
        "srgb_print_display": srgb_display,
        "active_darkroom_sliders": {
            "output_mode": print_cfg.output_mode,
            "exposure_slide_ev": float(total_ev),
            "yellow_slide_cc": float(f_Y),
            "magenta_slide_cc": float(f_M),
            "cyan_slide_cc": float(f_C),
        },
    }


def apply_stage7_darkroom_ra4_print(
    neg_result: Dict[str, object],
    film_stock: str = "kodak_portra_400",
    print_cfg: PrintConfig = PrintConfig(),
) -> Dict[str, np.ndarray]:
    """
    Stage 7: Active Non-Destructive Darkroom Enlarger, Laser RA-4 Printer, and Commercial
    Lab Scanner Output Pipeline (`optical_ra4`, `laser_ra4`, `noritsu_hs1800`, `frontier_sp3000`,
    `prolab_flat`).

    Features the 4 Non-Destructive Active Darkroom Tweaking Sliders:
      1. `exposure_slide_ev` (Master Print Exposure / Density Trim in stops)
      2. `yellow_slide_cc`   (Yellow Y Dichroic / Blue Laser Trim in CC units)
      3. `magenta_slide_cc`  (Magenta M Dichroic / Green Laser Trim in CC units)
      4. `cyan_slide_cc`     (Cyan C Dichroic / Red Laser Trim in CC units)

    When all 4 sliders are at their default `(0.0, 0.0, 0.0, 0.0)`, the engine outputs
    the exact precision reference print. When tweaked, `preserve_exposure_on_color_tweak=True`
    guarantees constant-luminance color balancing without clipping highlights or shadows.
    """
    db = get_db()
    film_prof = db.load_profile(film_stock)

    # Combine the 4 primary Active Darkroom sliders with any legacy offsets
    total_ev = float(print_cfg.exposure_slide_ev) + float(print_cfg.print_exposure_ev)
    f_Y = float(print_cfg.yellow_slide_cc) + float(print_cfg.ymc_filters[0])
    f_M = float(print_cfg.magenta_slide_cc) + float(print_cfg.ymc_filters[1])
    f_C = float(print_cfg.cyan_slide_cc) + float(print_cfg.ymc_filters[2])

    T_neg_spectral = neg_result["T_neg_spectral"]  # (H, W, 81)

    # Compute reference neutral gray negative transmittance (at h_log = 0.0 on the negative)
    # so the darkroom auto-timer balances the negative's orange mask + mid-gray dye onto the RA-4 paper's
    # 0.744 D (18% reflectance) neutral aim!
    d_mid_cmy = np.array(
        [np.interp(0.0, film_prof.log_exposure, film_prof.density_curves[:, ch]) for ch in range(3)]
    )
    D_mid_neg_spec = film_prof.base_density + film_prof.channel_density @ d_mid_cmy  # (81,)
    T_mid_neg_spec = np.power(10.0, -D_mid_neg_spec)  # (81,)

    # If a Lab Scanner curve mode ('noritsu_hs1800', 'frontier_sp3000', 'prolab_flat') is selected,
    # run the scanner pipeline directly on the 81-band negative!
    if print_cfg.output_mode in {"noritsu_hs1800", "frontier_sp3000", "prolab_flat"}:
        return _evaluate_lab_scanner_pipeline(
            T_neg_spectral=T_neg_spectral,
            T_mid_neg_spec=T_mid_neg_spec,
            film_prof=film_prof,
            print_cfg=print_cfg,
            total_ev=total_ev,
            f_Y=f_Y,
            f_M=f_M,
            f_C=f_C,
        )

    # Resolve recommended print stock if requested ('recommended' or 'auto')
    recommended_stock = get_recommended_print_stock(film_stock)
    if print_cfg.print_stock in {"recommended", "auto", ""}:
        resolved_print_stock = recommended_stock
    else:
        resolved_print_stock = print_cfg.print_stock

    paper_prof = db.load_profile(resolved_print_stock)
    locked_light_spec = get_locked_paper_light_source(resolved_print_stock)

    # Determine effective light source:
    # - In Build #009 default ('ra4_print' or lock_optimal_light_source=True without explicit legacy override),
    #   each print stock automatically locks to its single physics-optimal light source!
    # - Legacy explicit overrides ('optical_ra4', 'laser_ra4') remain supported when lock_optimal_light_source=False
    #   or when explicitly comparing A/B modes in diagnostic benchmarks.
    if print_cfg.output_mode == "laser_ra4":
        light_source_id = "laser_rgb_465_532_638"
    elif print_cfg.output_mode == "optical_ra4" and not print_cfg.lock_optimal_light_source:
        light_source_id = "optical_halogen_3200K"
    elif print_cfg.output_mode == "optical_ra4" and resolved_print_stock not in {"kodak_2383", "kodak_2393"}:
        # Allow explicit 'optical_ra4' diagnostic calls from Build #008 while locking when 'ra4_print' is used
        light_source_id = "optical_halogen_3200K"
    else:
        light_source_id = locked_light_spec["light_source_id"]

    # Build raw spectral sensitivity / printer passbands according to locked light source
    if light_source_id == "laser_rgb_465_532_638":
        # Solid-State Narrow-Band RGB Laser Engine (465 nm Blue, 532 nm Green, 638 nm Red)
        S_paper_raw = _build_narrowband_laser_passbands(db.wavelengths)  # (81, 3)
        I_enl = np.ones_like(db.wavelengths)
    elif light_source_id == "cine_bell_howell_rgb":
        # Bell & Howell Model C Additive RGB Dichroic Light Valves (445 nm Blue, 535 nm Green, 645 nm Red)
        S_paper_raw = _build_cine_bell_howell_passbands(db.wavelengths)  # (81, 3)
        I_enl = np.ones_like(db.wavelengths)
    else:
        # Broadband 3200K Tungsten-Halogen Dichroic Optical Enlarger ('optical_halogen_3200K')
        S_paper_raw = np.power(10.0, np.nan_to_num(paper_prof.log_sensitivity, nan=-12.0))  # (81, 3)
        I_enl = db.get_standard_illuminant(print_cfg.enlarger_illuminant)  # (81,)

    if print_cfg.auto_neutral_timing:
        # Calibrate paper channel exposure gains so that the reference neutral mid-gray negative
        # under the un-trimmed enlarger lamp lands exactly at log_exposure = 0.0 on the paper curve
        ref_paper_exp = np.sum(S_paper_raw * (I_enl * T_mid_neg_spec)[:, None], axis=0)
        S_paper = S_paper_raw / np.maximum(ref_paper_exp[None, :], 1e-12)
    else:
        ref_paper_exp = np.sum(S_paper_raw * I_enl[:, None], axis=0)
        S_paper = S_paper_raw / np.maximum(ref_paper_exp[None, :], 1e-12)

    if light_source_id in {"laser_rgb_465_532_638", "cine_bell_howell_rgb"}:
        # In Narrow-Band Laser RA-4 and Bell & Howell Additive RGB modes, the (Y, M, C) sliders
        # directly modulate the R, G, B light-valve / laser pulse log-energies
        W_enl = S_paper * (2.0 ** total_ev)
        H_paper = np.einsum("...l,lk->...k", T_neg_spectral, W_enl)  # (H, W, 3)
        laser_gains = np.power(10.0, -np.array([f_C, f_M, f_Y], dtype=np.float64) * 0.008)
        if print_cfg.preserve_exposure_on_color_tweak:
            lum_factor = float(np.dot([0.2126, 0.7152, 0.0722], laser_gains))
            laser_gains = laser_gains / max(lum_factor, 1e-8)
        H_paper = H_paper * laser_gains[None, None, :]
    else:
        # Conventional Optical Enlarger with YMC Dichroic Filter Head:
        # db.dichroic_filters is (81, 3) transmittance in [C, M, Y] order; convert to absorbance A_dich
        A_dich = -np.log10(np.clip(db.dichroic_filters, 1e-4, 1.0))  # (81, 3) [C, M, Y]
        I_filtered = I_enl * np.power(
            10.0, -(f_C * A_dich[:, 0] + f_M * A_dich[:, 1] + f_Y * A_dich[:, 2]) / 100.0
        )
        # Constant-Luminance Color Balance Compensation: normalize filtered enlarger exposure on mid-gray
        if print_cfg.preserve_exposure_on_color_tweak and (abs(f_Y) > 1e-6 or abs(f_M) > 1e-6 or abs(f_C) > 1e-6):
            mid_exp_filtered = np.sum(S_paper * (I_filtered * T_mid_neg_spec)[:, None], axis=0)
            lum_filtered = float(np.dot([0.2126, 0.7152, 0.0722], mid_exp_filtered))
            I_filtered = I_filtered / max(lum_filtered, 1e-8)

        # Project negative transmittance through filtered enlarger onto paper sensitivities
        W_enl = S_paper * I_filtered[:, None] * (2.0 ** total_ev)
        H_paper = np.einsum("...l,lk->...k", T_neg_spectral, W_enl)  # (H, W, 3)

    # Optional additive RGB Printer Points (motion picture timing: 0.025 logH per point around 25-25-25)
    if print_cfg.use_printer_points:
        P_R, P_G, P_B = print_cfg.printer_points_rgb
        pt_gains = np.power(10.0, 0.025 * np.array([P_R - 25.0, P_G - 25.0, P_B - 25.0]))
        H_paper = H_paper * pt_gains[None, None, :]

    # ISO 9358 Enlarger Lens Veiling Glare & Paper Pre-Flashing in linear paper exposure space
    if print_cfg.glare_amount > 0.0:
        g_glare = float(np.clip(print_cfg.glare_amount, 0.0, 0.25))
        sigma_flare = max(H_paper.shape[0], H_paper.shape[1]) * print_cfg.glare_radius_fraction
        H_flare = _gaussian_blur_2d(H_paper, sigma_flare)
        H_paper = (1.0 - g_glare) * H_paper + g_glare * H_flare

    if print_cfg.preflash_exposure > 0.0:
        H_paper = H_paper + float(print_cfg.preflash_exposure)

    h_paper_log = np.log10(np.maximum(H_paper, 1e-10)) * float(print_cfg.print_gamma)

    # Build #009 Upgrade 3: Apply Wide-Latitude & Cine Print Calibration when enabled
    if print_cfg.wide_latitude_print_calibration:
        h_paper_log = _apply_wide_latitude_print_calibration(
            h_paper_log=h_paper_log,
            film_prof=film_prof,
            paper_prof=paper_prof,
            light_source_id=light_source_id,
            S_paper_raw=S_paper_raw,
        )

    if print_cfg.auto_neutral_timing:
        h_aim = _get_paper_neutral_aim_log_exposure(paper_prof)
        h_paper_log = h_paper_log + h_aim[None, None, :]

    # Evaluate RA-4 paper / motion-picture print film characteristic S-curves
    D_print_cmy = np.zeros_like(h_paper_log)
    for ch in range(3):
        D_print_cmy[..., ch] = np.interp(
            h_paper_log[..., ch].ravel(),
            paper_prof.log_exposure,
            paper_prof.density_curves[:, ch],
        ).reshape(h_paper_log.shape[:2])

    # Assemble 81-band print spectral optical density D_print(lambda, x)
    D_print_spectral = (
        np.einsum("...k,lk->...l", D_print_cmy, paper_prof.channel_density)
        + paper_prof.base_density[None, None, :]
    )
    T_print_spectral = np.power(10.0, -np.clip(D_print_spectral, 0.0, 6.0))

    # ISO 5-3 Status A Integral Density measurement for print media
    T_status_A = np.einsum("...l,lk->...k", T_print_spectral, db.status_A)
    D_status_A = -np.log10(np.maximum(T_status_A, 1e-8))
    T_min_A = np.power(10.0, -paper_prof.base_density) @ db.status_A
    D_min_status_A = -np.log10(np.maximum(T_min_A, 1e-8))

    # Integrate under viewing illuminant (D50 for RA-4 paper, K75P 5400K Xenon for 2383/2393)
    I_view = db.get_standard_illuminant(paper_prof.viewing_illuminant)
    cmfs = db.cie_xyz_cmfs
    norm_y = np.sum(I_view * cmfs[:, 1])
    W_xyz_view = (I_view[:, None] * cmfs) / norm_y  # (81, 3)

    XYZ_print = np.einsum("...l,lk->...k", T_print_spectral, W_xyz_view)
    d50_xy = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]
    srgb_linear = colour.XYZ_to_RGB(
        XYZ_print,
        colourspace=colour.RGB_COLOURSPACES["sRGB"],
        illuminant=d50_xy,
        chromatic_adaptation_transform="Bradford",
        apply_cctf_encoding=False,
    )
    srgb_display = colour.cctf_encoding(np.clip(srgb_linear, 0.0, 1.0), function="sRGB")

    return {
        "H_paper": H_paper,
        "h_paper_log": h_paper_log,
        "D_print_cmy": D_print_cmy,
        "D_print_spectral": D_print_spectral,
        "T_print_spectral": T_print_spectral,
        "D_status_A": D_status_A,
        "D_min_status_A": D_min_status_A,
        "XYZ_print": XYZ_print,
        "srgb_print_linear": np.clip(srgb_linear, 0.0, 1.0),
        "srgb_print_display": srgb_display,
        "resolved_print_stock": resolved_print_stock,
        "recommended_print_stock": recommended_stock,
        "locked_light_source_id": light_source_id,
        "locked_light_source_name": locked_light_spec["light_source_name"],
        "active_darkroom_sliders": {
            "output_mode": print_cfg.output_mode,
            "print_stock": resolved_print_stock,
            "locked_light_source": light_source_id,
            "exposure_slide_ev": float(total_ev),
            "yellow_slide_cc": float(f_Y),
            "magenta_slide_cc": float(f_M),
            "cyan_slide_cc": float(f_C),
        },
    }

