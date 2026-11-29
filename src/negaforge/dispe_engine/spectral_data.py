"""
Spectral Data Loader & Illuminant / Camera Sensitivity Reconstructor.

Provides:
- 81-band wavelength grid (380-780 nm, 5 nm steps)
- 28-Camera 2D-PCA Spectral Sensitivity Model (Jiang et al. 2013)
- Scene Illuminant Spectrum Reconstructor I_scene(lambda) from (T_cam, tint_duv)
- Dual-Illuminant Effective Film Illuminant I_eff(lambda; beta)
- Film (C-41) and Print Paper (RA-4) Profile Loaders
- YMC Dichroic Filter and Kodak Wratten Optical Lens Filter Loaders
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.special
import colour

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

WAVELENGTHS = np.arange(380.0, 785.0, 5.0)  # (81,)
DELTA_LAMBDA = 5.0
SPECTRAL_SHAPE = colour.SpectralShape(380, 780, 5)


@dataclass
class FilmOrPaperProfile:
    stock: str
    name: str
    profile_type: str  # 'negative' or 'positive'
    support: str  # 'film' or 'paper'
    stage: str  # 'filming' or 'printing'
    densitometer: str  # 'status_M' or 'status_A'
    reference_illuminant: str  # 'D55', 'TH-KG3', etc.
    viewing_illuminant: str  # 'D50'
    wavelengths: np.ndarray  # (81,)
    log_sensitivity: np.ndarray  # (81, 3) in R, G, B order
    sensitivity_linear: np.ndarray  # (81, 3) linear 10**log_sensitivity (normalized)
    channel_density: np.ndarray  # (81, 3) unit-normalized dye absorption [C, M, Y] in R,G,B order
    base_density: np.ndarray  # (81,) D_min(lambda) orange mask / paper base
    midscale_neutral_density: np.ndarray  # (81,)
    log_exposure: np.ndarray  # (256,)
    density_curves: np.ndarray  # (256, 3) H&D curves above or including D_min
    density_curves_layers: np.ndarray  # (256, 3, 3) [logH, sublayer(fast/mid/slow), channel(R/G/B)]
    density_curves_model: dict = field(default_factory=dict)


class SpectralDatabase:
    """Singleton-style holder for all 81-band spectral data, camera PCA basis, and profiles."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        with open(data_dir / "cameras" / "camera_pca_database.json", "r", encoding="utf-8") as f:
            self.cam_db = json.load(f)
        with open(data_dir / "standards" / "spectral_standards.json", "r", encoding="utf-8") as f:
            self.standards = json.load(f)

        self.wavelengths = np.asarray(self.standards["wavelengths"], dtype=np.float64)
        self.cie_xyz_cmfs = np.asarray(self.standards["cie_1931_2deg_xyz"], dtype=np.float64)  # (81, 3)
        self.status_M = np.stack(
            [
                self.standards["status_M"]["R"],
                self.standards["status_M"]["G"],
                self.standards["status_M"]["B"],
            ],
            axis=-1,
        )  # (81, 3) in R, G, B order
        self.status_A = np.stack(
            [
                self.standards["status_A"]["R"],
                self.standards["status_A"]["G"],
                self.standards["status_A"]["B"],
            ],
            axis=-1,
        )  # (81, 3) in R, G, B order
        self.wratten_filters: Dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float64) for k, v in self.standards["wratten_filters"].items()
        }
        self.colorchecker_24: Dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float64) for k, v in self.standards["colorchecker_24"].items()
        }
        self.profiles_cache: Dict[str, FilmOrPaperProfile] = {}
        self.dichroic_filters = self._build_dichroic_filters()

    def list_cameras(self) -> List[str]:
        return list(self.cam_db["camera_names"])

    def list_film_stocks(self) -> List[Tuple[str, str]]:
        """Return (stock_id, human_name) for all filming stocks."""
        out = []
        for p in sorted((self.data_dir / "profiles").glob("*.json")):
            prof = self.load_profile(p.stem)
            if prof.stage == "filming":
                out.append((prof.stock, prof.name))
        return out

    def list_print_stocks(self) -> List[Tuple[str, str]]:
        """Return (stock_id, human_name) for all printing stocks."""
        out = []
        for p in sorted((self.data_dir / "profiles").glob("*.json")):
            prof = self.load_profile(p.stem)
            if prof.stage == "printing":
                out.append((prof.stock, prof.name))
        return out

    def get_camera_sensitivity(
        self,
        camera_name: str = "Nikon_D700",
        use_pca_reconstruction: bool = True,
        custom_pca_coeffs: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Tuple[np.ndarray, Dict[str, List[float]]]:
        """
        Return camera spectral sensitivity matrix C(lambda) in shape (81, 3) [R, G, B]
        and the 6 scalar PCA coefficients alpha_{k,m}.
        Formula: C_k(lambda) = c_bar_k(lambda) + sum_{m=1}^2 alpha_{k,m} e_{k,m}(lambda).
        """
        basis = self.cam_db["pca_basis"]
        if custom_pca_coeffs is not None:
            coeffs = {k: list(v) for k, v in custom_pca_coeffs.items()}
        elif camera_name in self.cam_db["cameras"]:
            coeffs = self.cam_db["cameras"][camera_name]["pca_coeffs"]
        else:
            coeffs = {"R": [0.0, 0.0], "G": [0.0, 0.0], "B": [0.0, 0.0]}

        if not use_pca_reconstruction and camera_name in self.cam_db["cameras"] and custom_pca_coeffs is None:
            cam_entry = self.cam_db["cameras"][camera_name]
            C = np.stack([cam_entry["R"], cam_entry["G"], cam_entry["B"]], axis=-1).astype(np.float64)
        else:
            channels = []
            for ch in ["R", "G", "B"]:
                c_bar = np.asarray(basis[ch]["mean"], dtype=np.float64)
                e1 = np.asarray(basis[ch]["e1"], dtype=np.float64)
                e2 = np.asarray(basis[ch]["e2"], dtype=np.float64)
                a1, a2 = coeffs[ch]
                ck = np.clip(c_bar + a1 * e1 + a2 * e2, 0.0, None)
                if np.max(ck) > 0:
                    ck = ck / np.max(ck)
                channels.append(ck)
            C = np.stack(channels, axis=-1)  # (81, 3)

        return C, coeffs

    def get_standard_illuminant(self, name: str = "D55") -> np.ndarray:
        """Return 81-band standard illuminant normalized to unit mean."""
        if name in self.standards["illuminants"]:
            return np.asarray(self.standards["illuminants"][name], dtype=np.float64)
        if name == "T":
            return self.reconstruct_scene_illuminant(3200.0, 0.0)
        if name == "K75P":
            return self.reconstruct_scene_illuminant(5400.0, 0.0)
        if name.startswith("BB"):
            temp = float(name[2:])
            return self.reconstruct_scene_illuminant(temp, 0.0)
        return np.asarray(self.standards["illuminants"]["D55"], dtype=np.float64)

    def reconstruct_scene_illuminant(self, cct_kelvin: float = 5500.0, tint_duv: float = 0.0) -> np.ndarray:
        """
        Step 1 of Dual-Illuminant Decoupling:
        Reconstruct continuous physical scene illuminant spectrum I_scene(lambda) across 380-780 nm:
        - CIE Daylight basis for T_cam >= 4000 K
        - Planckian blackbody radiator for T_cam < 4000 K
        - Modulated by a Gaussian green-magenta tint lobe around 545 nm.
        """
        cct = float(np.clip(cct_kelvin, 1800.0, 25000.0))
        if cct >= 4000.0:
            xy = colour.temperature.CCT_to_xy_CIE_D(cct)
            sd = colour.sd_CIE_illuminant_D_series(xy).copy().align(SPECTRAL_SHAPE)
            spec = np.clip(sd.values, 1e-6, None)
        else:
            spec = colour.colorimetry.blackbody_spectral_radiance(self.wavelengths * 1e-9, cct)
            spec = np.clip(spec, 1e-6, None)

        # Modulate by green-magenta lobe centered at 545 nm (sigma = 30 nm)
        # Positive tint_duv -> green shift (+545 nm lobe), negative -> magenta shift (-545 nm dip)
        if abs(tint_duv) > 1e-6:
            gm_lobe = np.exp(-0.5 * ((self.wavelengths - 545.0) / 30.0) ** 2)
            spec = spec * np.exp(tint_duv * 1.5 * gm_lobe)

        spec = spec / np.mean(spec)
        return spec

    def compute_effective_film_illuminant(
        self,
        cct_kelvin: float = 5500.0,
        tint_duv: float = 0.0,
        wratten_filter_name: str = "None",
        film_ref_illuminant_name: str = "D55",
        beta: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Step 3 of Dual-Illuminant Decoupling:
        I_eff(lambda; beta) = [I_scene(lambda) * T_filter(lambda)]^(1 - beta) * [I_film,ref(lambda)]^beta
        Returns (I_eff, I_scene, I_film_ref).
        """
        I_scene = self.reconstruct_scene_illuminant(cct_kelvin, tint_duv)
        T_filter = self.wratten_filters.get(wratten_filter_name, None)
        if T_filter is None:
            for k, v in self.wratten_filters.items():
                if wratten_filter_name.lower() in k.lower():
                    T_filter = v
                    break
            if T_filter is None:
                T_filter = np.ones_like(self.wavelengths)
        I_ref = self.get_standard_illuminant(film_ref_illuminant_name)

        beta_clipped = float(np.clip(beta, 0.0, 1.0))
        filtered_scene = np.clip(I_scene * T_filter, 1e-8, None)
        I_ref_safe = np.clip(I_ref, 1e-8, None)

        I_eff = (filtered_scene ** (1.0 - beta_clipped)) * (I_ref_safe ** beta_clipped)
        # Normalize so that equal-energy average is comparable to I_ref
        I_eff = I_eff / np.mean(I_eff)
        return I_eff, I_scene, I_ref

    def load_profile(self, stock_name: str) -> FilmOrPaperProfile:
        if stock_name in self.profiles_cache:
            return self.profiles_cache[stock_name]

        path = self.data_dir / "profiles" / f"{stock_name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Profile not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        info = raw["info"]
        data = raw["data"]
        wl = np.asarray(data["wavelengths"], dtype=np.float64)
        log_sens = np.asarray(data["log_sensitivity"], dtype=np.float64)  # (81, 3) [R, G, B]
        sens_lin = np.power(10.0, np.nan_to_num(log_sens, nan=-12.0))

        # Normalize linear sensitivity against the stock's reference illuminant so that
        # unit gray exposure (H_k = 1.0, log10 H_k = 0.0) under reference illuminant is balanced
        I_ref = self.get_standard_illuminant(info.get("reference_illuminant", "D55"))
        denom = np.sum(sens_lin * I_ref[:, None], axis=0, keepdims=True)
        sens_lin_norm = sens_lin / np.maximum(denom, 1e-12)

        ch_dens = np.nan_to_num(np.asarray(data["channel_density"], dtype=np.float64), nan=0.0)
        base_dens = np.nan_to_num(np.asarray(data["base_density"], dtype=np.float64), nan=0.0)
        mid_dens = np.nan_to_num(np.asarray(data["midscale_neutral_density"], dtype=np.float64), nan=0.0)
        log_exp = np.asarray(data["log_exposure"], dtype=np.float64)
        d_curves = np.nan_to_num(np.asarray(data["density_curves"], dtype=np.float64), nan=0.0)
        # Ensure density curves represent density formed above minimum
        d_curves = d_curves - np.min(d_curves, axis=0, keepdims=True)

        d_layers_raw = data.get("density_curves_layers", [])
        if len(d_layers_raw) > 0:
            d_layers = np.nan_to_num(np.asarray(d_layers_raw, dtype=np.float64), nan=0.0)
        else:
            # Construct 3 sub-layers (fast, mid, slow) if not pre-populated
            d_layers = self._synthesize_3_sublayers(log_exp, d_curves)

        prof = FilmOrPaperProfile(
            stock=info["stock"],
            name=info["name"],
            profile_type=info.get("type", "negative"),
            support=info.get("support", "film"),
            stage=info.get("stage", "filming"),
            densitometer=info.get("densitometer", "status_M"),
            reference_illuminant=info.get("reference_illuminant", "D55"),
            viewing_illuminant=info.get("viewing_illuminant", "D50"),
            wavelengths=wl,
            log_sensitivity=log_sens,
            sensitivity_linear=sens_lin_norm,
            channel_density=ch_dens,
            base_density=base_dens,
            midscale_neutral_density=mid_dens,
            log_exposure=log_exp,
            density_curves=d_curves,
            density_curves_layers=d_layers,
            density_curves_model=data.get("density_curves_model", {}),
        )
        self.profiles_cache[stock_name] = prof
        return prof

    @staticmethod
    def _synthesize_3_sublayers(log_exp: np.ndarray, d_curves: np.ndarray) -> np.ndarray:
        """
        Stage 3 Sub-Layer Sensitometry:
        Decompose aggregate H&D curve into 3 sub-layers l in {fast, mid, slow}
        with sensitivity offsets Delta_h = [+0.45, 0.0, -0.45] dex and weights w = [0.25, 0.45, 0.30].
        """
        offsets = [0.45, 0.0, -0.45]
        weights = [0.25, 0.45, 0.30]
        layers = np.zeros((len(log_exp), 3, 3), dtype=np.float64)
        for l_idx, (dh, w) in enumerate(zip(offsets, weights)):
            for ch in range(3):
                layers[:, l_idx, ch] = w * np.interp(log_exp + dh, log_exp, d_curves[:, ch])
        return layers

    def _build_dichroic_filters(self) -> np.ndarray:
        """
        Build Y, M, C dichroic filter spectral transmittances/absorbances on 380-780 nm.
        Returns array of shape (81, 3) in [Cyan, Magenta, Yellow] order matching R, G, B absorption.
        """
        wl = self.wavelengths
        edges = [516.0, 500.0, 610.0, 607.0]
        transitions = [12.0, 8.0, 8.0, 8.0]
        dichroics = np.zeros((len(wl), 3), dtype=np.float64)
        # Yellow filter (absorbs blue < 516 nm)
        dichroics[:, 2] = 0.5 * scipy.special.erf((wl - edges[0]) / transitions[0]) + 0.5
        # Magenta filter (absorbs green 500..610 nm)
        m_low = -0.5 * scipy.special.erf((wl[wl <= 550] - edges[1]) / transitions[1]) + 0.5
        m_high = 0.5 * scipy.special.erf((wl[wl > 550] - edges[2]) / transitions[2]) + 0.5
        dichroics[wl <= 550, 1] = m_low
        dichroics[wl > 550, 1] = m_high
        # Cyan filter (absorbs red > 607 nm)
        dichroics[:, 0] = -0.5 * scipy.special.erf((wl - edges[3]) / transitions[3]) + 0.5
        return np.clip(dichroics, 1e-4, 1.0)


# ==============================================================================
# Build #009: Per-Film Native Latitude Stops, Curated Recommended Print Stocks,
# and Paper-Locked Optimal Enlarger Light Sources
# ==============================================================================

FILM_NATIVE_LATITUDE_STOPS: Dict[str, Dict[str, object]] = {
    "kodak_portra_800_push2": {
        "category": "C-41 Pushed (+2 EV)",
        "total_stops": 8.0,
        "ev_toe": -2.75,
        "ev_shoulder": 5.25,
        "is_wide_latitude": False,
        "recommended_print_stock": "kodak_portra_endura",
        "gallery_ra4_stock": "kodak_portra_endura",
        "recommendation_reason": (
            "Essential low-contrast optical portrait paper (gamma_G=1.89) under 3200K halogen "
            "to tame Push +2's steep negative gamma (0.65) into a moody editorial print."
        ),
    },
    "kodak_ektar_100": {
        "category": "C-41 Ultra-Fine High-Chroma",
        "total_stops": 9.0,
        "ev_toe": -3.50,
        "ev_shoulder": 5.50,
        "is_wide_latitude": False,
        "recommended_print_stock": "kodak_endura_premier",
        "gallery_ra4_stock": "kodak_endura_premier",
        "recommendation_reason": (
            "Pairs Ektar 100's slide-like landscape saturation and tight 9-stop contrast with "
            "Endura Premier exposed via narrow-band RGB solid-state lasers for maximum color purity."
        ),
    },
    "kodak_portra_800_push1": {
        "category": "C-41 Pushed (+1 EV)",
        "total_stops": 9.5,
        "ev_toe": -3.50,
        "ev_shoulder": 6.00,
        "is_wide_latitude": False,
        "recommended_print_stock": "kodak_portra_endura",
        "gallery_ra4_stock": "kodak_portra_endura",
        "recommendation_reason": (
            "Balances Push +1's elevated midtone contrast (gamma_G=0.57) using Portra Endura's "
            "gentle optical halogen highlight shoulder so skin tones remain natural."
        ),
    },
    "fujifilm_xtra_400": {
        "category": "C-41 Consumer Street",
        "total_stops": 9.5,
        "ev_toe": -3.75,
        "ev_shoulder": 5.75,
        "is_wide_latitude": False,
        "recommended_print_stock": "fujifilm_crystal_archive_typeii",
        "gallery_ra4_stock": "fujifilm_crystal_archive_typeii",
        "recommendation_reason": (
            "Authentic Fujifilm Superia + Frontier RGB Laser minilab recipe on Crystal Archive Type II; "
            "delivering crisp shadow snap and signature Fuji emerald greens and crimson reds."
        ),
    },
    "fujifilm_c200": {
        "category": "C-41 Consumer Daylight",
        "total_stops": 10.0,
        "ev_toe": -4.00,
        "ev_shoulder": 6.00,
        "is_wide_latitude": False,
        "recommended_print_stock": "fujifilm_crystal_archive_typeii",
        "gallery_ra4_stock": "fujifilm_crystal_archive_typeii",
        "recommendation_reason": (
            "Native Fujifilm consumer negative exposed onto Crystal Archive Type II with narrow-band "
            "465/532/638 nm lasers to eliminate dye cross-talk (+24.7% chroma purity)."
        ),
    },
    "kodak_gold_200": {
        "category": "C-41 Consumer Warm",
        "total_stops": 10.0,
        "ev_toe": -4.00,
        "ev_shoulder": 6.00,
        "is_wide_latitude": False,
        "recommended_print_stock": "kodak_ektacolor_edge",
        "gallery_ra4_stock": "kodak_ektacolor_edge",
        "recommendation_reason": (
            "Classic 1990s/2000s optical minilab pairing: Gold 200 printed through a 3200K halogen "
            "dichroic head onto Ektacolor Edge for nostalgic golden highlights and punchy contrast."
        ),
    },
    "kodak_ultramax_400": {
        "category": "C-41 Consumer All-Rounder",
        "total_stops": 10.5,
        "ev_toe": -4.25,
        "ev_shoulder": 6.25,
        "is_wide_latitude": False,
        "recommended_print_stock": "kodak_ektacolor_edge",
        "gallery_ra4_stock": "kodak_ektacolor_edge",
        "recommendation_reason": (
            "Authentic optical consumer paper match on Ektacolor Edge that accentuates Ultramax 400's "
            "cobalt skies and warm consumer skin rendition."
        ),
    },
    "kodak_portra_800": {
        "category": "C-41 Pro High-Speed",
        "total_stops": 11.5,
        "ev_toe": -4.50,
        "ev_shoulder": 7.00,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_endura_premier",
        "gallery_ra4_stock": "kodak_endura_premier",
        "recommendation_reason": (
            "Counteracts high-ISO base fog (D_min B=0.92) with narrow-band RGB laser exposure on "
            "Kodak Endura Premier for vibrant saturation and deep, clean shadow blacks."
        ),
    },
    "fujifilm_pro_400h": {
        "category": "C-41 Pro 4th-Cyan-Layer",
        "total_stops": 12.0,
        "ev_toe": -4.50,
        "ev_shoulder": 7.50,
        "is_wide_latitude": True,
        "recommended_print_stock": "fujifilm_crystal_archive_typeii",
        "gallery_ra4_stock": "fujifilm_crystal_archive_typeii",
        "recommendation_reason": (
            "Flagship wedding/portrait pairing: Pro 400H's 4th cyan layer + Frontier RGB Laser on "
            "Crystal Archive Type II unlocks luminous pastel mint, peach skin, and airy highlights."
        ),
    },
    "kodak_portra_160": {
        "category": "C-41 Pro Studio Portrait",
        "total_stops": 12.0,
        "ev_toe": -4.75,
        "ev_shoulder": 7.25,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_portra_endura",
        "gallery_ra4_stock": "kodak_portra_endura",
        "recommendation_reason": (
            "Soft portrait paper (gamma_G=1.89) under broadband 3200K optical halogen preserves "
            "Portra 160's ultra-smooth skin gradation and delicate studio highlight roll-off."
        ),
    },
    "kodak_portra_400": {
        "category": "C-41 Pro Wide-Stop",
        "total_stops": 12.5,
        "ev_toe": -5.00,
        "ev_shoulder": 7.50,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_endura_premier",
        "gallery_ra4_stock": "kodak_endura_premier",
        "recommendation_reason": (
            "Matches Portra 400's wide 12.5-stop latitude with Endura Premier's rich laser-exposed "
            "golden-hour chroma (C*_ab=39+) and wide-latitude highlight tone compression."
        ),
    },
    "kodak_verita_200d": {
        "category": "ECN-2 Soft Artistic",
        "total_stops": 13.0,
        "ev_toe": -5.25,
        "ev_shoulder": 7.75,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_portra_endura",
        "gallery_ra4_stock": "kodak_portra_endura",
        "recommendation_reason": (
            "Soft-contrast artistic stock (gamma_G=0.44) that blooms with organic warmth when "
            "printed optically onto Kodak Portra Endura portrait paper."
        ),
    },
    "kodak_vision3_50d": {
        "category": "ECN-2 Motion Picture Daylight",
        "total_stops": 13.5,
        "ev_toe": -5.50,
        "ev_shoulder": 8.00,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_2383",
        "gallery_ra4_stock": "kodak_supra_endura",
        "recommendation_reason": (
            "Ultra-fine grain 13.5-stop daylight cinema negative printed via Bell & Howell additive "
            "RGB light valves onto Kodak Vision 2383 for authentic Hollywood theatrical grading."
        ),
    },
    "kodak_vision3_250d": {
        "category": "ECN-2 Motion Picture Wide Daylight",
        "total_stops": 14.0,
        "ev_toe": -5.75,
        "ev_shoulder": 8.25,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_2383",
        "gallery_ra4_stock": "kodak_supra_endura",
        "recommendation_reason": (
            "Workhorse 14-stop daylight motion-picture negative paired with Kodak Vision 2383 "
            "(D_max=4.09 D) via additive RGB printer lights for effortless highlight retention."
        ),
    },
    "kodak_vision3_200t": {
        "category": "ECN-2 Motion Picture Studio Tungsten",
        "total_stops": 14.0,
        "ev_toe": -5.75,
        "ev_shoulder": 8.25,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_2383",
        "gallery_ra4_stock": "kodak_supra_endura",
        "recommendation_reason": (
            "Studio 3200K tungsten cinema negative matched to Vision 2383 additive RGB printer "
            "lights for rich theatrical shadow separation and clean tungsten neutrals."
        ),
    },
    "kodak_vision3_500t": {
        "category": "ECN-2 Motion Picture Max-Latitude Tungsten",
        "total_stops": 14.0,
        "ev_toe": -6.00,
        "ev_shoulder": 8.00,
        "is_wide_latitude": True,
        "recommended_print_stock": "kodak_2393",
        "gallery_ra4_stock": "kodak_endura_premier",
        "recommendation_reason": (
            "Pairs 500T's ultra-wide 14-stop latitude (gamma_G=0.39) with Kodak Vision Premier 2393 "
            "(D_max=5.54 D) via Bell & Howell additive RGB light valves for deep cinema blacks and vibrant chroma."
        ),
    },
}

# Paper-Locked Optimal Light Source Registry (eliminates suboptimal lamp/paper combinations)
PAPER_LOCKED_LIGHT_SOURCE: Dict[str, Dict[str, str]] = {
    "fujifilm_crystal_archive_typeii": {
        "light_source_id": "laser_rgb_465_532_638",
        "light_source_name": "Solid-State Narrow-Band RGB Laser (465 / 532 / 638 nm)",
        "enlarger_illuminant": "LASER-RGB",
        "rationale": "Engineered for Fujifilm Frontier laser minilabs; eliminates broad paper tail cross-talk (+24.7% chroma).",
    },
    "kodak_endura_premier": {
        "light_source_id": "laser_rgb_465_532_638",
        "light_source_name": "Solid-State Narrow-Band RGB Laser (465 / 532 / 638 nm)",
        "enlarger_illuminant": "LASER-RGB",
        "rationale": "Modern silver-halide dispersion formulated for Durst Lambda / Noritsu QSS digital laser exposure.",
    },
    "kodak_ultra_endura": {
        "light_source_id": "laser_rgb_465_532_638",
        "light_source_name": "Solid-State Narrow-Band RGB Laser (465 / 532 / 638 nm)",
        "enlarger_illuminant": "LASER-RGB",
        "rationale": "High-Dmax (3.08 D) commercial display paper optimized for narrow-band solid-state laser separation.",
    },
    "kodak_portra_endura": {
        "light_source_id": "optical_halogen_3200K",
        "light_source_name": "Broadband 3200K Tungsten-Halogen Dichroic Optical Enlarger",
        "enlarger_illuminant": "TH-KG3",
        "rationale": "Classic optical portrait paper (gamma_G=1.885); broadband halogen yields creamy skin-tone roll-off.",
    },
    "kodak_supra_endura": {
        "light_source_id": "optical_halogen_3200K",
        "light_source_name": "Broadband 3200K Tungsten-Halogen Dichroic Optical Enlarger",
        "enlarger_illuminant": "TH-KG3",
        "rationale": "Traditional optical darkroom paper balanced for continuous-spectrum tungsten-halogen filtration.",
    },
    "kodak_ektacolor_edge": {
        "light_source_id": "optical_halogen_3200K",
        "light_source_name": "Broadband 3200K Tungsten-Halogen Dichroic Optical Enlarger",
        "enlarger_illuminant": "TH-KG3",
        "rationale": "Classic optical minilab consumer paper balanced for 3200K halogen lamps and warm highlights.",
    },
    "kodak_2383": {
        "light_source_id": "cine_bell_howell_rgb",
        "light_source_name": "Bell & Howell Additive RGB Dichroic Light Valves (445 / 535 / 645 nm) + 5400K Xenon Projection",
        "enlarger_illuminant": "B&H-RGB",
        "rationale": "Motion-picture contact printer uses narrow-band additive RGB light valves to unmix ECN-2 dyes onto 2383.",
    },
    "kodak_2393": {
        "light_source_id": "cine_bell_howell_rgb",
        "light_source_name": "Bell & Howell Additive RGB Dichroic Light Valves (445 / 535 / 645 nm) + 5400K Xenon Projection",
        "enlarger_illuminant": "B&H-RGB",
        "rationale": "Premier theatrical print film (D_max=5.54 D) locked to Bell & Howell additive RGB printer head.",
    },
}


def get_film_latitude_spec(film_stock: str) -> Dict[str, object]:
    """Return the calibrated physical latitude & recommended print stock specification for a film stock."""
    key = film_stock.lower()
    if key in FILM_NATIVE_LATITUDE_STOPS:
        return FILM_NATIVE_LATITUDE_STOPS[key]
    return FILM_NATIVE_LATITUDE_STOPS["kodak_portra_400"]


def get_recommended_print_stock(film_stock: str, prefer_ra4_paper: bool = False) -> str:
    """Return the curated recommended print stock for the given negative film stock."""
    spec = get_film_latitude_spec(film_stock)
    if prefer_ra4_paper:
        return str(spec["gallery_ra4_stock"])
    return str(spec["recommended_print_stock"])


def get_locked_paper_light_source(print_stock: str) -> Dict[str, str]:
    """Return the locked optimal exposure light source specification for a print stock."""
    key = print_stock.lower()
    if key in PAPER_LOCKED_LIGHT_SOURCE:
        return PAPER_LOCKED_LIGHT_SOURCE[key]
    return PAPER_LOCKED_LIGHT_SOURCE["kodak_endura_premier"]


# Global lazy instance
_DB_INSTANCE: Optional[SpectralDatabase] = None


def get_db() -> SpectralDatabase:
    global _DB_INSTANCE
    if _DB_INSTANCE is None:
        _DB_INSTANCE = SpectralDatabase()
    return _DB_INSTANCE


