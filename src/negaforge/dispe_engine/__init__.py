"""
Dual-Illuminant Spectral-Photochemical Emulation (DISPE) Engine (Build #010), vendored into ColorForge for NegaForge.

ColorForge change (2026-11-08), the only edit to this package: the original __init__ imported a module that does not
exist (`spectral_db`) and names that are not defined, so the package could not be imported. This file now exports the
names that the modules actually define. No engine code or calibration constant was changed.
Data in ../data are spektrafilm profiles (CC BY-SA 4.0) and ssf-data cameras (CC BY-NC-SA 4.0): private, never published.
"""

__version__ = "1.10.0"

from .spectral_data import (
    SpectralDatabase,
    FilmOrPaperProfile,
    get_db,
    WAVELENGTHS,
    DELTA_LAMBDA,
    FILM_NATIVE_LATITUDE_STOPS,
    PAPER_LOCKED_LIGHT_SOURCE,
    get_film_latitude_spec,
    get_recommended_print_stock,
    get_locked_paper_light_source,
)
from .raw_loader import (
    SENSOR_TIER_SPECS,
    detect_sensor_tier,
    denoise_linear_raw_sensor,
    condition_sensor_bitdepth_and_dr,
    simulate_sensor_tier_capture,
    load_real_raw_file,
    estimate_cct_from_raw_wb,
    generate_calibrated_colorchecker_14stop_raw,
)
from .upsampling import (
    get_middle_standard_bridge_sensitivity,
    compute_camera_to_bridge_matrix,
    lift_raw_to_film_exposure,
)
from .pipeline import (
    NegativeConfig,
    PrintConfig,
    develop_c41_negative,
    apply_stage7_darkroom_ra4_print,
)
