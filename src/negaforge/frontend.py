"""NegaForge front end: ColorForge's raw path (ingest.py: PMRID mosaic denoise, lens correction, the DNG's own colour data, the
Redmi profile) feeding the DISPE engine.

The engine expects un-white-balanced camera RGB of a camera whose spectral sensitivity it knows. A phone is not in its database,
so as delivered it treats any phone as the 28-camera mean (its "bridge") and ignores the DNG's colour data. Here the scene that
ColorForge has decoded with the DNG's own matrices (scene-linear BT.2020, white adapted to D65) is expressed in that bridge camera
under the scene's own light: a 3x3 fitted, for that light, over 190 measured surface spectra plus a neutral (scene colours as
ColorForge would deliver them -> the bridge camera's raw under the same light, on the engine's own scale). The light's CCT and Duv
(from the DNG's AsShotNeutral, as ColorForge reads it) go to the engine, so its two white-balance modes act as designed: adapted
(beta 1) discounts the light, film-native (beta 0) lets the daylight film see it.
Precision on spectra (research/analysis/negaforge/frontend_test.py) is the measure of this step.
"""
import numpy as np
import colour

from dispe_engine.spectral_data import get_db

BRIDGE = "Reference_PCA_Standard_Bridge"
_CACHE = {}


def light_from_report(rep):
    """Scene light CCT and Duv from ColorForge's capture report (DNG AsShotNeutral white point); 5500 K neutral if absent."""
    c = (rep or {}).get("colour") or {}; xy = c.get("white_xy")
    if xy is None:
        return 5500.0, 0.0
    cct, duv = colour.temperature.uv_to_CCT(colour.xy_to_UCS_uv(np.array(xy, float)), "Ohno 2013"); return float(np.clip(cct, 2000, 12000)), float(np.clip(duv, -0.03, 0.03))


def bridge_matrix(cct, duv):
    """CF-Scene BT.2020 (white adapted to D65) -> bridge camera raw under the scene light (engine scale, green of a white = 1)."""
    key = (round(cct), round(duv, 4))
    if key not in _CACHE:
        db = get_db(); C, _ = db.get_camera_sensitivity(BRIDGE); wl = db.wavelengths; shape = colour.SpectralShape(float(wl[0]), float(wl[-1]), float(wl[1] - wl[0])); cmf = db.cie_xyz_cmfs
        R = colour.characterisation.read_training_data_rawtoaces_v1().copy().align(shape).values; R = np.c_[R, np.full(len(wl), 0.18)]
        I = db.reconstruct_scene_illuminant(cct, duv); E = (R * I[:, None]).T
        XYZ = E @ cmf / (I @ cmf[:, 1]); wp = (I @ cmf) / (I @ cmf[:, 1]); d65 = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"])
        rgb = colour.XYZ_to_RGB(colour.adaptation.chromatic_adaptation_VonKries(XYZ, wp, d65, "Bradford"), colour.RGB_COLOURSPACES["ITU-R BT.2020"], apply_cctf_encoding=False)
        cam = E @ (C / C.sum(0)); cam = cam / (I @ (C / C.sum(0)))[1]  # the engine's raw scale (its own chart generator uses C / sum C)
        M = np.linalg.lstsq(rgb, cam, rcond=None)[0].T
        w = (I @ (C / C.sum(0))); w = w / w[1]; M = M * (w / (M @ np.ones(3)))[:, None]  # a white stays exactly the light's colour
        _CACHE[key] = M
    return _CACHE[key]


def light_from_camera_raw(path):
    """Scene light white point of a camera raw: the as-shot balance makes the light neutral, so the light's camera response is 1 / wb,
    and LibRaw's camera matrix (XYZ -> camera) gives its XYZ. Returns CCT, Duv (5500 K if the file has no usable data)."""
    import rawpy
    try:
        with rawpy.imread(str(path)) as r:
            A = np.asarray(r.rgb_xyz_matrix, float)[:3, :3]; shot = np.asarray(r.camera_whitebalance, float)[:3]
    except Exception:  # not a raw file (JPEG, JPEG XL, TIFF...): the picture is already white balanced, so the film sees it as daylight
        return 5500.0, 0.0
    if not np.abs(A).sum() or not (shot > 0).all():
        return 5500.0, 0.0
    XYZ = np.linalg.solve(A, 1.0 / shot)
    return light_from_report(dict(colour=dict(white_xy=colour.XYZ_to_xy(XYZ).tolist())))


def scene_to_engine_raw(scene, rep, path=None):
    """CF-Scene (H, W, 3, BT.2020, white D65) -> engine raw (bridge camera, scene light kept), plus the light's CCT and Duv.
    DNG files carry the light in the report; for other camera raws it is read from the file (light_from_camera_raw)."""
    if not ((rep or {}).get("colour") or {}).get("white_xy") and path is not None:
        cct, duv = light_from_camera_raw(path)
    else:
        cct, duv = light_from_report(rep)
    M = bridge_matrix(cct, duv)
    raw = np.einsum("...k,jk->...j", np.asarray(scene, np.float64), M)
    return np.maximum(raw, 0.0), cct, duv


# ---- camera raw with a measured spectral sensitivity: no colour matrix at all
import re as _re


def _norm(s):
    return _re.sub(r"[^a-z0-9]", "", (s or "").lower().replace("eos", "").replace("canon", "").replace("nikon", "").replace("corporation", "").replace("pentax", "").replace("olympus", "").replace("sony", "").replace("ricoh", ""))


def measured_camera(make, model):
    """The engine database's measured camera for this make and model, matched exactly after normalising names; None otherwise.
    (The engine's own matcher falls back to Nikon D700 for any unknown camera and matches substrings, so it is not used.)"""
    want = _norm(model)
    for name in get_db().list_cameras():
        if "_" in name and _norm(name.split("_", 1)[1]) == want and (make or "").lower()[:3] in name.lower():
            return name
    return None


def scene_light_from_wb(shot, day, C):
    """Scene light CCT and Duv from the camera's as-shot balance relative to its daylight balance. LibRaw's daylight balance is
    computed for a D65 white (dcraw convention: pre_mul from the camera matrix and sRGB white), so the scene light's camera response
    is (day / shot) x (D65 . C). Both channel ratios (R/G, B/G) are matched over CCT 2000-12000 K and Duv -0.02..0.02."""
    db = get_db(); I65 = colour.SDS_ILLUMINANTS["D65"].copy().align(colour.SpectralShape(380, 780, 5)).values
    target = (day / shot) * (I65 @ C); target = np.log(target / target[1])
    best = (1e9, 5500.0, 0.0)
    for T in np.geomspace(2000, 12000, 120):
        for d in np.linspace(-0.02, 0.02, 21):
            r = db.reconstruct_scene_illuminant(float(T), float(d)) @ C; e = float(np.sum((np.log(r / r[1]) - target)[[0, 2]] ** 2))
            if e < best[0]:
                best = (e, float(T), float(d))
    return best[1], best[2], best[0] ** 0.5


def camera_to_engine_raw(scene, rep, path, camera):
    """For a camera with a measured sensitivity C: undo ColorForge's LibRaw matrix and white balance exactly (denoise and lens
    correction stay applied), then put each channel on the engine's spectral scale with the camera's own daylight balance, which
    LibRaw computes for D65: channel gain s satisfies daylight_wb = 1 / (s . (I_D65 . C)), so raw_engine = native * daylight_wb *
    (I_D65 . C) / sum(C). The scene light comes from the as-shot balance (scene_light_from_wb). Returns raw, CCT, Duv."""
    import rawpy, camera_raw, cf_dng
    db = get_db(); C, _ = db.get_camera_sensitivity(camera); I65 = colour.SDS_ILLUMINANTS["D65"].copy().align(colour.SpectralShape(380, 780, 5)).values
    with rawpy.imread(str(path)) as r:
        M, wb = camera_raw.camera_to_xyz(r); day = np.asarray(r.daylight_whitebalance, float)[:3]; shot = np.asarray(r.camera_whitebalance, float)[:3]
    if not (day > 0).all():
        raise ValueError("no daylight white balance for this camera in LibRaw")
    native = np.einsum("...k,jk->...j", np.asarray(scene, np.float64), np.linalg.inv(cf_dng.XYZ_TO_BT2020 @ M)) / wb[None, None, :]
    gain = day * (I65 @ C) / C.sum(0); gain = gain / gain[1]
    cct, duv, fit = scene_light_from_wb(shot if (shot > 0).all() else day, day, C)
    return np.maximum(native * gain[None, None, :], 0.0), cct, duv


# ---- NegaForge defaults (user decisions 2026-11-09): the film's own dynamic range and the film's own white balance
DEFAULTS = dict(latitude_mode="film_native_stops",  # the film's native latitude; "keep_raw_stops" (the engine's default) is the opt-in original-stops mode
                beta_adaptation=0.0)                # film-native white balance: the film sees the scene light as it is; 1.0 = auto (adapted) white balance


def negative_config(film_stock, cct, duv, camera_name=BRIDGE, **overrides):
    """The engine's NegativeConfig with NegaForge's defaults; any field can be overridden (e.g. beta_adaptation=1.0 for auto white balance)."""
    from dispe_engine.pipeline import NegativeConfig
    return NegativeConfig(camera_name=camera_name, film_stock=film_stock, scene_cct=cct, scene_tint=duv, **{**DEFAULTS, **overrides})
