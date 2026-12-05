"""ChromeForge v2 (Proposals A-G, merged 2026-11-30): physics invariants and the Real Film Texture switch.
Ported from the proposal's own tests. Run: env\\cf\\python.exe -m pytest tests -q"""
import json
import sys
from pathlib import Path

import colour
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "chromeforge")]
import film  # noqa: E402
import first_developer_pde as pde  # noqa: E402
import grain  # noqa: E402
import output  # noqa: E402
import physical_grain as pg  # noqa: E402
import scanner_optics as so  # noqa: E402
import spectral_exposure as se  # noqa: E402
import viewing_optics as vo  # noqa: E402


@pytest.fixture(scope="module")
def k64():
    return film.Stock(ROOT / "data" / "stocks" / "kodachrome_64.cfstock.json")


def test_scanner_monte_carlo_data():
    sc = json.loads((ROOT / "data" / "chromeforge" / "scanner_mc.json").read_text())
    assert abs(sc["E6"]["h_scan_mtf"][0] - 1.0) < 1e-6
    assert sc["E6"]["near_scatter_fraction_lt35um"] > 0.01 and sc["E6"]["plastic_skirt_fraction_ge35um"] > 0.0002


def test_a_spectral_exposure_grey_and_metamerism(k64):
    illum = film.daylight(5500); tbl = se.build_table(k64, illum)
    grey = np.full((16, 16, 3), 0.18, np.float32)
    assert np.abs(se.scene_to_logH(grey, tbl, k64) - film.scene_to_logH(grey, tbl["M"], k64)).max() < 1e-5  # greys unchanged
    R_cc = np.column_stack([sd.copy().align(film.SHAPE).values for sd in colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"].values()])
    wp = (illum @ film.CMF) / (illum @ film.CMF)[1]; XYZ = (R_cc * illum[:, None]).T @ film.CMF
    rgb = (colour.adaptation.chromatic_adaptation_VonKries(XYZ / (illum @ film.CMF)[1], wp, film.D65, "Bradford") @ film.XYZ_TO_BT2020.T).astype(np.float32)
    grey_E = (np.full(len(film.WL), 0.18) * illum) @ k64.sens
    lh_ex = np.log10(np.maximum(((R_cc * illum[:, None]).T @ k64.sens) / grey_E[None, :], 1e-6)) + np.log10(10.0 / k64.iso)
    rms = lambda lh: float(np.sqrt(((lh - lh_ex) ** 2).mean(0)[0]))
    r3 = rms(film.scene_to_logH(rgb[None], tbl["M"], k64)[0]); rs = rms(se.scene_to_logH(rgb[None], tbl, k64)[0])
    assert rs < r3 * 0.6 and rs < 0.05  # out of sample: red layer error well below the 3x3 matrix


@pytest.mark.parametrize("texture", [False, True])
def test_b_pde_grey_invariance_and_k64_mtf(k64, texture):
    prm = pde.build_params(k64, texture=texture)
    for lh in np.linspace(-2.0, 0.2, 5):
        g = np.full((32, 32, 3), lh, np.float32); assert np.abs(pde.apply(k64, g, prm, 8.82)[0] - g).max() < 1e-4
    e55 = ROOT / "data" / "kodak_e55"
    if not e55.exists():
        pytest.skip("no E-55 MTF data")
    d = np.loadtxt(next(e55.glob("e88-2009_06_p4_MTF_*.csv")), delimiter=",", skiprows=1)
    W = 4096; pitch = 36000.0 / W; xs = np.arange(W) * pitch / 1000.0; lh0 = float(np.interp(1.0, k64.D[::-1, 1], k64.loge[::-1])); prm = dict(prm, halation=(0.0, 0.0, 0.0))
    for v in (5, 10, 20, 35):
        ve = round(v * xs[-1]) / (W * pitch / 1000.0)
        L = np.zeros((16, W, 3), np.float32) + (lh0 + 0.004 * np.sin(2 * np.pi * ve * xs))[None, :, None]
        row = pde.apply(k64, L, prm, pitch)[0][8, W // 4:3 * W // 4, 1]
        assert abs(float((row.max() - row.min()) / 0.008) - np.interp(ve, d[:, 0], d[:, 1] / 100.0)) <= 0.055


def test_b_tir_and_film_resolution(k64):
    h = pde.tir_halation_transfer(np.linspace(0.0, 0.08, 128).astype(np.float32), 230.0, 42.0)
    assert abs(float(h[0]) - 1.0) < 1e-5 and h.min() > -0.5
    on = pde.build_params(k64, texture=True); assert 0.03 < float(pde.linearized_mtf(k64, on, [80.0])[0]) < 0.25
    px, f10 = pde.film_resolution(k64, on)
    assert 40 < f10 < 120 and px == round(2 * f10 * 36)  # a slide resolves a few thousand pixels across, not tens of thousands


def test_c_physical_grain_rms_shadows_seed(k64):
    v_k = grain.unit_visual_density(k64, film.CMF[:, 1], colour.sd_blackbody(3200, film.SHAPE).values); upx = 8.82
    a_ref = np.array([float(np.interp(1.0, k64.D[::-1, 1], k64.amounts[::-1, c])) for c in range(3)])
    lh = np.array([np.interp(a_ref[c], k64.amounts[::-1, c], k64.loge[::-1]) for c in range(3)], np.float32)
    g = pg.apply(k64, np.zeros((512, 512, 3), np.float32) + lh, upx, v_k, strength=1.0, seed=1)
    amt = np.stack([np.interp(g[..., c], k64.loge, k64.amounts[:, c]) for c in range(3)], -1) - a_ref
    r = 24.0 / upx; R = int(r) + 2; yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; disc = ((xx ** 2 + yy ** 2) <= r * r).astype(np.float32); disc /= disc.sum()
    rms = float(cv2.filter2D((amt @ v_k).astype(np.float32), -1, disc)[R:-R, R:-R].std() * 1000.0)
    assert abs(rms / k64.rms - 1.0) < 0.15  # 48 um aperture RMS = the sheet's
    a_hi = np.array([float(np.interp(3.1, k64.D[::-1, 1], k64.amounts[::-1, c])) for c in range(3)])
    p_hi = np.zeros((128, 128, 3), np.float32) + np.array([np.interp(a_hi[c], k64.amounts[::-1, c], k64.loge[::-1]) for c in range(3)], np.float32)
    g_hi = pg.apply(k64, p_hi, upx, v_k, strength=1.0, seed=2)
    assert float((g_hi - p_hi).std()) > 0.01 and np.allclose(g_hi, pg.apply(k64, p_hi, upx, v_k, strength=1.0, seed=2))


def test_e_constant_hue_gamut_projector_filters():
    p3 = np.array([[1.25, 0.92, -0.08], [1.30, 0.04, -0.05]], np.float32)
    def hue(rgb):
        lms = np.maximum(rgb.astype(np.float64), -0.3) @ output.P3_TO_LMS_OK.T; ok = np.cbrt(lms) @ output.LMS_TO_OKLAB.T
        return np.degrees(np.arctan2(ok[:, 2], ok[:, 1])) % 360.0
    c = output.compress_gamut_constant_hue(p3)
    assert c.min() >= 0.0 and c.max() <= 1.0 and np.abs(((hue(c) - hue(p3) + 180.0) % 360.0) - 180.0).max() < 0.5
    dark = np.full((64, 64, 3), 0.02, np.float32); bright = dark.copy(); bright[16:48, 16:48] = 0.85
    assert float(vo.apply_projector_optics(bright)[2, 2, 1]) > float(vo.apply_projector_optics(dark)[2, 2, 1])  # room flare grows with the frame


def test_f_e100d_vector_stock():
    st = film.Stock(ROOT / "data" / "stocks" / "ektachrome_100d_sheet.cfstock.json")
    assert abs(float(np.interp(1.0, st.D[::-1, 1], st.loge[::-1])) - (1.07 - np.log10(st.iso))) < 0.15
    assert (st.D[0] > 2.5).all() and (st.D[-1] < 0.35).all() and abs(st.rms - 12.9) < 0.05


def test_g_scanner_range_scatter_meter(k64):
    slut = so.bake_scanner_lut(k64); evs = np.array([-3.0, 0.0, 2.2, 2.8], np.float32)
    lh = np.stack([np.log10(10.0 / k64.iso) + evs * np.log10(2.0)] * 3, -1)[None].astype(np.float32)
    y = film.apply_lut_cpu(lh, slut, "bt2020")[0] @ np.array([0.2627, 0.6780, 0.0593])
    assert y[0] <= 0.005 and 0.14 < y[1] < 0.22 and y[2] >= 0.90 and y[3] >= 1.05  # ~5.2 stops of slide
    assert np.abs(so.apply_lut(lh, slut) - film.apply_lut_cpu(lh, slut, "bt2020")).max() < 1e-4
    flat = np.full((64, 64, 3), 0.25, np.float32)
    assert np.abs(so.scan_scatter(flat, "E-6", 5.0, scale=1.0) - so.scan_scatter(flat, "E-6", 5.0, scale=0.0)).max() < 2e-3  # energy kept
    dark = np.full((64, 64, 3), 0.002, np.float32); spot = dark.copy(); spot[20:44, 20:44] = 1.35
    assert float(so.scan_scatter(spot, "E-6", 5.0)[10, 32, 1]) > float(so.scan_scatter(dark, "E-6", 5.0)[10, 32, 1]) + 0.001  # bloom in the base
    scene = np.full((64, 64, 3), 0.18, np.float32); hi = scene.copy(); hi[0:12, 0:12] = 20.0
    ev1, _ = so.slide_meter_exposure(scene, k64); ev2, _ = so.slide_meter_exposure(hi, k64); ev_auto, _ = film.auto_exposure(hi, k64)
    assert abs(ev1 - ev2) < 0.20 and ev2 > ev_auto + 0.8  # no highlight pull-down


def test_real_film_texture_resolution(monkeypatch):
    """Switch off: output = input size. On: reduced to the film's resolution (user decision 2026-11-30)."""
    import studio
    S = studio.Studio.__new__(studio.Studio); S.status = lambda **k: None; S.film_data = {}; S.gpu = None; S.lock = None; S.use("k14")
    rng = np.random.default_rng(0); s = studio.Session("x"); s.scene = (rng.uniform(0.02, 0.6, (900, 8000, 3))).astype(np.float32); s.rep = {}; s.input_s = 0.0
    s.small = cv2.resize(s.scene, (1600, 180), interpolation=cv2.INTER_AREA); s.ev_stock = None; S.current = s
    base = dict(studio.PHYSICS_DEFAULTS, grain=0.0, deblur=False)
    S.run_physics(s, dict(base, real_film_texture=False)); assert s.logH.shape[:2] == (900, 8000) and s.ev_stock[1] == "auto" and s.res is None
    S.run_physics(s, dict(base, real_film_texture=True)); px = s.res["film_px_long"]
    assert s.logH.shape[1] == px < 8000 and s.ev_stock[1] == "slide_meter" and S.view_name({}) == "scanner"
    out = S.develop(s.small_logH, dict(studio.ADJUST_DEFAULTS)); assert out.min() >= 0.0 and out.max() <= 1.0 + 1e-6
