"""Roll stage of the Adaptive Tri-Chrome engine: scan light, film model and 3D inverse table, film ID, joint roll grey
line, separation, frame quality, metering, picture tools (tests carried over from the V4 research engine)."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import cv2
import pytest

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src" / "reversalforge"), str(ROOT / "src" / "colorforge")]
import adapt, bridge, film_id, frame, invert, scan, trichrome as T  # noqa: E402


def test_order_bug_fixed_helper_exists():
    """Problem 12: adapt.analyse calls _ensure_calibrated before picture_files."""
    assert hasattr(adapt, "_ensure_calibrated")
    import inspect
    src = inspect.getsource(adapt.analyse)
    assert src.index("_ensure_calibrated") < src.index("picture_files")


def test_white_led_matches_measured_light_exactly():
    ssf, _ = invert.camera_ssf("NEX-5R")
    target = np.array([0.095, 0.325, 0.243])
    I_spd, meta = invert.fit_light(ssf, target, model="white_led")
    assert I_spd.shape == (81,) and np.all(I_spd > 0)
    assert meta["ratio_error_log"] < 1e-8
    got = I_spd @ ssf
    got /= got[1]
    want = target / target[1]
    assert np.allclose(got, want, rtol=1e-6)


def test_analytic_jacobian_matches_finite_diff():
    ssf, _ = invert.camera_ssf("NEX-5R")
    I_spd, _ = invert.fit_light(ssf, [0.095, 0.325, 0.243], model="white_led")
    inv = invert.Inverter("kodak_ultramax_400", ssf, I_spd)
    d = np.array([0.4, 0.7, 1.1])
    _, J_an = inv._jac(d)
    eps = 1e-5
    J_fd = np.empty((3, 3))
    f0 = inv.forward(d)
    for k in range(3):
        dd = d.copy(); dd[k] += eps
        J_fd[:, k] = (inv.forward(dd) - f0) / eps
    assert np.allclose(J_an, J_fd, atol=1e-4)


def test_3d_inverse_lut_accuracy_and_speed():
    ssf, _ = invert.camera_ssf("NEX-5R")
    I_spd, _ = invert.fit_light(ssf, [0.095, 0.325, 0.243], model="white_led")
    inv = invert.Inverter("kodak_ultramax_400", ssf, I_spd)
    t0 = time.time()
    lut = inv.build_inverse_lut(n=21, d_max=3.0, reg=1e-4, dir_strength=0.0)
    assert time.time() - t0 < 2.0
    rng = np.random.default_rng(7)
    d_true = rng.uniform(0.1, 1.3, (500, 3))
    D = inv.forward(d_true).astype(np.float32)
    d_rec = inv.apply_lut(D, lut)
    assert np.median(np.abs(d_rec - d_true)) < 0.015


def test_film_id_confidence_and_fallback():
    ssf, _ = invert.camera_ssf("NEX-5R")
    I_spd, _ = invert.fit_light(ssf, [0.095, 0.325, 0.243], model="white_led")
    # Exact base_T of kodak_colorplus_200 should identify it or close sibling with high confidence
    inv_cp = invert.Inverter("kodak_colorplus_200", ssf, I_spd)
    res = film_id.identify_film(inv_cp.predicted_base_T(), ssf, I_spd)
    assert res["fallback"] is False
    assert res["confidence"] > 0.35
    assert res["top3"][0]["film_id"] == "kodak_colorplus_200"

    # Wild impossible base mask should trigger safe fallback to generic C-41
    res_bad = film_id.identify_film([0.9, 0.1, 0.9], ssf, I_spd)
    assert res_bad["fallback"] is True
    assert res_bad["film_id"] == film_id.FALLBACK_FILM


def test_joint_roll_recovers_curve_under_illuminant_variation():
    rng = np.random.default_rng(12)
    gamma_t = np.array([0.38, 0.52, 0.65])
    speed_t = np.array([0.90, 1.0, 1.25])
    axis = np.array([-0.55, 0.835])
    frames = []
    for fi in range(14):
        shift_a = rng.normal(0.0, 0.06)
        df = np.array([-shift_a * axis[0], 0.0, shift_a * axis[1]])  # along daylight locus
        H = 10.0 ** rng.uniform(-1.0, 1.2, (80, 100))
        D = np.stack([gamma_t[c] * np.log10(1.0 + speed_t[c] * H) for c in range(3)], -1)
        D = D + df[None, None, :] + rng.normal(0.0, 0.005, D.shape)
        frames.append(D.astype(np.float32))
    G, RB, V = T.grey_points(frames, min_px=50, step=1)
    sun = T.sun_ratio(G, RB, V, len(frames)) or [0.73, 1.0, 1.30]
    fb = T.frame_band_peaks(frames, min_px=30, step=1)
    res = T.fit_joint_roll(fb, 0.52, sun, illum_axis=axis)
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["rms"] < 0.04
    assert res["coverage_bands"] >= 6


def test_nonlinear_separation_keeps_grey_exact():
    ssf, _ = invert.camera_ssf("NEX-5R")
    I_spd, _ = invert.fit_light(ssf, [0.095, 0.325, 0.243], model="white_led")
    inv = invert.Inverter("kodak_ultramax_400", ssf, I_spd)
    lut = inv.build_inverse_lut(n=21, d_max=3.0, reg=T.NL_REG, dir_strength=T.DIR_STRENGTH)
    grey = dict(gamma=[0.38, 0.52, 0.65], speed=[0.92, 1.0, 1.15])
    g = np.linspace(0.05, 1.4, 30)
    H = 10.0 ** (g / 0.52) - 1.0
    D_grey = np.stack([grey["gamma"][c] * np.log10(1.0 + grey["speed"][c] * H) for c in range(3)], -1).astype(np.float32)
    E = T.separate_nonlinear(D_grey, inv, lut, grey, sep_strength=0.8, noise_sigma=0.01)
    assert np.allclose(E[:, 0], E[:, 1], atol=1e-3)
    assert np.allclose(E[:, 2], E[:, 1], atol=1e-3)


def test_assess_frame_quality_thin_leak_and_banner():
    # Healthy bold banner daylight frame (realistic luminance gradient) must NOT be flagged as light leak
    grad = np.linspace(0.15, 0.80, 360, dtype=np.float32)[None, :, None]
    day = np.repeat(grad, 240, axis=0) * np.ones((1, 1, 3), np.float32)
    day[160:, :, 0] += 0.28  # strong red banner
    day[160:, :, 2] -= 0.15
    q_day = T.assess_frame_quality(day)
    assert q_day["is_thin"] is False
    assert q_day["has_leak"] is False
    assert q_day["recoverable"] is True

    # Near-blank thin frame MUST be flagged as thin & unrecoverable
    blank = np.full((240, 360, 3), 0.02, np.float32)
    q_b = T.assess_frame_quality(blank)
    assert q_b["is_thin"] is True
    assert q_b["recoverable"] is False

    # Thin frame with strong spatial chroma gradient MUST be flagged as light leak
    leaked = np.full((240, 360, 3), 0.06, np.float32)
    xx = np.linspace(0, 1, 360, dtype=np.float32)[None, :]
    leaked[..., 0] += 0.55 * np.exp(-((xx - 0.15) / 0.15) ** 2)
    q_l = T.assess_frame_quality(leaked)
    assert q_l["is_thin"] is True
    assert q_l["has_leak"] is True


def test_adaptive_meter_deepens_mist_keeps_daylight():
    # Balanced high-contrast frame: adaptive == v1 closely
    H_bal = np.geomspace(0.01, 2.0, 200 * 300).reshape(200, 300, 1) * np.ones((1, 1, 3), np.float32)
    m0 = T.meter(H_bal, adaptive=False)
    m1 = T.meter(H_bal, adaptive=True)
    assert abs(m1["ev"] - m0["ev"]) / m0["ev"] < 0.05
    assert abs(m1["black"] - m0["black"]) < 0.01

    # Low-contrast misty frame: adaptive raises black gently & lifts contrast
    H_mist = np.random.default_rng(0).uniform(0.35, 0.95, (200, 300, 3)).astype(np.float32)
    mm0 = T.meter(H_mist, adaptive=False)
    mm1 = T.meter(H_mist, adaptive=True)
    assert mm1["black"] > mm0["black"]
    assert mm1["contrast"] > mm0["contrast"]


def test_um_scale_chroma_clean_preserves_resolution_and_determinism():
    rng = np.random.default_rng(5)
    D = np.full((240, 360, 3), 0.35, np.float32) + rng.normal(0, 0.02, (240, 360, 3)).astype(np.float32)
    c1 = frame.chroma_clean(D, density_aware=True)
    c2 = frame.chroma_clean(D, density_aware=True)
    assert c1.shape == D.shape
    assert np.array_equal(c1, c2)
    # Chroma noise must drop sharply
    in_c = (D[..., 0] - D.mean(-1)).std()
    out_c = (c1[..., 0] - c1.mean(-1)).std()
    assert out_c < 0.55 * in_c


def test_v3_reanchor_and_black_floor_cap():
    D = np.full((120, 160, 3), -0.15, np.float32)
    # Re-anchor from drifted per-frame base_T to roll median
    Dr = T.reanchor_base(D, [0.25, 0.11, 0.07], [0.31, 0.16, 0.11])
    assert Dr[0, 0, 1] > D[0, 0, 1] + 0.15
    # Black floor lift MUST be capped at max_lift=0.06 (no milky blacks on 0390/767 or 748!)
    _, fl = T.anchor_black_floor(D, base_measured=False, max_lift=0.06)
    assert abs(float(fl[1]) - 0.06) < 1e-4


def test_v3_spline_grey_curve_exact_neutral():
    sp = dict(G=[0.0, 0.2, 0.4, 0.6, 0.9, 1.5], R=[0.0, 0.14, 0.28, 0.42, 0.63, 1.05], B=[0.0, 0.21, 0.43, 0.72, 1.15, 1.92])
    grey = dict(gamma=[0.38, 0.52, 0.65], speed=[0.9, 1.0, 1.1], spline=sp)
    M = np.eye(3, dtype=np.float32)
    g_test = np.linspace(0.05, 1.1, 20)
    D_g = T.eval_grey_curve(g_test, grey).astype(np.float32)
    E = T.separate(D_g, M, grey)
    assert np.allclose(E[:, 0], E[:, 1], atol=1e-3)
    assert np.allclose(E[:, 2], E[:, 1], atol=1e-3)


def test_detect_cinema_xpro_isolates_roll_0390():
    # Roll 551 (Fujifilm 400): base_B/R = 0.318 -> False
    r551 = film_id.detect_cinema_xpro([0.2758, 0.1294, 0.0877], kink_rms=0.0255)
    assert r551["is_cinema_xpro"] is False and r551["recommended_mode"] == "print"
    # Roll 0384 (ColorPlus 200): base_B/R = 0.295, kink_rms = 0.0113 -> False
    r384 = film_id.detect_cinema_xpro([0.3397, 0.1609, 0.1002], kink_rms=0.0113)
    assert r384["is_cinema_xpro"] is False and r384["recommended_mode"] == "print"
    # Roll 0390 (Vision3 50D in C-41): base_B/R = 0.344, kink_rms = 0.0158 -> True
    r390 = film_id.detect_cinema_xpro([0.3115, 0.1597, 0.1071], kink_rms=0.0158)
    assert r390["is_cinema_xpro"] is True
    assert r390["recommended_film"] == "kodak_vision3_50d"
    assert r390["recommended_mode"] == "cinema_graded"


def test_roll_dmin_calibration_removes_base_fog_offset():
    rng = np.random.default_rng(42)
    true_offset = np.array([-0.10, -0.10, -0.06], dtype=np.float32)
    frames = []
    for fi in range(12):
        # Mix of dark-containing frames and brighter frames shifted by synthetic plastic-base/fog offset
        lo = 0.0 if fi < 5 else 0.08
        ramp = rng.uniform(lo, 0.85, (100, 120, 1)).astype(np.float32)
        D = np.repeat(ramp, 3, axis=-1) + true_offset[None, None, :] + rng.normal(0.0, 0.004, (100, 120, 3)).astype(np.float32)
        frames.append(D)
    est = T.estimate_roll_dmin(frames)
    assert est.shape == (3,) and np.isfinite(est).all()
    assert np.allclose(est, true_offset, atol=0.015)
    # anchor_black_floor with roll_dmin_applied=True must NOT realign channel offsets
    D_test = np.full((80, 100, 3), [0.01, 0.02, 0.06], dtype=np.float32)
    _, fl = T.anchor_black_floor(D_test, base_measured=False, roll_dmin_applied=True)
    assert np.allclose(fl, 0.0, atol=1e-6)


def test_negaforge_keeps_reversalforge_films():
    """App order ReversalForge -> NegaForge -> ReversalForge (2026-12-21): loading NegaForge's studio must keep the shared spectral
    database, or ReversalForge's own films (bridge.LOCAL_PROFILES) are lost and a frame read as one of them fails."""
    import importlib
    import dispe_engine.spectral_data as SD
    db0 = SD.get_db(); importlib.import_module("nstudio")
    assert SD.get_db() is db0
    for p in bridge.LOCAL_PROFILES.glob("*.json"):
        assert SD.get_db().load_profile(p.stem) is not None
