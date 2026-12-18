"""ReversalForge engine parts: film model, light field, dust repair, frame and colour-noise tools."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src" / "reversalforge"))
import bridge  # noqa: E402
import dust, frame, invert, rstudio, scan  # noqa: E402

FILM = "kodak_vision3_50d"


def _inverter():
    ssf, _ = invert.camera_ssf("NEX-5R"); I, fit = invert.fit_light(ssf, [0.0385, 0.1318, 0.0984]); return invert.Inverter(FILM, ssf, I), fit


def test_light_fit_meets_measured_ratios():
    _, fit = _inverter(); assert fit["ratio_error_log"] < 1e-6


def test_film_model_base_is_zero_and_dyes_add_density():
    inv, _ = _inverter(); assert np.allclose(inv.forward(np.zeros(3)), 0, atol=1e-9)  # base + fog is zero scan density: the orange mask is gone
    J = inv._jac(np.full(3, 0.5))[1]; assert (np.diag(J) > 0).all() and (np.argmax(J, 0) == np.arange(3)).all()  # each dye darkens its own channel most


def test_studio_defaults_are_the_three_channel_engine():
    assert set(rstudio.PHYSICS_DEFAULTS) >= {"kind", "film"} and rstudio.PHYSICS_DEFAULTS["kind"] == "auto" and "output" not in rstudio.ADJUST_DEFAULTS


def test_light_field_and_scan_density():
    cal = dict(light_centre=[0.04, 0.13, 0.10], base_T=[0.5, 0.4, 0.3], field=[0.05, -0.03, 0.02, 0.01])
    f = scan.light_field(cal, (40, 60)); assert abs(f[20, 30] - 1) < 0.03 and f[0, -1] > f[0, 0]
    rgb = (np.array(cal["light_centre"]) * np.array(cal["base_T"]))[None, None] * f[..., None]
    assert np.abs(scan.scan_density(rgb.astype(np.float32), cal)).max() < 1e-5  # unexposed film reads zero everywhere, despite the uneven light


def test_dust_repair_only_inside_mask_and_finds_a_speck():
    rng = np.random.default_rng(0); D = (0.4 + 0.02 * rng.standard_normal((400, 400, 3))).astype(np.float32)
    D[200:205, 200:205] += 0.6  # a grey speck of dust
    m, rep = dust.detect(D); assert m[202, 202] and rep["specks"] >= 1 and m.mean() < 0.01
    R = dust.repair(D, m); assert np.array_equal(R[m == 0], D[m == 0]) and abs(float(R[202, 202].mean()) - 0.4) < 0.1


def test_frame_box_finds_edges_and_keeps_picture_edges():
    D = np.full((400, 600, 3), 0.02, np.float32); D[40:370, 50:560] = 0.8   # base around a picture
    D[40:370, 300:560] = 1.4                                                  # a building's edge inside the picture
    y0, y1, x0, x1 = frame.frame_box(D, (400, 600)); assert 40 <= y0 < 50 and 360 < y1 <= 370 and 50 <= x0 < 60 and 550 < x1 <= 560


def test_orient_round_trip():
    a = np.arange(24).reshape(4, 6); b = frame.orient(a, True, 1)
    assert b.shape == (6, 4) and np.array_equal(frame.orient(b, True, 1, inverse=True), a)


def test_chroma_clean_keeps_neutral_and_local_colour():
    rng = np.random.default_rng(3); D = (np.array([0.5, 0.7, 0.9]) + 0.05 * rng.standard_normal((200, 200, 3))).astype(np.float32)
    C = frame.chroma_clean(D); assert np.allclose(C.mean(-1), D.mean(-1), atol=1e-5)
    assert np.abs(C.mean((0, 1)) - D.mean((0, 1))).max() < 1e-3 and (C - C.mean(-1, keepdims=True)).std((0, 1)).max() < 0.5 * (D - D.mean(-1, keepdims=True)).std((0, 1)).min()


def test_sharpen_neutral_adds_no_colour():
    D = np.random.default_rng(4).uniform(0.2, 1.2, (64, 64, 3)).astype(np.float32); S = frame.sharpen_neutral(D, 0.6, 1.2)
    assert np.allclose(S - S.mean(-1, keepdims=True), D - D.mean(-1, keepdims=True), atol=1e-6)
