"""Film-stage tests: datasheet round trip, LUT accuracy, GPU == CPU. Run: env\\cf\\python.exe -m pytest tests -q"""
import sys
from pathlib import Path

import colour
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "chromeforge")]
import film  # noqa: E402
from densitometry import status_a  # noqa: E402


@pytest.fixture(scope="module")
def k64():
    st = film.Stock(ROOT / "data" / "stocks" / "kodachrome_64.cfstock.json")
    view = colour.sd_blackbody(3200, film.SHAPE).values
    return st, view, film.bake_lut(st, view)


def test_neutral_step_wedge_matches_datasheet(k64):
    """Equal log H in all layers (the datasheet's neutral exposure) must reproduce Kodak's Status A curves."""
    st, view, _ = k64
    m = (st.loge > -2.4) & (st.loge < 0.4)  # drawn range
    logH = np.repeat(st.loge[m, None], 3, 1)
    _, sd = film.render_exact(logH, st, view)
    err = np.abs(status_a(sd) - st.D[m])
    assert err.mean() <= 0.05 and err.max() <= 0.05, f"mean {err.mean():.4f} max {err.max():.4f}"


def test_lut_matches_exact(k64):
    st, view, lut = k64
    rng = np.random.default_rng(0); logH = rng.uniform(-2.6, 0.6, (4000, 3))
    exact, _ = film.render_exact(logH, st, view)
    approx = film.apply_lut_cpu(logH.astype(np.float32), lut)
    lab = lambda rgb: colour.XYZ_to_Lab(np.clip(rgb, 0, None) @ np.linalg.inv(film.XYZ_TO_BT709).T, colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"])
    de = colour.delta_E(lab(exact), lab(approx), method="CIE 2000")
    assert np.percentile(de, 99) < 0.5, f"p99 dE00 {np.percentile(de, 99):.3f}"


def test_acutance_reproduces_datasheet_mtf():
    """Sine targets of log H at datasheet frequencies (sized in um on a 36 mm frame) -> response within +-0.05."""
    if not (ROOT / "data" / "kodak_e55").exists():
        pytest.skip("digitised sheet curves are not in the public copy")
    import acutance
    p = acutance.KODACHROME_64; W = 4096; pitch = acutance.um_per_px((64, W))
    d = np.loadtxt(next((ROOT / "data" / "kodak_e55").glob("e88-2009_06_p4_MTF_*.csv")), delimiter=",", skiprows=1)
    xs = np.arange(W) * pitch / 1000.0  # mm
    for v, r in d[:: max(1, len(d) // 12)]:
        if v > 0.8 * 500 / pitch:  # below 80 % of Nyquist
            continue
        k = round(v * xs[-1]); v_exact = k / (W * pitch / 1000.0)  # whole cycles across the frame: no wrap error
        logH = np.zeros((64, W, 3), np.float32) + (-0.7 + 0.01 * np.sin(2 * np.pi * v_exact * xs))[None, :, None]
        out = acutance.apply(logH, p)
        resp = (out[32, W // 4:3 * W // 4, 1].max() - out[32, W // 4:3 * W // 4, 1].min()) / 0.02
        assert abs(resp - np.interp(v_exact, d[:, 0], d[:, 1] / 100)) <= 0.05, f"{v_exact:.1f} c/mm: {resp:.3f}"


def test_acutance2_small_signal_matches_kodak_mtf(k64):
    """Nonlinear v2 chain, small sine of log H at the reference density, green layer: response within +-0.05 of Kodak."""
    if not (ROOT / "data" / "kodak_e55").exists():
        pytest.skip("digitised sheet curves are not in the public copy")
    import acutance2
    st, _, _ = k64; p = dict(acutance2.KODACHROME_64, halation=(0, 0, 0)); W = 4096; pitch = 36000 / W
    d = np.loadtxt(next((ROOT / "data" / "kodak_e55").glob("e88-2009_06_p4_MTF_*.csv")), delimiter=",", skiprows=1)
    lh0 = float(np.interp(p["ref_density"], st.D[::-1, 1], st.loge[::-1])); xs = np.arange(W) * pitch / 1000.0
    for v, r in d[:: max(1, len(d) // 10)]:
        if v > 0.8 * 500 / pitch:
            continue
        k = round(v * xs[-1]); ve = k / (W * pitch / 1000.0)
        logH = np.zeros((48, W, 3), np.float32) + (lh0 + 0.004 * np.sin(2 * np.pi * ve * xs))[None, :, None]
        out, _ = acutance2.apply(st, logH, p, pitch)
        row = out[24, W // 4:3 * W // 4, 1]; resp = (row.max() - row.min()) / 0.008
        assert abs(resp - np.interp(ve, d[:, 0], d[:, 1] / 100)) <= 0.05, f"{ve:.1f} c/mm: {resp:.3f}"


def test_interimage_keeps_greys_and_matches_fuji_ranges(k64):
    import interimage
    st, view, _ = k64; prm = interimage.KODACHROME_64
    # uniform grey patches: no shift at all
    for lh in np.linspace(-2.2, 0.2, 7):  # uniform grey patches (a ramp is not uniform: the 20 um spread acts on it)
        grey = np.full((32, 32, 3), lh, np.float32)
        out, _ = interimage.apply(st, grey, prm, um_per_px=8.8)
        assert np.abs(out - grey).max() < 1e-5, lh
    # single-colour shifts inside the Fuji EP0442323 ranges (red, green) at D 0.5 and D 1.5
    s05, s15 = interimage.single_colour_shift(st, prm, 0.5), interimage.single_colour_shift(st, prm, 1.5)
    assert 0.20 <= s05[0] <= 0.40 and 0.25 <= s05[1] <= 0.45, s05
    assert s15[0] <= 0.07 + 1e-3 and s15[1] <= 0.15, s15


def test_manual_white_sliders():
    g = film.manual_white(0, 0); assert np.allclose(g, 1)
    w = film.manual_white(100, 0); assert w[0] > 1 > w[2] and abs(np.log2(w[0] / w[2]) - 1) < 1e-5  # warmer: R up, B down, 1 stop apart
    m = film.manual_white(0, 100); assert m[1] < 1 < m[0] and abs(m[0] - m[2]) < 1e-6  # magenta: G down
    assert abs(w @ [0.2627, 0.6780, 0.0593] - 1) < 1e-5  # luminance kept


def test_tone_zones_identity_and_monotonic():
    import studio
    x = np.geomspace(1e-4, 1.2, 2000, dtype=np.float32)[:, None].repeat(3, 1)
    assert studio.tone_zones(x) is x
    Y0 = x @ studio.P3_Y
    for a in (-100, 100):
        for z in ([a, 0, 0], [0, a, 0], [0, 0, a], [a, a, a]):
            y = studio.tone_zones(x, *z); assert (np.diff(y @ studio.P3_Y) > 0).all(), z  # no tone reversal
            assert np.allclose(y[:, 0] / y[:, 1], x[:, 0] / x[:, 1], atol=1e-4)  # chroma ratios kept
    assert abs(float((studio.tone_zones(x, 0, 100, 0) @ studio.P3_Y)[np.argmin(np.abs(np.log2(Y0 / 0.18) + 0.5))]) - float(Y0[np.argmin(np.abs(np.log2(Y0 / 0.18) + 0.5))])) < 2e-3  # mid zone pivots on its centre


def test_contrast_saturation_vibrance():
    import studio
    rng = np.random.default_rng(0); x = rng.uniform(0.01, 0.9, (500, 3)).astype(np.float32)
    assert studio.global_contrast(x) is x and studio.saturate(x) is x
    assert np.allclose(studio.global_contrast(np.full((1, 3), 0.18, np.float32), 100), 0.18, atol=1e-4)  # pivots on mid grey
    grey = np.geomspace(0.01, 1, 200, dtype=np.float32)[:, None].repeat(3, 1)
    for a in (-100, 100):
        assert (np.diff(studio.global_contrast(grey, a) @ studio.P3_Y) > 0).all()
        assert np.allclose(studio.saturate(grey, a, a), grey, atol=1e-5)  # greys stay grey
        assert np.allclose(studio.saturate(x, a, 0) @ studio.P3_Y, x @ studio.P3_Y, atol=1e-4)  # luminance kept
    assert np.allclose(studio.saturate(x, -100), (x @ studio.P3_Y)[:, None], atol=1e-5)  # -100 = grey
    muted, vivid = np.array([[0.5, 0.45, 0.4]], np.float32), np.array([[0.9, 0.1, 0.05]], np.float32)
    gain = lambda c: float(np.ptp(studio.saturate(c, 0, 100)) / np.ptp(c))
    assert gain(muted) > 1.5 > 1.05 > gain(vivid) >= 1.0  # vibrance favours muted colours


def test_dng_and_jxl_roundtrip(tmp_path):
    import imagecodecs as ic, ingest, output, rawpy
    rng = np.random.default_rng(0); p3 = rng.uniform(0.02, 0.9, (64, 96, 3)).astype(np.float32)
    d = tmp_path / "t.dng"; output.write_linear_dng(p3, d)
    img, _ = ingest._linear_dng(d)
    want = p3 @ (film.XYZ_TO_BT2020 @ output.rgb_to_xyz(output.SPACES["p3"])).T
    assert np.abs(img - want).max() < 0.004, np.abs(img - want).max()
    rawpy.imread(str(d)).close()  # LibRaw recognises the file
    j = tmp_path / "t.jxl"; output.write_jxl(p3, j); back = ic.jpegxl_decode(j.read_bytes())
    assert back.dtype == np.uint16 and np.abs(back / 65535.0 - output.srgb_oetf(p3)).max() < 2e-5  # lossless


def test_phone_blur_removal_keeps_level_and_sharpens():
    import acutance2, restore
    H, W = 256, 256; img = np.full((H, W, 3), 0.2, np.float32); assert np.abs(restore.remove_phone_blur(img, 8.82, acutance2.REDMI_TURBO4PRO) - img).max() < 2e-3
    img[:, 128:] = 0.6; out = restore.remove_phone_blur(img, 8.82, acutance2.REDMI_TURBO4PRO)[128, :, 1]
    assert np.diff(out[120:136]).max() > 0.4 / 3 and abs(out[40] - 0.2) < 0.01 and abs(out[216] - 0.6) < 0.02


def test_input_is_raw_only_and_denoise_follows_one_rule(tmp_path):
    """User decision 2026-11-15: raw files only; phone raw always gets AI denoise; camera raw only when noisy; clean camera raw never loads the model."""
    import ingest, route
    for name in ("a.jpg", "a.jxl", "a.png", "a.tif"):
        f = tmp_path / name; f.write_bytes(b"x")
        with pytest.raises(ValueError, match="raw files only"):
            ingest.load_scene(f)
    calls = []; model = lambda: (lambda cfa, pat, S, O, strength: (calls.append(strength) or (cfa, np.zeros(1, np.float16), dict(model="m", strength=strength)))); cfa = np.zeros((4, 4), np.float32)
    clean, noisy = (1e-5, 1e-8), (2e-3, 1e-6); assert route.denoise_strength(*clean)[1] > route.CAMERA_AI_SNR > route.denoise_strength(*noisy)[1]
    boom = lambda: (_ for _ in ()).throw(AssertionError("model loaded for a clean camera raw"))
    _, _, info = route.auto_denoiser(boom, False)(cfa, [0, 1, 1, 2], *clean); assert info["model"] is None and info["strength"] is None and "stays off" in info["rule"]
    _, _, info = route.auto_denoiser(model, False)(cfa, [0, 1, 1, 2], *noisy); assert info["model"] == "m" and "switched on" in info["rule"] and len(calls) == 1
    _, _, info = route.auto_denoiser(model, True)(cfa, [0, 1, 1, 2], *clean); assert info["model"] == "m" and "always" in info["rule"] and len(calls) == 2
    assert route.is_phone("Xiaomi") and route.is_phone("samsung") and not route.is_phone("SONY") and not route.is_phone(None)
    assert "ai_enhancement" not in route.plan(dict(source_class="raw-own", make="Xiaomi", raw=dict(bits=10)))


def test_phone_lens_opcodes():
    """The DNG's own lens data: identity does nothing; FixVignetteRadial brightens corners by its polynomial; WarpRectilinear moves pixels by its radial factor and keeps the size."""
    import cf_dng
    H, W = 120, 160; img = np.full((H, W, 3), 0.5, np.float32); ident = dict(id=1, coeffs=(1.0, 0, 0, 0, 0, 0), center=(0.5, 0.5))
    out, rep = cf_dng.apply_lens_opcodes(img, [ident]); assert out is img and not rep["applied"] and "nothing to correct" in rep["reason"]
    out, rep = cf_dng.apply_lens_opcodes(img, []); assert not rep["applied"] and "no lens data" in rep["reason"]
    out, rep = cf_dng.apply_lens_opcodes(img, [dict(id=3, k=(0.5, 0, 0, 0, 0), center=(0.5, 0.5))]); assert rep["vignetting"] and abs(out[0, 0, 1] / 0.5 - 1.5) < 1e-3 and abs(out[H // 2, W // 2, 1] / 0.5 - 1) < 1e-3
    ramp = np.repeat(np.linspace(0, 1, W, dtype=np.float32)[None, :, None], H, 0).repeat(3, 2)
    out, rep = cf_dng.apply_lens_opcodes(ramp, [dict(id=1, coeffs=(0.9, 0, 0, 0, 0, 0), center=(0.5, 0.5))]); assert rep["geometry"] and out.shape == ramp.shape
    x = W // 2 + 40; want = ramp[0, int(round((W - 1) / 2 + 0.9 * (x - (W - 1) / 2))), 0]; assert abs(out[H // 2, x, 0] - want) < 0.01


def test_noise_estimate_finds_known_noise():
    import camera_raw, cv2
    rng = np.random.default_rng(0); yy, xx = np.mgrid[0:1600, 0:1600] / 1600; base = (0.02 + 0.7 * xx * yy + 0.05 * yy).astype(np.float32); base = cv2.GaussianBlur(base, (0, 0), 3)
    for a, b in ((1e-4, 1e-6), (5e-4, 1e-5)):
        c = base + rng.standard_normal(base.shape, dtype=np.float32) * np.sqrt(a * base + b); e = camera_raw.estimate_noise(c, [1, 0, 2, 1])
        assert 0.85 < np.sqrt((e["a"] * 0.18 + e["b"]) / (a * 0.18 + b)) < 1.2, (a, b, e)  # sigma at 18 % grey


def test_lens_is_never_guessed():
    """A wrong lens is worse than none: a file with no lens name on an interchangeable-lens body gets no correction; a named lens does."""
    import camera_raw
    got, why = camera_raw.lens_modifier(dict(make="PENTAX", model="PENTAX K-r", focal_mm=55.0, fnumber=11.0, lens=None), 4308, 2868); assert got is None and "lens not identified" in why
    got, why = camera_raw.lens_modifier(dict(make="NIKON CORPORATION", model="NIKON Z fc", focal_mm=46.0, fnumber=9.0, lens="18-70mm f/3.5-4.5G"), 5600, 3728); assert got is not None and "18-70" in got[1], why
    got, why = camera_raw.lens_modifier(dict(make="Panasonic", model="DMC-ZS100", focal_mm=9.1, fnumber=2.8, lens=None), 5488, 3664); assert got is not None, why  # fixed lens
    got, why = camera_raw.lens_modifier(dict(make="SONY", model="ZV-E10M2", focal_mm=35.0, focal_35mm=52.0, fnumber=1.8, lens="E 35mm F1.8 OSS"), 6240, 4168); assert got is not None and "E 35mm" in got[1], why  # new body, lens known by name


def test_camera_raw_matches_libraw_colour_and_keeps_range():
    """Mosaic path against LibRaw's finished image on a real file: same colour and level where LibRaw did not clip."""
    import camera_raw, ingest, cv2
    fs = list((ROOT / "samples" / "test_formats" / "raw").glob("SONY*ARW"))
    if not fs:
        pytest.skip("sample not present")
    img, rep = camera_raw.load(fs[0], lens=False); old, _ = ingest._libraw(fs[0]); assert img.shape == old.shape and rep["raw"]["bits"] == 14
    sm = lambda x: cv2.resize(x, (x.shape[1] // 16, x.shape[0] // 16), interpolation=cv2.INTER_AREA); A, B = sm(img), sm(old); ok = (B.max(-1) < 0.9) & (B.min(-1) > 0.005); d = np.log2(A[ok] / B[ok]); assert np.abs(np.median(d, 0)).max() < 0.03, np.median(d, 0)


def test_camera_sharpness_switch_removes_the_film_scatter(k64):
    import acutance2
    st, _, _ = k64; W = 2048; pitch = 8.82; xs = np.arange(W) * pitch / 1000.0; ve = round(40 * xs[-1]) / (W * pitch / 1000.0); lh0 = float(np.interp(1.0, st.D[::-1, 1], st.loge[::-1])); L = np.zeros((12, W, 3), np.float32) + (lh0 + 0.004 * np.sin(2 * np.pi * ve * xs))[None, :, None]
    resp = lambda p: (lambda r: (r.max() - r.min()) / 0.008)(acutance2.apply(st, L, p, pitch)[0][6, W // 4:3 * W // 4, 1])
    film_, cam = resp(acutance2.KODACHROME_64), resp(dict(acutance2.KODACHROME_64, K_um=(0.0, 0.0, 0.0))); assert cam > film_ * 1.5 and cam >= 0.95, (film_, cam)  # at 40 c/mm the film alone drops well below the file


def test_every_card_has_a_sound_stock():
    """Each film on the shelf: loads, speed agrees with its printed ISO, the three layers are named sanely, labelled data, and grey stays near the middle of the curve."""
    import json, studio
    for fid, sid in studio.FILM_STOCK.items():
        path = ROOT / "data" / "stocks" / f"{sid}.cfstock.json"; st = film.Stock(path); P = json.loads(path.read_text())["primary"]
        assert all(P[k]["provenance"] in ("datasheet", "assumption") for k in P), fid
        assert fid in studio.FILM_TAG and st.rms and st.iso, fid
        assert abs(float(np.interp(1.0, st.D[::-1, 1], st.loge[::-1])) - (1.07 - np.log10(st.iso))) < 0.15, (fid, float(np.interp(1.0, st.D[::-1, 1], st.loge[::-1])))
        assert (st.D[0] > 2.5).all() and (st.D[-1] < 0.35).all() and (np.diff(st.D, axis=0) <= 1e-6).all(), fid  # a reversal film: density falls with exposure
        peaks = [int(np.argmax(st.sens[:, c])) for c in range(3)]; assert peaks[0] > peaks[1] > peaks[2], (fid, peaks)  # red, green, blue layers
        dp = [int(np.argmax(st.dye[:, c])) for c in range(3)]; assert dp[0] > dp[1] > dp[2], (fid, dp)  # cyan, magenta, yellow dyes


def test_colour_wheels_keep_greys_off_zone_and_tint_their_zone():
    """Shared wheels: all at 0 = untouched; a shadow wheel tints shadows toward its hue and leaves highlights almost alone; zero mean."""
    import wheels
    h = np.array([[[-1.0, -1.0, -1.0], [0.6, 0.6, 0.6]]], np.float32); z = dict(highlights=(0.6, 0.35), midtones=(0.0, 0.35), shadows=(-0.9, 0.4))
    assert wheels.apply(h, 0.0, {}, z, 0.12) is h
    out = wheels.apply(h, 0.0, dict(sh_hue=0.0, sh_amt=100.0), z, 0.12); d = out - h
    assert d[0, 0, 0] > 0.1 and d[0, 0, 1] < 0 and abs(d[0, 0].sum()) < 1e-5  # red, zero mean
    assert np.abs(d[0, 1]).max() < 1e-3
    blue = wheels.apply(h, 0.0, dict(sh_hue=240.0, sh_amt=50.0), z, 0.12) - h; assert np.argmax(blue[0, 0]) == 2


def test_graded_cards_keep_the_film_and_have_their_own_table():
    """Same Kodachrome 64 stock under both graded cards. Their tables differ from the plain film and from each other, and HDR values above white survive the look."""
    import looks, studio
    st = studio.Studio(); st.use("k14"); a = st.lut("lightbox")["bt2020"]; base = st.stock
    for fid in ("k14legacy", "k14digital"):
        st.use(fid); assert st.stock.name == base.name and np.array_equal(st.stock.D, base.D) and np.array_equal(st.stock.dye, base.dye); assert np.abs(st.lut("lightbox")["bt2020"] - a).max() > 0.01, fid
    st.use("k14legacy"); l1 = st.lut("lightbox")["bt2020"]; st.use("k14digital"); assert np.abs(st.lut("lightbox")["bt2020"] - l1).max() > 0.01
    assert studio.film_defaults("k14legacy")["grain"] == 1.0 and studio.film_defaults("k14")["grain"] == 0.5 and studio.FILM_ACUTANCE["k14legacy"] is studio.FILM_ACUTANCE["k14"]
    st.use("provia"); plain = st.lut("lightbox")["bt2020"]; pd = studio.film_defaults("provialegacy"); assert pd["interimage"] == studio.film_defaults("provia")["interimage"] and pd["micro"] == 0.6; st.use("provialegacy"); assert np.array_equal(st.stock.D, film.Stock(ROOT / "data" / "stocks" / "provia_100f_sheet.cfstock.json").D) and np.abs(st.lut("lightbox")["bt2020"] - plain).max() > 0.01; assert studio.film_acutance("provialegacy")["A"] == studio.FILM_PROFILE["provia"]["acutance"]["A"]
    p = looks.load("kodachrome_legacy"); hi = np.array([[130.0, 0.0, 0.0], [110.0, 5.0, 5.0]], np.float32); assert (looks.grade_lab(hi, p)[..., 0] > 100).all()


def test_grain_slider_gives_twice_the_grain_on_every_card():
    import studio
    assert studio.GRAIN_GAIN == 2.0 and studio.film_defaults("k14")["grain"] == 0.5 and studio.film_defaults("k14legacy")["grain"] == 1.0
    st = studio.Studio(); sc = np.full((512, 512, 3), 0.18, np.float32)
    class S:
        pass
    for fid in ("k14", "provia"):
        st.use(fid); import acutance2, dye_clouds, grain
        L = film.scene_to_logH(sc, st.M, st.stock); upx = 8.82
        g = (lambda k: grain.apply(st.stock, L, dict(grain.KODACHROME_64, rms=st.stock.rms, strength=k), upx, st.v_k, seed=0)[0]) if fid == "k14" else (lambda k: dye_clouds.apply(st.stock, L, upx, st.v_k, strength=k, seed=0))
        ratio = float(g(2.0)[..., 1].std() / g(1.0)[..., 1].std()); assert 1.7 < ratio < 2.3, (fid, ratio)


def test_film_table_cache_returns_the_same_table(tmp_path, monkeypatch):
    import studio
    monkeypatch.setattr(studio, "LUT_CACHE", tmp_path); st = studio.Studio(); a = st._baked("kodachrome_64", st.stock, "lightbox"); b = st._baked("kodachrome_64", st.stock, "lightbox"); assert list(tmp_path.glob("*.npz")) and a["grid"] == b["grid"] and np.array_equal(a["bt2020"], b["bt2020"])


def test_each_e6_card_has_its_own_defaults():
    """Each E-6 card: interimage inside the E-6 patent window, labelled; grey near neutral with its own offset; grain at its sheet's RMS through the aperture. Kodachrome cards keep theirs."""
    import cv2, colour, dye_clouds, grain, studio
    assert studio.film_defaults("k14")["interimage"] == 0.6 and studio.film_acutance("k14") is studio.FILM_ACUTANCE["k14"] and "k14" not in studio.FILM_PROFILE
    for fid, sid in studio.FILM_STOCK.items():
        if fid in ("k14", "k25", "k200") or fid in studio.FILM_LOOK:
            continue
        prof = studio.FILM_PROFILE[fid]; assert prof["stock"] == sid and 0.66 <= prof["interimage"] <= 1.34 and "assumption" in prof["provenance"]["interimage"], fid
        st = film.Stock(ROOT / "data" / "stocks" / f"{sid}.cfstock.json"); assert st.process == "E-6"; M, _ = film.fit_exposure_matrix(st, film.daylight(5500)); assert max(abs(v) for v in prof["neutral_offset"]) < 0.2, (fid, prof["neutral_offset"])
        d = film.daylight(5000); v_k = grain.unit_visual_density(st, film.CMF[:, 1], d); upx = 8.82; a_ref = np.array([float(np.interp(1.0, st.D[::-1, 1], st.amounts[::-1, c])) for c in range(3)]); lh = np.array([np.interp(a_ref[c], st.amounts[::-1, c], st.loge[::-1]) for c in range(3)], np.float32); g = dye_clouds.apply(st, np.zeros((1024, 1024, 3), np.float32) + lh, upx, v_k, cloud_um=prof["grain"]["cloud_um"], seed=3)
        amt = np.stack([np.interp(g[..., c], st.loge, st.amounts[:, c]) for c in range(3)], -1) - a_ref; r = 24 / upx; R = int(r) + 2; yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; disc = ((xx ** 2 + yy ** 2) <= r * r).astype(np.float32); disc /= disc.sum(); rms = float(cv2.filter2D((amt @ v_k).astype(np.float32), -1, disc)[R:-R, R:-R].std() * 1000); assert abs(rms / st.rms - 1) < 0.2, (fid, rms, st.rms)


def test_kodachrome_25_and_200_datasheet_stocks():
    """Speed gaps from the digitised curves must agree with the ISO speeds printed by Kodak; every datasheet field stays labelled; MTF fit stays near Kodak."""
    if not (ROOT / "data" / "kodak_e55").exists():
        pytest.skip("digitised sheet curves are not in the public copy")
    import acutance2, json
    g = {i: film.Stock(ROOT / "data" / "stocks" / f"kodachrome_{i}.cfstock.json") for i in (25, 64, 200)}
    h = {i: float(np.interp(1.0, s.D[::-1, 1], s.loge[::-1])) for i, s in g.items()}
    assert abs((h[25] - h[64]) - np.log10(64 / 25)) < 0.03 and abs((h[64] - h[200]) - np.log10(200 / 64)) < 0.03, h
    assert (g[25].rms, g[64].rms, g[200].rms) == (9, 10, 16)
    for i in (25, 200):
        P = json.loads((ROOT / "data" / "stocks" / f"kodachrome_{i}.cfstock.json").read_text())["primary"]
        assert all(P[k]["provenance"] == "datasheet" for k in ("density_curves", "log_sensitivity", "dye_density", "mtf", "rms_granularity", "iso")) and "base_density" not in P and P["base_mix"]["provenance"] == "assumption"
    st = g[25]; p = dict(acutance2.KODACHROME_25, halation=(0, 0, 0)); W = 4096; pitch = 36000 / W; d = np.loadtxt(ROOT / "data" / "kodak_e55" / "e55-2009_06_p3_MTF_V.csv", delimiter=",", skiprows=1); d = d[np.argsort(d[:, 0])]
    lh0 = float(np.interp(p["ref_density"], st.D[::-1, 1], st.loge[::-1])); xs = np.arange(W) * pitch / 1000.0
    for v in (5, 10, 20, 40):
        k = round(v * xs[-1]); ve = k / (W * pitch / 1000.0); logH = np.zeros((12, W, 3), np.float32) + (lh0 + 0.004 * np.sin(2 * np.pi * ve * xs))[None, :, None]
        row = acutance2.apply(st, logH, p, pitch)[0][6, W // 4:3 * W // 4, 1]; assert abs((row.max() - row.min()) / 0.008 - np.interp(ve, d[:, 0], d[:, 1] / 100)) <= 0.05, v


def test_compiled_decoder_matches_reference():
    import fastops, lj92, tifffile
    dng = next((ROOT / "samples").glob("*.dng"), None)
    if dng is None:
        pytest.skip("no sample photos in the public copy")
    with tifffile.TiffFile(dng) as t:
        tg = t.pages[0].tags; t.filehandle.seek(tg["TileOffsets"].value[5]); data = t.filehandle.read(tg["TileByteCounts"].value[5])
    ref, info = lj92.decode(data); out, info2 = fastops.lj92_decode(data)
    assert info == info2 and np.array_equal(out, ref.reshape(out.shape))


def test_fast_tables_match_np_interp(k64):
    import fastops
    st, _, _ = k64; cv = fastops.curves(st); rng = np.random.default_rng(0); x = rng.uniform(-3.5, 4.5, (300, 300)).astype(np.float32)
    for c in range(3):
        a = cv.amount(x, c); assert np.abs(a - np.interp(x, st.loge, st.amounts[:, c])).max() < 1e-3
        curve = st.amounts[:, c]; am = np.linspace(curve.min() + 0.02, curve.max() - 0.02, 400, dtype=np.float32)[None]
        assert np.abs(cv.logH(am, c) - np.interp(am, curve[::-1], st.loge[::-1])).max() < 0.02  # inverse = the old reversed np.interp


def test_gpu_display_chain_matches_cpu(k64):
    gpu = pytest.importorskip("gpu"); import output, studio
    st, view, lut = k64; rng = np.random.default_rng(2); logH = rng.uniform(-2.8, 0.8, (211, 317, 3)).astype(np.float32)
    s = studio.Studio.__new__(studio.Studio); M = np.linalg.inv(output.rgb_to_xyz(output.SPACES["p3"])) @ np.linalg.inv(output.XYZ_TO_BT2020)
    for a in (dict(), dict(exposure=0.5, temp=30, tint=-20, contrast=40, low=30, mid=-40, high=50, saturation=25, vibrance=60)):
        cpu = s.develop_cpu(logH, a, lut)
        g = gpu.develop(logH, studio.adjust_offsets(a), lut["bt2020"], lut["grid"], M, a.get("low", 0), a.get("mid", 0), a.get("high", 0), a.get("contrast", 0), a.get("saturation", 0), a.get("vibrance", 0), output.gamut_scale(), gamut="oklab")
        assert np.abs(g - cpu).max() < 2e-3, np.abs(g - cpu).max()
        cpu = s.develop_cpu(logH, a, lut, studio.HDR_TOP)
        g = gpu.develop(logH, studio.adjust_offsets(a), lut["bt2020"], lut["grid"], M, a.get("low", 0), a.get("mid", 0), a.get("high", 0), a.get("contrast", 0), a.get("saturation", 0), a.get("vibrance", 0), output.gamut_scale(), gamut="oklab", gamut_top=studio.HDR_TOP)
        assert np.abs(g - cpu).max() < 2e-3, np.abs(g - cpu).max()


def test_gpu_matches_cpu(k64):
    gpu = pytest.importorskip("gpu")
    st, _, lut = k64
    M = np.eye(3, dtype=np.float32); rng = np.random.default_rng(1)
    img = rng.uniform(0, 2, (300, 517, 3)).astype(np.float32)
    off = float(np.log10(10 / st.iso))
    cpu = film.apply_lut_cpu(film.scene_to_logH(img, M, st), lut)
    out = gpu.film_lut(img, M, off, lut["bt709"], lut["grid"])
    assert np.abs(out - cpu).max() < 2e-4
