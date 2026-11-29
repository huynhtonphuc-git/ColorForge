import unittest
from pathlib import Path

import numpy as np

from cineforge_engine.cli import main as cli_main
from cineforge_engine.color import WORKING, SRGB, convert, from_oklab, oklab_to_oklch, oklch_to_oklab, srgb_eotf, to_oklab
from cineforge_engine.display import DisplayParams, render_display, tonescale
from cineforge_engine.imageio import load_image, save_image
from cineforge_engine.lut import apply_lut3d, build_lut, read_cube, shaper_decode, shaper_encode, write_cube
from cineforge_engine.pipeline import STACK, GradeParams, grade_linear, render

OUT = Path(__file__).resolve().parents[2] / "output" / "cineforge_engine"  # stay inside the project folder


def sweep(l_, c_, step=2.0):
    hs = np.arange(0, 360, step)
    lch = np.stack([np.full_like(hs, l_), np.full_like(hs, c_), hs], axis=-1)
    lin = from_oklab(oklch_to_oklab(lch), SRGB)
    return convert(lin[((lin >= 0) & (lin <= 1)).all(-1)], SRGB, WORKING)


def photographic(n=30000, seed=0, cmax=0.10):
    rng = np.random.default_rng(seed)
    lab = np.stack([rng.uniform(0.05, 1, n), rng.uniform(0, cmax, n), rng.uniform(0, 360, n)], -1)
    lin = from_oklab(oklch_to_oklab(lab), SRGB)
    ok = ((lin >= 0) & (lin <= 1)).all(-1)
    return convert(lin[ok], SRGB, WORKING) * 2.0 ** rng.uniform(-2, 3, ok.sum())[:, None]


STYLE = GradeParams(
    contrast=1.2, tint_shadows=(200, 0.02), tint_highlights=(60, 0.015), chroma=1.1,
    hue_vs_sat=[(250, -0.2), (50, 0.1)], density=0.3, highlight_desat=0.4,
)


class TestGateIdentity(unittest.TestCase):
    def test_default_grade_is_exact_identity_before_display(self):
        x = np.random.default_rng(1).random((64, 64, 3)) * 5
        self.assertTrue(np.array_equal(grade_linear(x, GradeParams()), x))

    def test_oklab_stage_round_trip_is_numerically_clean(self):
        x = np.random.default_rng(2).random((5000, 3)) * 5 - 0.1
        self.assertLess(np.abs(from_oklab(to_oklab(x, WORKING), WORKING) - x).max(), 1e-9)

    def test_forced_oklab_stage_with_zero_moves_matches_input(self):
        p = GradeParams(hue_vs_hue=[(0, 0.0), (180, 0.0)])  # non-neutral flag, zero effect
        x = np.random.default_rng(3).random((2000, 3)) * 5
        self.assertLess(np.abs(grade_linear(x, p) - x).max(), 1e-9)

    def test_stack_order_is_fixed(self):
        self.assertEqual(STACK[0], "exposure")
        self.assertEqual(STACK[-1], "display")


class TestDisplay(unittest.TestCase):
    def test_tonescale_anchors_and_monotonic(self):
        p = DisplayParams()
        self.assertEqual(float(tonescale(np.array(0.0), p)), 0.0)
        self.assertAlmostEqual(float(tonescale(np.array(0.18), p)), 0.18, places=9)
        self.assertAlmostEqual(float(tonescale(np.array(p.peak_in), p)), 1.0, places=9)
        y = tonescale(np.logspace(-4, 2, 3000), p)
        self.assertTrue((np.diff(y) >= 0).all())

    def test_grey_stays_neutral_and_mid_grey_lands_where_expected(self):
        out = render_display(np.array([[0.18, 0.18, 0.18]]), DisplayParams())
        self.assertLess(np.ptp(out), 1e-6)
        self.assertAlmostEqual(float(out[0, 0]), 0.4614, places=3)  # sRGB encode of 0.18

    def test_output_in_range(self):
        out = render(photographic(), STYLE)
        self.assertTrue(((out >= 0) & (out <= 1)).all())

    def test_hue_sweep_drift_gate(self):
        # Measured: exactly 0 up to mid exposure; ~1-1.5 deg at +2 stops; <=2.6 deg at +4 stops.
        limits = {-3: 0.01, 0: 0.01, 2: 1.5, 4: 3.0}
        for l_, c_ in ((0.7, 0.10), (0.55, 0.15), (0.8, 0.06)):
            work = sweep(l_, c_)
            h_in = oklab_to_oklch(to_oklab(work, WORKING))[:, 2]
            for stops, limit in limits.items():
                out = srgb_eotf(render_display(work * 2.0 ** stops, DisplayParams()))
                lch = oklab_to_oklch(to_oklab(out, SRGB))
                keep = lch[:, 1] > 0.02
                if keep.any():
                    d = np.abs((lch[keep, 2] - h_in[keep] + 180) % 360 - 180).max()
                    self.assertLess(d, limit, f"L={l_} C={c_} stops={stops}: drift {d:.2f}")


class TestProtect(unittest.TestCase):
    def test_full_protection_blocks_oklab_stage(self):
        x = photographic(2000, seed=5)
        p = GradeParams(chroma=1.5, hue_vs_hue=[(50, 30.0), (230, 0.0)])
        shielded = grade_linear(x, p, protect=np.ones(len(x)))
        self.assertLess(np.abs(shielded - x).max(), 1e-9)
        half = grade_linear(x, p, protect=np.full(len(x), 0.5))
        full = grade_linear(x, p)
        self.assertLess(np.abs(half - (x + full) / 2).max(), 0.5 * np.abs(full - x).max() + 1e-6)


class TestParams(unittest.TestCase):
    def test_json_round_trip(self):
        self.assertEqual(GradeParams.from_json(STYLE.to_json()), STYLE)

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            GradeParams.from_dict({"contrastt": 1.2})


class TestLut(unittest.TestCase):
    def test_shaper_round_trip(self):
        x = np.logspace(-2, 1.5, 500)
        self.assertLess(np.abs(shaper_decode(shaper_encode(x)) / x - 1).max(), 1e-9)

    def test_cube_write_read_round_trip(self):
        OUT.mkdir(exist_ok=True)
        lut = build_lut(STYLE, 17)
        path = OUT / "t_roundtrip.cube"
        write_cube(path, lut)
        back = read_cube(path)
        self.assertEqual(back.shape, lut.shape)
        self.assertLess(np.abs(back - lut).max(), 1e-6)

    def test_lut_matches_direct_render_gate(self):
        # Measured on realistic colours: size 65 mean 0.001, p99 0.009-0.012, max <= 0.09;
        # size 33 mean 0.003, p99 0.022-0.027. Worst cases are very bright saturated colours
        # near the hard gamut-mapping kink (smooth gamut compression is a planned fix).
        x = photographic(20000, seed=11, cmax=0.20)
        direct = render(x, STYLE)
        for size, mean_lim, p99_lim in ((33, 0.006, 0.035), (65, 0.002, 0.016)):
            e = np.abs(apply_lut3d(shaper_encode(x), build_lut(STYLE, size)) - direct)
            self.assertLess(e.mean(), mean_lim, f"size {size}")
            self.assertLess(np.percentile(e, 99), p99_lim, f"size {size}")

    def test_identity_lut_is_identity_on_grid(self):
        n = 9
        g = np.linspace(0, 1, n)
        lut = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
        x = np.random.default_rng(4).random((1000, 3))
        self.assertLess(np.abs(apply_lut3d(x, lut) - x).max(), 1e-12)


class TestEndToEnd(unittest.TestCase):
    def test_cli_grade_and_lut_with_spaces_in_path(self):
        d = OUT / "e2e test dir"
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(6)
        src = d / "in put.png"
        save_image(src, rng.random((48, 64, 3)), bits=16)
        params = d / "p.json"
        params.write_text(STYLE.to_json(), encoding="utf-8")
        dst = d / "out put.png"
        self.assertEqual(cli_main(["grade", str(src), str(dst), "--params", str(params)]), 0)
        img = load_image(dst)  # 16-bit file decodes back
        self.assertEqual(img.shape, (48, 64, 3))
        expect = render(load_image(src), STYLE)
        got = srgb_eotf(np.asarray(__import__("cv2").imdecode(np.fromfile(str(dst), np.uint8), -1))[..., ::-1] / 65535.0)
        self.assertLess(np.abs(got - srgb_eotf(expect)).max(), 5e-4)
        cube = d / "look.cube"
        self.assertEqual(cli_main(["lut", str(cube), "--params", str(params), "--size", "17"]), 0)
        self.assertEqual(read_cube(cube).shape, (17, 17, 17, 3))
        tpl = d / "template.json"
        self.assertEqual(cli_main(["template", str(tpl)]), 0)
        self.assertEqual(GradeParams.from_json(tpl.read_text(encoding="utf-8")), GradeParams())


if __name__ == "__main__":
    unittest.main()
