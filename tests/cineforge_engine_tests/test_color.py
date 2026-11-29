import unittest

import numpy as np

from cineforge_engine.color import (
    ACESCG, DISPLAY_P3, REC2020, SRGB, convert, from_oklab, gamut_map_oklch, oklab_to_oklch,
    oklch_to_oklab, srgb_eotf, srgb_oetf, to_oklab,
)


class TestSpaces(unittest.TestCase):
    def test_srgb_to_acescg_matches_published_matrix(self):
        m = ACESCG.from_xyz_d65 @ SRGB.to_xyz_d65
        ref = np.array([[0.6131, 0.3395, 0.0474], [0.0702, 0.9164, 0.0135], [0.0206, 0.1096, 0.8698]])
        self.assertLess(np.abs(m - ref).max(), 2e-3)

    def test_white_stays_neutral(self):
        for sp in (ACESCG, REC2020, DISPLAY_P3):
            out = convert(np.array([1.0, 1.0, 1.0]), SRGB, sp)
            self.assertLess(np.ptp(out), 2e-3, sp.name)

    def test_space_round_trip(self):
        x = np.random.default_rng(1).random((500, 3)) * 4 - 0.5
        for sp in (ACESCG, REC2020, DISPLAY_P3):
            back = convert(convert(x, SRGB, sp), sp, SRGB)
            self.assertLess(np.abs(back - x).max(), 1e-9)

    def test_srgb_transfer_round_trip_and_known_points(self):
        x = np.linspace(-0.2, 1.5, 1001)
        self.assertLess(np.abs(srgb_eotf(srgb_oetf(x)) - x).max(), 1e-12)
        self.assertAlmostEqual(float(srgb_oetf(0.18)), 0.4614, places=3)

    def test_luma_weights_sum_to_one(self):
        for sp in (SRGB, ACESCG, REC2020):
            self.assertAlmostEqual(float(sp.luma.sum()), 1.0, places=9)


class TestOklab(unittest.TestCase):
    def test_known_values(self):
        red = to_oklab(np.array([1.0, 0.0, 0.0]), SRGB)
        self.assertLess(np.abs(red - [0.628, 0.2249, 0.1258]).max(), 1e-3)
        white = to_oklab(np.array([1.0, 1.0, 1.0]), SRGB)
        self.assertLess(np.abs(white - [1.0, 0.0, 0.0]).max(), 1e-6)

    def test_round_trip_unbounded(self):
        x = np.random.default_rng(2).random((1000, 3)) * 8 - 0.3
        for sp in (SRGB, ACESCG):
            self.assertLess(np.abs(from_oklab(to_oklab(x, sp), sp) - x).max(), 1e-9)

    def test_oklch_round_trip(self):
        lab = np.random.default_rng(3).normal(size=(500, 3)) * 0.2
        self.assertLess(np.abs(oklch_to_oklab(oklab_to_oklch(lab)) - lab).max(), 1e-12)


class TestGamut(unittest.TestCase):
    def test_output_always_in_gamut_and_hue_kept(self):
        rng = np.random.default_rng(4)
        lab = np.stack([rng.uniform(0.1, 0.95, 4000), rng.normal(size=4000) * 0.25, rng.normal(size=4000) * 0.25], axis=-1)
        rgb = from_oklab(lab, SRGB)  # many are out of gamut
        out = gamut_map_oklch(rgb, SRGB)
        self.assertTrue(((out >= 0) & (out <= 1)).all())
        h_in = oklab_to_oklch(to_oklab(rgb, SRGB))[:, 2]
        out_lch = oklab_to_oklch(to_oklab(out, SRGB))
        keep = out_lch[:, 1] > 0.02  # hue is meaningless near neutral
        d = np.abs((out_lch[keep, 2] - h_in[keep] + 180) % 360 - 180)
        self.assertLess(d.max(), 0.5)

    def test_in_gamut_values_untouched(self):
        rgb = np.random.default_rng(5).random((1000, 3))
        self.assertLess(np.abs(gamut_map_oklch(rgb, SRGB) - rgb).max(), 1e-12)


if __name__ == "__main__":
    unittest.main()
