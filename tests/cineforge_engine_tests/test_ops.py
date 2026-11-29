import unittest

import numpy as np

from cineforge_engine.color import WORKING, SRGB, from_oklab, oklab_to_oklch, to_oklab
from cineforge_engine.ops import (
    cdl, chroma_density, exposure, highlight_desat, hue_curves, log_contrast, luminance_masks, periodic_curve,
    skin_band_mask, tint,
)


def hue_diff(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


class TestPrimary(unittest.TestCase):
    def test_exposure(self):
        self.assertAlmostEqual(float(exposure(np.array([0.18]), 1.0)[0]), 0.36)

    def test_cdl_known_values(self):
        x = np.array([[0.2, 0.4, 0.6]])
        self.assertTrue(np.allclose(cdl(x, slope=(2, 2, 2)), x * 2))
        self.assertTrue(np.allclose(cdl(x, offset=(0.1, 0.1, 0.1)), x + 0.1))
        self.assertTrue(np.allclose(cdl(x, power=(2, 2, 2)), x ** 2))
        gray = cdl(x, sat=0.0)
        self.assertLess(np.ptp(gray), 1e-12)
        self.assertAlmostEqual(float(gray[0, 0]), 0.2126 * 0.2 + 0.7152 * 0.4 + 0.0722 * 0.6, places=9)

    def test_cdl_identity_and_negative_safe(self):
        x = np.array([[-0.1, 0.5, 3.0]])
        self.assertTrue(np.allclose(cdl(x), x))
        self.assertTrue(np.isfinite(cdl(x, power=(1.3, 1.3, 1.3))).all())

    def test_contrast_pivots_on_grey_and_keeps_ratios(self):
        g = np.array([0.18, 0.18, 0.18])
        self.assertTrue(np.allclose(log_contrast(g, 1.5, 0.18, WORKING), g))
        x = np.random.default_rng(6).random((200, 3)) * 2 + 0.01
        y = log_contrast(x, 1.4, 0.18, WORKING)
        self.assertTrue(np.allclose(y / y.sum(-1, keepdims=True), x / x.sum(-1, keepdims=True)))
        self.assertTrue((log_contrast(np.array([0.5, 0.5, 0.5]), 1.4, 0.18, WORKING) > 0.5).all())


class TestSecondary(unittest.TestCase):
    def test_masks_partition_unity(self):
        y = np.logspace(-4, 2, 500)
        sh, mid, hi = luminance_masks(y)
        self.assertLess(np.abs(sh + mid + hi - 1).max(), 1e-12)
        self.assertTrue((mid >= -1e-12).all())
        self.assertGreater(sh[0], 0.99)
        self.assertGreater(hi[-1], 0.99)

    def test_periodic_curve(self):
        pts = [(10, 1.0), (190, -1.0)]
        self.assertAlmostEqual(float(periodic_curve(pts, 10)), 1.0)
        self.assertAlmostEqual(float(periodic_curve(pts, 190)), -1.0)
        self.assertAlmostEqual(float(periodic_curve(pts, 370)), 1.0)       # wraps
        self.assertEqual(float(periodic_curve([], 123)), 0.0)
        self.assertAlmostEqual(float(periodic_curve([(5, 0.5)], 200)), 0.5)
        with self.assertRaises(ValueError):
            periodic_curve([(10, 1), (10, 2)], 5)

    def test_neutral_params_are_identity(self):
        lab = np.random.default_rng(7).normal(size=(300, 3)) * 0.1
        self.assertTrue(np.array_equal(hue_curves(lab), lab))
        self.assertTrue(np.array_equal(chroma_density(lab), lab))
        self.assertTrue(np.array_equal(highlight_desat(lab, np.ones(300)), lab))
        zero = hue_curves(lab, [(0, 0.0), (180, 0.0)], [(0, 0.0), (180, 0.0)], [(0, 0.0), (180, 0.0)])
        self.assertLess(np.abs(zero - lab).max(), 1e-12)

    def test_chroma_and_density_keep_hue(self):
        lab = np.random.default_rng(8).normal(size=(500, 3)) * 0.15
        lab[:, 0] = np.random.default_rng(9).uniform(0.2, 0.9, 500)
        out = chroma_density(lab, 1.3, 0.4)
        h0, h1 = oklab_to_oklch(lab)[:, 2], oklab_to_oklch(out)[:, 2]
        self.assertLess(hue_diff(h0, h1).max(), 1e-6)
        c0, c1 = oklab_to_oklch(lab)[:, 1], oklab_to_oklch(out)[:, 1]
        self.assertTrue(np.allclose(c1, c0 * 1.3))
        self.assertTrue((out[:, 0] <= lab[:, 0]).all())  # density never brightens

    def test_hue_curves_leave_neutrals_alone(self):
        lab = np.array([[0.5, 0.0, 0.0], [0.5, 0.001, 0.0]])
        out = hue_curves(lab, [(0, 90.0), (180, 90.0)], [(0, 1.0), (180, 1.0)], [(0, 0.2), (180, 0.2)])
        self.assertLess(np.abs(out[0] - lab[0]).max(), 1e-12)
        self.assertLess(np.abs(out[1] - lab[1]).max(), 1e-3)

    def test_hue_vs_hue_moves_target_hue(self):
        lch = np.array([[0.7, 0.12, 250.0], [0.7, 0.12, 50.0]])
        from cineforge_engine.color import oklch_to_oklab
        out = oklab_to_oklch(hue_curves(oklch_to_oklab(lch), hue_vs_hue=[(250, 20.0), (70, 0.0), (160, 0.0), (340, 0.0)]))
        self.assertAlmostEqual(float(out[0, 2]), 270.0, delta=0.5)
        self.assertLess(float(hue_diff(out[1, 2], 50.0)), 1.0)

    def test_tint_moves_only_in_zone_and_keeps_lightness(self):
        lab = np.tile(np.array([0.5, 0.0, 0.0]), (3, 1))
        masks = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        out = tint(lab, masks, shadows=(200.0, 0.03))
        self.assertTrue(np.array_equal(out[:, 0], lab[:, 0]))
        self.assertAlmostEqual(float(np.hypot(out[0, 1], out[0, 2])), 0.03)
        self.assertEqual(float(np.hypot(out[1, 1], out[1, 2])), 0.0)

    def test_skin_mask_selects_skin_like_colors(self):
        from cineforge_engine.color import oklch_to_oklab
        skin = oklch_to_oklab(np.array([[0.7, 0.09, 50.0]]))
        blue = oklch_to_oklab(np.array([[0.6, 0.12, 250.0]]))
        grey = np.array([[0.6, 0.0, 0.0]])
        self.assertGreater(float(skin_band_mask(skin)[0]), 0.9)
        self.assertEqual(float(skin_band_mask(blue)[0]), 0.0)
        self.assertEqual(float(skin_band_mask(grey)[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
