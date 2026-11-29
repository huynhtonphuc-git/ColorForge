"""Depth separation: nothing moves at the subject's plane; the background drops, cools, quietens."""
import unittest

import numpy as np

from cineforge_engine import pipeline
from cineforge_engine.color.spaces import WORKING, to_oklab
from cineforge_engine.ops import guided_upsample
from cineforge_engine.pipeline import GradeParams, grade_linear, render
from cineforge_engine.planner.depthsep import plan_depth, subject_plane


def scene(h=120, w=160):
    """Left half far (nearness 0.0), right half the subject's plane (0.5); coloured mid-grey."""
    rgb = np.ones((h, w, 3)) * np.array([0.22, 0.18, 0.14])
    near = np.where(np.arange(w)[None, :] < w // 2, 0.0, 0.5) + np.zeros((h, 1))
    return rgb, near


class TestDepthSep(unittest.TestCase):
    def test_subject_plane_untouched_background_lower_cooler_quieter(self):
        rgb, near = scene()
        p = GradeParams(depth_subject=0.5, depth_ev=0.5, depth_cool=0.02, depth_desat=0.2)
        out = grade_linear(rgb, p, WORKING, None, near)
        w = rgb.shape[1]
        np.testing.assert_allclose(out[:, w // 2:], rgb[:, w // 2:], atol=1e-9)
        y0, y1 = (rgb @ WORKING.luma)[0, 0], (out @ WORKING.luma)[0, 0]
        self.assertAlmostEqual(float(np.log2(y1 / y0)), -0.5, delta=0.08)     # the cool shift moves luma slightly
        a0, a1 = to_oklab(rgb[0, 0], WORKING), to_oklab(out[0, 0], WORKING)
        self.assertLess(a1[2], a0[2])                                          # b falls: toward blue

    def test_no_map_or_zero_amounts_change_nothing(self):
        rgb, near = scene()
        p = GradeParams(depth_subject=0.5, depth_ev=0.5, depth_cool=0.02, depth_desat=0.2)
        np.testing.assert_allclose(grade_linear(rgb, p), rgb, atol=1e-12)
        np.testing.assert_allclose(grade_linear(rgb, GradeParams(), WORKING, None, near), rgb, atol=1e-12)

    def test_strips_equal_single_pass_with_depth(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(0.01, 1.2, (120, 160, 3)).astype(np.float32)
        near = rng.uniform(0, 1, (120, 160)).astype(np.float32)
        p = GradeParams(chroma=1.1, depth_subject=0.4, depth_ev=0.5, depth_fg_ev=0.3, depth_cool=0.02, depth_desat=0.2)
        keep = pipeline.PARALLEL_MIN_PIXELS
        try:
            pipeline.PARALLEL_MIN_PIXELS = 1
            a = render(x, p, near=near)
            pipeline.PARALLEL_MIN_PIXELS = 10 ** 12
            b = render(x, p, near=near)
        finally:
            pipeline.PARALLEL_MIN_PIXELS = keep
        self.assertLess(float(np.abs(a - b).max()), 1e-6)

    def test_upsampled_map_follows_the_photo_edge(self):
        """A depth edge a few pixels off the photo's edge (the map is coarse) is pulled onto it."""
        h, w = 240, 320
        guide = np.where(np.arange(w)[None, :] < 150, -3.0, 1.0) + np.zeros((h, 1))      # photo edge at x = 150
        coarse = np.where(np.arange(w)[None, :] < 153, 0.0, 1.0) + np.zeros((h, 1))       # depth edge at x = 153
        up = guided_upsample(coarse, guide.astype(np.float32))
        self.assertLess(float(up[:, 148].mean()), 0.15)       # left of the photo's edge: still far
        self.assertGreater(float(up[:, 151].mean()), 0.5)     # right of it: mostly near (measured 0.59), though the coarse map said far
        self.assertEqual(float(coarse[0, 151]), 0.0)

    def test_flat_scene_gets_no_separation_and_plan_finds_the_plane(self):
        rgb, near = scene()
        d = plan_depth(rgb, near, relief=0.1)
        self.assertEqual((d["depth_ev"], d["depth_cool"], d["depth_desat"], d["depth_fg_ev"]), (0.0, 0.0, 0.0, 0.0))
        tex = rgb.copy()
        tex[40:80, 100:140] *= np.random.default_rng(0).uniform(0.4, 1.6, (40, 40, 1))  # the interest is on the right
        self.assertAlmostEqual(subject_plane(tex, near), 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
