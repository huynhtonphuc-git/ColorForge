"""Edge-aware local tone: regions move together, edges hold, texture survives, no big halos."""
import unittest

import numpy as np

from cineforge_engine.color.spaces import WORKING
from cineforge_engine.ops.primary import zone_exposure
from cineforge_engine.ops.spatial import tone_base
from cineforge_engine.pipeline import GradeParams, grade_linear


def scene(h=240, w=320, seed=1):
    """Left half deep shadow (-4 stops), right half bright (+1 stop); both with fine texture (+-0.4 stop)."""
    rng = np.random.default_rng(seed)
    s = np.where(np.arange(w)[None, :] < w // 2, -4.0, 1.0) + np.zeros((h, 1))
    tex = 0.4 * np.sign(rng.standard_normal((h, w)))
    y = 0.18 * 2.0 ** (s + tex)
    return np.repeat(y[..., None], 3, axis=-1), s, tex


class TestLocalTone(unittest.TestCase):
    def test_base_layer_holds_the_edge(self):
        x, s, _ = scene()
        ly = np.log2((x @ WORKING.luma) / 0.18)
        base = tone_base(ly, 0.03)
        w = x.shape[1]
        # away from the edge each side keeps its own level
        self.assertLess(abs(float(base[:, : w // 2 - 20].mean()) - (-4.0)), 0.15)
        self.assertLess(abs(float(base[:, w // 2 + 20:].mean()) - 1.0), 0.15)
        # at the edge the 5-stop step is still at least 4 stops wide within 6 px
        self.assertGreater(float(base[:, w // 2 + 3].mean() - base[:, w // 2 - 4].mean()), 4.0)

    def test_region_moves_as_a_whole_and_keeps_texture(self):
        x, _, tex = scene()
        ly = np.log2((x @ WORKING.luma) / 0.18)
        base = tone_base(ly, 0.03)
        pixel = zone_exposure(x, 0.18, 1.2, 0.0, WORKING)
        region = zone_exposure(x, 0.18, 1.2, 0.0, WORKING, base, 1.0)
        w = x.shape[1]
        sh = (slice(None), slice(10, w // 2 - 20))

        def detail(img):
            l = np.log2((img @ WORKING.luma) / 0.18)[sh]
            return float(np.std(l - l.mean()))
        before = float(np.std(tex[sh]))
        # per-pixel shadow lift flattens texture (bright grains get less lift than dark ones);
        # region lift keeps it
        self.assertLess(detail(pixel), before * 0.97)
        self.assertGreater(detail(region), before * 0.98)

    def test_halo_at_a_hard_edge_is_small(self):
        x, _, _ = scene()
        p = GradeParams(shadows_ev=1.2, highlights_ev=-0.6, local_tone=1.0, local_contrast=1.1, pivot=0.18)
        out = grade_linear(x, p)
        ly = np.log2((out @ WORKING.luma) / 0.18)
        w = x.shape[1]
        far = float(ly[:, w // 2 + 40: w // 2 + 60].mean())
        near = float(ly[:, w // 2 + 1: w // 2 + 6].mean())
        self.assertLess(abs(near - far), 0.35)          # bright side right at the edge: within 0.35 stop

    def test_not_an_image_means_no_spatial_work(self):
        x = np.random.default_rng(3).uniform(0.01, 2.0, (500, 3))
        p = GradeParams(shadows_ev=0.8, local_tone=1.0, local_contrast=1.2, pivot=0.18)
        q = GradeParams(shadows_ev=0.8, pivot=0.18)
        np.testing.assert_allclose(grade_linear(x, p), grade_linear(x, q))


if __name__ == "__main__":
    unittest.main()


class TestParallelRender(unittest.TestCase):
    def test_strips_equal_single_pass(self):
        from cineforge_engine import pipeline
        from cineforge_engine.pipeline import render
        rng = np.random.default_rng(7)
        x = rng.uniform(0.001, 1.5, (120, 160, 3)).astype(np.float32)
        prot = rng.uniform(0, 1, (120, 160)).astype(np.float32)
        p = GradeParams(exposure=0.3, contrast=1.2, shadows_ev=0.5, local_tone=0.75, local_contrast=1.08,
                        hue_drift=1.0, chroma=1.2, density=0.4, chroma_knee=0.24, tint_shadows=(230, 0.03),
                        palette_anchors=[60.0, 240.0], palette_pull=0.4, pivot=0.18)
        keep = pipeline.PARALLEL_MIN_PIXELS
        try:
            pipeline.PARALLEL_MIN_PIXELS = 1
            a = render(x, p, protect=prot)
            pipeline.PARALLEL_MIN_PIXELS = 10 ** 12
            b = render(x, p, protect=prot)
        finally:
            pipeline.PARALLEL_MIN_PIXELS = keep
        self.assertLess(float(np.abs(a - b).max()), 1e-6)
