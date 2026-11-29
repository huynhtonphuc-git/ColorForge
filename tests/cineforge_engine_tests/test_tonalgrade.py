"""Analysis, style recommendation and the TonalGrade planner, on synthetic scenes.

Synthetic scenes prove the logic can fail for the right reason; they do NOT prove the styles
look right on real photographs.
"""
import json
import unittest
from pathlib import Path

import numpy as np

from cineforge_engine.analysis import analyze, palette_fit
from cineforge_engine.auto import auto_grade
from cineforge_engine.cli import main
from cineforge_engine.color.spaces import WORKING, SRGB, convert, srgb_eotf, to_oklab
from cineforge_engine.imageio import save_image
from cineforge_engine.ops import palette_map
from cineforge_engine.pipeline import GradeParams
from cineforge_engine.planner import plan, recommend, solve
from cineforge_engine.styles import STYLES, StyleSpec, get_style

OUT = Path(__file__).resolve().parents[2] / "output" / "cineforge_engine"


def _col(*c):
    return np.array(c, float) / 255.0


def _scene(fn, h=96, w=128, seed=0):
    yy, xx = np.mgrid[0:h, 0:w]
    s = fn(yy / h, xx / w)
    s = np.clip(s + np.random.default_rng(seed).normal(0, 0.01, s.shape), 0, 1)
    return s, convert(srgb_eotf(s), SRGB, WORKING)


def desert(y, x):
    return np.where((y < 0.4)[..., None], _col(110, 160, 230), _col(214, 170, 110) * (0.8 + 0.3 * x[..., None]))


def night_city(y, x):
    base = _col(22, 24, 28) * (0.6 + 1.2 * x[..., None]) + 0.0 * y[..., None]
    accent = ((y > 0.45) & (y < 0.55) & (x > 0.6) & (x < 0.7))[..., None]
    return np.where(accent, _col(220, 30, 30), base)


def fire(y, x):
    return _col(12, 6, 4) + (np.clip(1.4 * y - 0.5, 0, 1)[..., None] ** 2) * _col(240, 120, 20) + 0.0 * x[..., None]


def fog(y, x):
    return _col(120, 128, 135) + (y[..., None] - 0.5) * 0.25 + 0.0 * x[..., None]


def blue_dusk(y, x):
    return _col(20, 30, 60) * (0.5 + 1.5 * y[..., None]) + 0.0 * x[..., None]


def _hue_dist(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


class TestPaletteMap(unittest.TestCase):
    def setUp(self):
        h = np.radians(np.arange(0, 360, 10.0))
        self.lab = np.stack([np.full_like(h, 0.6), 0.1 * np.cos(h), 0.1 * np.sin(h)], -1)

    def test_identity(self):
        self.assertIs(palette_map(self.lab, [60.0], 0.0, 0.0), self.lab)
        self.assertIs(palette_map(self.lab, [], 1.0, 1.0), self.lab)

    def test_pulls_hue_keeps_lightness(self):
        out = palette_map(self.lab, [60.0], 0.5)
        np.testing.assert_allclose(out[..., 0], self.lab[..., 0])
        h0 = np.degrees(np.arctan2(self.lab[..., 2], self.lab[..., 1]))
        h1 = np.degrees(np.arctan2(out[..., 2], out[..., 1]))
        d0, d1 = _hue_dist(h0, 60.0), _hue_dist(h1, 60.0)
        self.assertTrue(np.all(d1 <= d0 + 1e-9))
        inside = (d0 > 1) & (d0 < 55)                        # full pull within reach of the anchor
        np.testing.assert_allclose(d1[inside], 0.5 * d0[inside], atol=1e-6)
        far = d0 > 110                                       # far hues are never dragged across the wheel
        np.testing.assert_allclose(d1[far], d0[far], atol=1e-6)

    def test_neutrals_untouched(self):
        grey = np.array([[0.5, 0.0, 0.0], [0.5, 1e-4, -1e-4]])
        np.testing.assert_allclose(palette_map(grey, [60.0], 1.0, 1.0), grey, atol=1e-4)

    def test_off_palette_desaturates(self):
        out = palette_map(self.lab, [60.0], 0.0, 0.8)
        c = np.hypot(out[..., 1], out[..., 2])
        self.assertAlmostEqual(c[6], 0.1, places=6)          # hue 60: on the anchor
        self.assertAlmostEqual(c[24], 0.02, places=6)        # hue 240: opposite

    def test_two_anchor_midpoint_is_continuous(self):
        lab = np.array([[0.6, 0.1 * np.cos(np.radians(a)), 0.1 * np.sin(np.radians(a))] for a in (149.0, 151.0)])
        out = palette_map(lab, [60.0, 240.0], 0.8)
        h = np.degrees(np.arctan2(out[..., 2], out[..., 1]))
        self.assertLess(abs(h[1] - h[0]), 12.0)


class TestAnalysis(unittest.TestCase):
    def test_grey_card(self):
        st = analyze(np.full((32, 32, 3), 0.18))
        self.assertAlmostEqual(st.median, 0.0, places=6)
        self.assertLess(st.mean_chroma, 1e-6)
        self.assertEqual(sum(st.hue_hist), 0.0)

    def test_exposure_shifts_key_exactly(self):
        _, im = _scene(desert)
        a, b = analyze(im), analyze(im * 2.0)
        self.assertAlmostEqual(b.median - a.median, 1.0, places=6)
        self.assertAlmostEqual(b.spread, a.spread, places=6)

    def test_measures_what_was_painted(self):
        d, f, g = analyze(_scene(desert)[1]), analyze(_scene(fire)[1]), analyze(_scene(fog)[1])
        self.assertGreater(d.sky_frac, 0.05)
        self.assertGreater(min(d.warm_frac, d.cool_frac), 0.3)
        self.assertGreater(f.warm_frac, 0.9)
        self.assertGreater(f.dark_frac, 0.5)
        self.assertGreater(g.haze, 0.7)
        self.assertLess(f.haze, 0.2)

    def test_palette_fit(self):
        hist = [0.0] * 36
        hist[5] = 1.0                                        # all energy at 55 deg
        theta, fit = palette_fit(hist, (0.0,), (30.0, 90.0))
        self.assertLess(_hue_dist(theta, 55.0), 2.1)
        self.assertGreater(fit, 0.97)
        self.assertLess(palette_fit(hist, (0.0,), (220.0, 260.0))[1], 0.05)
        self.assertEqual(palette_fit([0.0] * 36, (0.0,), (40.0, 60.0)), (50.0, 0.5))


class TestRecommend(unittest.TestCase):
    def _top(self, fn, n=1):
        return [r.name for r in recommend(analyze(_scene(fn)[1]))[:n]]

    def test_scenes_get_fitting_styles(self):
        self.assertEqual(self._top(fog), ["cold_haze"])
        self.assertEqual(self._top(fire), ["fire_ramp"])
        self.assertEqual(self._top(night_city), ["urban_noir"])
        self.assertEqual(self._top(blue_dusk), ["blue_night"])
        self.assertEqual(set(self._top(desert, 2)), {"desert_neutral", "graphic_saturated"})

    def test_scores_are_bounded_and_explained(self):
        for r in recommend(analyze(_scene(desert)[1])):
            self.assertTrue(0.0 <= r.score <= 1.0)
            self.assertEqual(len(r.reasons), len(STYLES[r.name].affinity))
            json.dumps(r.to_dict())


class TestTonalGrade(unittest.TestCase):
    def test_zero_strength_is_neutral(self):
        _, im = _scene(desert)
        for style in STYLES.values():
            p, _ = solve(im, analyze(im), style, 0.0)
            q = GradeParams()
            q.pivot = p.pivot
            for name in ("tint_shadows", "tint_mids", "tint_highlights"):
                self.assertEqual(getattr(p, name)[1], 0.0)
                setattr(q, name, getattr(p, name))
            self.assertEqual(p, q, style.name)

    def test_feedback_reaches_tone_targets(self):
        for fn in (desert, fire, fog, blue_dusk, night_city):
            _, im = _scene(fn)
            st = analyze(im)
            for style in STYLES.values():
                _, rep = solve(im, st, style)
                p = rep["final_params"]
                at_limit = min(abs(p["exposure"] - style.exposure_limit[0]), abs(p["exposure"] - style.exposure_limit[1])) < 1e-6
                if not at_limit:
                    self.assertLess(abs(rep["result"]["key"] - rep["targets"]["key"]), 0.3, (fn.__name__, style.name))

    def test_exposure_respects_limits_and_direction(self):
        _, im = _scene(desert)
        st = analyze(im)
        p, rep = plan(st, get_style("blue_night"))
        self.assertLess(p.exposure, -1.0)
        self.assertGreaterEqual(p.exposure, get_style("blue_night").exposure_limit[0])
        up = StyleSpec(name="up", key=6.0)
        some_room = analyze(im * 4.0)                        # highlights may rise only to the ceiling
        p2, _ = plan(some_room, up)
        self.assertGreater(p2.exposure, 0.0)
        self.assertLessEqual(some_room.stops["p99"] + p2.exposure, up.highlight_ceiling + 1e-9)
        no_room = analyze(im * 16.0)                         # already above the ceiling: never push up
        self.assertGreater(no_room.stops["p99"], up.highlight_ceiling)
        self.assertLessEqual(plan(no_room, up)[0].exposure, 0.0)

    def test_mono_wash_concentrates_hue_on_anchor(self):
        _, im = _scene(desert)
        st = analyze(im)
        _, rep = solve(im, st, get_style("mono_wash"))
        self.assertGreater(rep["result"]["hue_conc"], st.hue_conc + 0.4)
        self.assertLess(_hue_dist(rep["result"]["mean_hue"], rep["palette"]["anchor"]), 30.0)
        self.assertGreater(rep["result"]["palette_fit_after"], rep["palette"]["fit_before"])

    def test_palette_strength_adapts_to_the_photo(self):
        # a photo already on the palette is completed; one off it is only nudged
        on, off = analyze(_scene(fire)[1]), analyze(_scene(blue_dusk)[1])
        p_on, r_on = plan(on, get_style("mono_wash"))
        p_off, r_off = plan(off, get_style("mono_wash"))
        self.assertGreater(r_on["palette"]["adapt"], 0.9)
        self.assertLess(r_off["palette"]["adapt"], 0.6)
        self.assertGreater(p_on.palette_pull, p_off.palette_pull * 1.5)

    def test_wash_scales_with_scene_colourfulness(self):
        grey = analyze(_scene(fog)[1])                       # nearly neutral scene
        vivid = analyze(_scene(fire)[1])
        w_grey = plan(grey, get_style("fire_ramp"))[0].tint_mids[1]
        w_vivid = plan(vivid, get_style("fire_ramp"))[0].tint_mids[1]
        from cineforge_engine.planner.tonalgrade import EDITOR_WARM
        self.assertLess(w_grey, 0.012 + EDITOR_WARM[1])      # the palette's wash stays small; the measured
                                                             # editor warmth comes on top of it
        self.assertGreater(w_vivid, w_grey)

    def test_fire_ramp_hue_rises_with_tone(self):
        yy, xx = np.mgrid[0:96, 0:128]                       # exactly neutral ramp: the hue ramp must come from the grade
        im = np.repeat((0.01 + 0.8 * (xx / 128.0) ** 2)[..., None], 3, axis=-1)
        out_p, _ = solve(im, analyze(im), get_style("fire_ramp"))
        from cineforge_engine.pipeline import grade_linear
        got = analyze(grade_linear(im, out_p))
        hues = [np.degrees(np.arctan2(b, a)) % 360.0 for a, b in got.zone_ab]
        self.assertLess(hues[0], hues[1])
        self.assertLess(hues[1], hues[2])

    def test_sky_only_desaturated_when_present(self):
        d, f = analyze(_scene(desert)[1]), analyze(_scene(fire)[1])
        self.assertTrue(plan(d, get_style("desert_neutral"))[0].hue_vs_sat)
        self.assertFalse(plan(f, get_style("desert_neutral"))[0].hue_vs_sat)

    def test_strength_scales_monotonically(self):
        _, im = _scene(desert)
        st = analyze(im)
        e = [abs(plan(st, get_style("blue_night"), k)[0].exposure) for k in (0.25, 0.5, 1.0)]
        self.assertTrue(e[0] < e[1] < e[2])

    def test_params_roundtrip_with_palette(self):
        _, im = _scene(desert)
        p, _ = solve(im, analyze(im), get_style("graphic_saturated"))
        self.assertEqual(GradeParams.from_json(p.to_json()), p)
        self.assertEqual(StyleSpec.from_json(get_style("fire_ramp").to_json()), get_style("fire_ramp"))


class TestAuto(unittest.TestCase):
    def test_auto_grade_output(self):
        _, im = _scene(fog)
        out, params, report = auto_grade(im)
        self.assertEqual(out.shape, im.shape)
        self.assertTrue(np.all(np.isfinite(out)) and out.min() >= 0.0 and out.max() <= 1.0)
        self.assertEqual(report["plan"]["style"], "atmosphere+mono_cool")
        self.assertEqual(auto_grade(im, preset="cold_haze")[2]["plan"]["style"], "cold_haze")
        json.dumps(report)

    def test_cli_auto_and_analyze(self):
        OUT.mkdir(exist_ok=True)
        enc, _ = _scene(desert)
        src, dst = OUT / "auto test src.png", OUT / "auto test dst.png"
        rep, par = OUT / "auto test report.json", OUT / "auto test params.json"
        save_image(src, enc, 8)
        self.assertEqual(main(["analyze", str(src)]), 0)
        self.assertEqual(main(["styles"]), 0)
        self.assertEqual(main(["auto", str(src), str(dst), "--preset", "mono_wash", "--report", str(rep),
                               "--save-params", str(par)]), 0)
        self.assertEqual(json.loads(rep.read_text(encoding="utf-8"))["plan"]["style"], "mono_wash")
        GradeParams.from_json(par.read_text(encoding="utf-8"))
        self.assertEqual(main(["grade", str(src), str(OUT / "auto test regrade.png"), "--params", str(par)]), 0)


if __name__ == "__main__":
    unittest.main()
