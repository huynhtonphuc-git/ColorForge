"""Two-stage look choice: tone and light pick the tonal style, colour picks the palette grade.

The point of these tests is independence: changing only the colours must not change the tonal
style, and changing only the light level must not change the palette. Synthetic scenes only.
"""
import json
import unittest
from pathlib import Path

import numpy as np

from cineforge_engine.analysis import analyze, palette_fit
from cineforge_engine.auto import auto_grade
from cineforge_engine.cli import main
from cineforge_engine.color.spaces import WORKING, SRGB, convert, srgb_eotf
from cineforge_engine.imageio import load_image, read_exposure, save_image
from cineforge_engine.planner import recommend_look, recommend_palette, recommend_tonal, scene_ev, solve
from cineforge_engine.styles import PALETTES, TONAL, compose

OUT = Path(__file__).resolve().parents[2] / "output" / "cineforge_engine"
DAY_EV, NIGHT_EV = 14.5, 3.0


def scene(top, bottom, lo, hi, h=96, w=128, match_tone=False):
    """Two colours (top / bottom half) under a left-to-right brightness ramp lo..hi (sRGB scale).

    match_tone=True scales both colours to the same luminance, so scenes built from different
    colours have the SAME tonal structure and differ only in colour.
    """
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(0)
    if match_tone:
        cols = [convert(srgb_eotf(np.array(c) / 255.0), SRGB, WORKING) for c in (top, bottom)]
        cols = [c / float(c @ WORKING.luma) for c in cols]
        ramp = srgb_eotf(lo + (hi - lo) * (xx / w))[..., None] * (1.0 + rng.normal(0, 0.01, (h, w, 1)))
        return np.where((yy / h < 0.5)[..., None], cols[0], cols[1]) * ramp * 0.6
    c = np.where((yy / h < 0.5)[..., None], np.array(top) / 255.0, np.array(bottom) / 255.0)
    s = c * (lo + (hi - lo) * (xx / w)[..., None])
    s = np.clip(s + rng.normal(0, 0.01, s.shape), 0, 1)
    return convert(srgb_eotf(s), SRGB, WORKING)


COLOURS = {
    "blue": ((40, 60, 140), (30, 50, 120)),
    "orange": ((230, 130, 40), (210, 110, 30)),
    "green": ((60, 150, 60), (90, 170, 80)),
    "neon": ((230, 40, 160), (40, 200, 160)),
    "teal_orange": ((90, 170, 240), (230, 150, 70)),
}


def _hue_dist(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


class TestStagesAreIndependent(unittest.TestCase):
    def test_tonal_style_ignores_colour(self):
        # tonally identical scenes in five different colour schemes -> identical tonal ranking
        for ev, want in ((DAY_EV, "day_hard"), (NIGHT_EV, "night")):
            ranks = []
            for name, (a, b) in COLOURS.items():
                st = analyze(scene(a, b, 0.05, 1.0, match_tone=True))
                r = recommend_tonal(st, ev)
                self.assertEqual(r[0].name, want, (name, ev))
                ranks.append([(x.name, round(x.score, 2)) for x in r])
            self.assertTrue(all(r == ranks[0] for r in ranks), ranks)

    def test_tonal_affinity_uses_no_colour_feature(self):
        colour = {"mean_chroma", "chroma_p95", "neutral_frac", "hue_conc", "warm_frac", "cool_frac",
                  "warm_cool_mix", "sky_frac", "skin_frac", "mono_fit", "comp_gain"}
        tone = {"scene_ev", "key", "spread", "dark_frac", "bright_frac", "haze", "local_contrast"}
        for t in TONAL.values():
            self.assertFalse({a[0] for a in t.affinity} & colour, t.name)
            self.assertTrue(set(t.palettes) <= set(PALETTES), t.name)
        for p in PALETTES.values():
            self.assertFalse({a[0] for a in p.affinity} & tone, p.name)

    def test_same_light_different_palettes(self):
        got = {}
        for name in ("blue", "orange", "teal_orange"):
            spec, info = recommend_look(analyze(scene(*COLOURS[name], 0.05, 0.9)), NIGHT_EV)
            self.assertEqual(info["tonal"], "night")
            got[name] = info["palette"]
        self.assertEqual(got["blue"], "mono_cool")
        self.assertIn(got["orange"], ("fire_ramp", "mono_warm"))
        self.assertEqual(got["teal_orange"], "complementary")
        self.assertEqual(len(set(got.values())), 3)

    def test_same_colour_different_light(self):
        st = analyze(scene(*COLOURS["blue"], 0.05, 1.0))
        day, night = recommend_look(st, DAY_EV)[1], recommend_look(st, NIGHT_EV)[1]
        self.assertNotEqual(day["tonal"], night["tonal"])
        self.assertEqual(day["palette"], night["palette"])

    def test_exif_ev_separates_night_from_dark_day(self):
        st = analyze(scene(*COLOURS["green"], 0.05, 1.0))        # identical pixels
        self.assertEqual(recommend_tonal(st, NIGHT_EV)[0].name, "night")
        self.assertNotEqual(recommend_tonal(st, DAY_EV)[0].name, "night")
        self.assertEqual(scene_ev(st, 10.0), (10.0 + st.median, "exif"))
        self.assertEqual(scene_ev(st)[1], "image")


class TestPaletteFollowsPhoto(unittest.TestCase):
    def test_free_anchor_lands_on_photo_hue(self):
        st = analyze(scene(*COLOURS["green"], 0.05, 1.0))
        spec, info = recommend_look(st, DAY_EV)
        self.assertEqual(info["palette"], "mono_free")
        _, rep = solve(scene(*COLOURS["green"], 0.05, 1.0), st, spec)
        self.assertLess(_hue_dist(rep["palette"]["anchor"], st.mean_hue), 10.0)
        self.assertLess(_hue_dist(rep["result"]["mean_hue"], st.mean_hue), 10.0)   # green stays green

    def test_complementary_pair_is_fitted_on_the_warm_cool_axis(self):
        st = analyze(scene(*COLOURS["teal_orange"], 0.05, 1.0))
        spec, info = recommend_look(st, DAY_EV)
        names = [r["name"] for r in info["palette_ranking"]]
        self.assertIn("complementary", names[:2])                # sky over warm ground may also read warm_neutral
        comp = info["palette_ranking"][names.index("complementary")]
        self.assertTrue(40.0 <= comp["anchor"] <= 95.0)
        for pk, _ in st.dominant_hues[:2]:
            self.assertLess(min(_hue_dist(pk, a) for a in (comp["anchor"], comp["anchor"] + 180.0)), 25.0)

    def test_off_axis_pair_is_not_forced_onto_skin_axis(self):
        # magenta/green has no warm/cool pair: the photo keeps its own palette instead of being
        # dragged to orange/teal (or, worse, having skin tones pulled to green or magenta).
        st = analyze(scene(*COLOURS["neon"], 0.05, 1.0))
        self.assertEqual(recommend_look(st, DAY_EV)[1]["palette"], "natural")
        # at night the same colours may also be read as coloured light; never as a warm/cool pair
        self.assertIn(recommend_look(st, NIGHT_EV)[1]["palette"], ("natural", "neon"))

    def test_free_range_fit(self):
        hist = [0.0] * 36
        hist[14] = 1.0                                           # 145 deg
        theta, fit = palette_fit(hist, (0.0,), (0.0, 360.0))
        self.assertLess(_hue_dist(theta, 145.0), 2.1)
        self.assertGreater(fit, 0.97)

    def test_fog_takes_its_own_cast(self):
        grey = recommend_look(analyze(scene((150, 155, 160), (140, 145, 150), 0.75, 1.0)), 11.0)[1]
        warm = recommend_look(analyze(scene((200, 160, 110), (190, 150, 100), 0.75, 1.0)), 11.0)[1]
        self.assertEqual((grey["tonal"], warm["tonal"]), ("atmosphere", "atmosphere"))
        self.assertEqual((grey["palette"], warm["palette"]), ("mono_cool", "mono_warm"))


class TestCompose(unittest.TestCase):
    def test_every_offered_combination_solves(self):
        im = scene(*COLOURS["teal_orange"], 0.05, 1.0)
        st = analyze(im)
        for t in TONAL.values():
            for pname in t.palettes:
                spec = compose(t, PALETTES[pname])
                self.assertEqual((spec.key, spec.spread), (t.key, t.spread))
                p, rep = solve(im, st, spec)
                self.assertTrue(np.isfinite(rep["result"]["key"]), spec.name)

    def test_overrides_and_errors(self):
        st = analyze(scene(*COLOURS["blue"], 0.05, 1.0))
        spec, info = recommend_look(st, DAY_EV, tonal="night", palette="fire_ramp")
        self.assertEqual(spec.name, "night+fire_ramp")
        with self.assertRaises(ValueError):
            recommend_look(st, tonal="nope")
        with self.assertRaises(ValueError):
            recommend_look(st, palette="nope")
        self.assertEqual({r.name for r in recommend_palette(st, "atmosphere")}, set(TONAL["atmosphere"].palettes))


class TestIO(unittest.TestCase):
    def test_raw_without_rawpy_says_how_to_fix(self):
        try:
            import rawpy  # noqa: F401
            self.skipTest("rawpy is installed; the missing-package path cannot be exercised")
        except ImportError:
            pass
        with self.assertRaises(RuntimeError) as cm:
            load_image(OUT / "missing.NEF")
        self.assertIn("pip install rawpy", str(cm.exception))

    def test_read_exposure(self):
        from PIL import Image
        OUT.mkdir(exist_ok=True)
        path = OUT / "exif test.jpg"
        im = Image.new("RGB", (8, 8), (120, 120, 120))
        ex = Image.Exif()
        sub = ex.get_ifd(0x8769)
        sub[33434], sub[33437], sub[34855] = 1 / 125, 8.0, 200
        im.save(path, exif=ex)
        got = read_exposure(path)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got["ev100"], np.log2(64 * 125) - 1.0, places=3)
        plain = OUT / "noexif test.png"
        save_image(plain, np.full((8, 8, 3), 0.5), 8)
        self.assertIsNone(read_exposure(plain))

    def test_cli_two_stage(self):
        OUT.mkdir(exist_ok=True)
        src, dst, rep = OUT / "look test src.png", OUT / "look test dst.png", OUT / "look test report.json"
        yy, xx = np.mgrid[0:64, 0:96]
        enc = np.where((yy < 32)[..., None], np.array([40, 60, 140]) / 255, np.array([30, 50, 120]) / 255) * (0.05 + 0.9 * (xx / 96)[..., None])
        save_image(src, enc, 8)
        self.assertEqual(main(["analyze", str(src), "--ev", "3"]), 0)
        self.assertEqual(main(["auto", str(src), str(dst), "--ev", "3", "--report", str(rep)]), 0)
        look = json.loads(rep.read_text(encoding="utf-8"))["look"]
        self.assertEqual((look["tonal"], look["palette"], look["scene_ev_source"]), ("night", "mono_cool", "exif"))
        self.assertEqual(main(["auto", str(src), str(dst), "--tonal", "dusk", "--palette", "natural"]), 0)


if __name__ == "__main__":
    unittest.main()
