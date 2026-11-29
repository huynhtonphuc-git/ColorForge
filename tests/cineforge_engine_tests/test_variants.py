"""Preview -> choose -> finish, and the cinema dial."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cineforge_engine.analysis.stats import analyze
from cineforge_engine.planner.recommend import recommend_look
from cineforge_engine.planner.tonalgrade import solve
from cineforge_engine.variants import finish_file, preview_file


def photo(h=240, w=360, seed=5):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 0.25 + 0.5 * xx / w
    img = np.stack([base * 1.05, base * (0.8 + 0.2 * yy / h), base * 0.7], -1) + rng.normal(0, 0.02, (h, w, 3))
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


class TestVariants(unittest.TestCase):
    def test_preview_then_finish_gives_the_same_look_at_full_size(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in photo.png"
            cv2.imwrite(str(src), photo())
            doc = preview_file(src, Path(d) / "pv", n_film=0)
            labels = [l["label"] for l in doc["looks"]]
            from cineforge_engine.vision import depth
            self.assertEqual(len(labels), 3 if depth.available() else 2)   # cinema deep, (+ depth,) cinema
            self.assertTrue(labels[0].startswith("cinema deep") and labels[-1].startswith("cinema:"))
            self.assertTrue((Path(d) / "pv" / "in photo__looks.jpg").exists())
            rep = finish_file(Path(d) / "pv" / "in photo.looks.json", 1, Path(d) / "full.png")
            self.assertEqual(rep["size"], [360, 240])             # output resolution = input resolution
            full = cv2.imread(str(Path(d) / "full.png")).astype(np.float64)
            small = cv2.imread(str(Path(d) / "pv" / "in photo__1.jpg")).astype(np.float64)
            self.assertLess(abs(full.mean() - small.mean()), 2.0)  # same grade (JPEG vs PNG, 8-bit levels)
            with self.assertRaises(ValueError):
                finish_file(Path(d) / "pv" / "in photo.looks.json", 9, Path(d) / "x.png")
            json.loads((Path(d) / "pv" / "in photo.looks.json").read_text(encoding="utf-8"))

    def test_in_memory_api_matches_the_preview_tile(self):
        from cineforge_engine.color.spaces import SRGB, WORKING, convert, srgb_eotf
        from cineforge_engine.variants import finish_image, preview_image
        im = convert(srgb_eotf(photo()[..., ::-1].astype(np.float64) / 255.0), SRGB, WORKING)
        res = preview_image(im, n_film=0)
        self.assertEqual(res["neutral_rgb"].dtype, np.uint8)
        look = res["looks"][0]
        self.assertTrue(look["label"].startswith("cinema deep"))
        kept = json.loads(json.dumps({k: v for k, v in look.items() if k != "image_rgb"}, default=float))
        full = finish_image(im, kept)
        self.assertEqual(full.shape, im.shape)                     # output resolution = input resolution
        got = (np.clip(full, 0, 1) * 255 + 0.5).astype(np.uint8).astype(np.float64)
        self.assertLess(float(np.abs(got - look["image_rgb"]).mean()), 1.0)   # same grade as the preview tile

    def test_cinema_dial_lowers_key_and_colour_and_zero_changes_nothing(self):
        from cineforge_engine.color.spaces import SRGB, WORKING, convert, srgb_eotf
        im = convert(srgb_eotf(photo()[..., ::-1].astype(np.float64) / 255.0), SRGB, WORKING)
        st = analyze(im)
        spec, _ = recommend_look(st, 13.0, "day_soft", "natural")
        p0, r0 = solve(im, st, spec)
        p00, _ = solve(im, st, replace(spec, cine=0.0))
        self.assertEqual(p0.to_dict(), p00.to_dict())
        _, r1 = solve(im, st, replace(spec, cine=0.8))
        self.assertLess(r1["result"]["key"], r0["result"]["key"] - 0.3)
        self.assertLess(r1["result"]["chroma_p95"], r0["result"]["chroma_p95"])


if __name__ == "__main__":
    unittest.main()
