"""The checker must trip on each failure it claims to detect, and stay quiet on a clean grade."""
import unittest

import numpy as np

from cineforge_engine.checker import check_grade


def _img():
    yy, xx = np.mgrid[0:64, 0:64]
    base = np.repeat((0.15 + 0.6 * xx / 64.0)[..., None], 3, axis=-1)
    base[:32, :32] = np.array([0.78, 0.56, 0.45])            # skin-like patch
    return base


class TestChecker(unittest.TestCase):
    def test_clean(self):
        a = _img()
        self.assertEqual(check_grade(a, a)["flags"], [])

    def test_skin_hue(self):
        a = _img()
        b = a.copy()
        b[:32, :32] = np.array([0.60, 0.66, 0.42])           # skin pushed to green
        self.assertIn("skin_hue", check_grade(a, b)["flags"])

    def test_skin_chroma(self):
        a = _img()
        b = a.copy()
        b[:32, :32] = np.array([0.95, 0.40, 0.18])
        self.assertIn("skin_chroma", check_grade(a, b)["flags"])

    def test_crushed_and_clipped(self):
        a = _img()
        self.assertIn("crushed_blacks", check_grade(a, np.clip(a * 3.0 - 1.2, 0, 1))["flags"])
        self.assertIn("clipped_whites", check_grade(a, np.clip(a * 3.0, 0, 1))["flags"])

    def test_garish(self):
        a = _img()
        b = a.copy()
        b[32:, :] = np.array([1.0, 0.0, 0.9])
        self.assertIn("garish", check_grade(a, b)["flags"])


class TestSheet(unittest.TestCase):
    def test_folder_to_sheets(self):
        import json
        from pathlib import Path

        from cineforge_engine.cli import main
        from cineforge_engine.imageio import save_image
        out = Path(__file__).resolve().parents[2] / "output" / "cineforge_engine"
        src = out / "sheet test in"
        src.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            save_image(src / f"photo {i}.png", np.clip(_img() * (0.5 + 0.4 * i), 0, 1), 8)
        (src / "broken.jpg").write_bytes(b"not an image")
        dst = out / "sheet test out"
        self.assertEqual(main(["sheet", str(src), str(dst), "--no-library"]), 0)
        table = json.loads((dst / "table.json").read_text(encoding="utf-8"))
        self.assertEqual(table["summary"]["photos"], 3)
        self.assertEqual([s["name"] for s in table["summary"]["skipped"]], ["broken.jpg"])
        self.assertTrue((dst / "sheet_00.jpg").stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
