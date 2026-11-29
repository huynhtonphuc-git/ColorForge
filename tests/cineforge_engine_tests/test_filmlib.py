"""Film library: light filter, one-film variants, and 'separation, not cast' in the planner."""
import unittest

import numpy as np

from cineforge_engine.reference import filmlib


def fake_lib(n=40, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return {"emb": emb, "film": np.arange(n) // 4, "films": np.array([f"Film {i}" for i in range(n // 4)]),
            "cls": np.array(["day_sunny" if i % 2 == 0 else "night_moon" for i in range(n)]),
            "files": np.array([f"f{i}.jpg" for i in range(n)]),
            "roles": rng.normal(0, 0.02, (n, 3, 2)).astype(np.float32),
            "share": np.full((n, 3), 1 / 3, np.float32), "light_hist": np.zeros((n, 36), np.float32),
            "bin_chroma": np.zeros((n, 36), np.float32), "chroma_p95": np.full(n, 0.05, np.float32),
            "tone": np.tile(np.array([-2.0, -5.0, 1.0], np.float32), (n, 1))}


class TestFilmLib(unittest.TestCase):
    def test_neighbours_respect_light_and_film_limit(self):
        lib = fake_lib()
        idx, sims = filmlib.neighbours(lib["emb"][0], lib, pool=10, per_film=1, classes=filmlib.LIGHT_FOR["day_hard"])
        self.assertEqual(idx[0], 0)                                   # itself is the nearest
        self.assertTrue(all(lib["cls"][i] == "day_sunny" for i in idx))
        self.assertEqual(len({int(lib["film"][i]) for i in idx}), len(idx))
        self.assertTrue(all(sims[a] >= sims[b] for a, b in zip(idx, idx[1:])))

    def test_night_photo_never_gets_day_frames(self):
        lib = fake_lib()
        idx, _ = filmlib.neighbours(lib["emb"][0], lib, classes=filmlib.LIGHT_FOR["night"])
        self.assertTrue(all(lib["cls"][i] == "night_moon" for i in idx))

    def test_light_class_from_tags(self):
        self.assertEqual(filmlib.light_class({"lighting_type": ["Daylight", "Sunny"]}), "day_sunny")
        self.assertEqual(filmlib.light_class({"lighting_type": ["Moonlight", "Artificial light"]}), "night_moon")
        self.assertEqual(filmlib.light_class({"lighting_type": ["Daylight", "Practical light"]}), "mixed")

    def test_role_cast_zero_keeps_the_photos_mid_balance(self):
        from cineforge_engine.analysis.stats import analyze
        from cineforge_engine.planner.recommend import recommend_look
        from cineforge_engine.planner.tonalgrade import plan
        from cineforge_engine.reference.design import PaletteDesign, register
        rng = np.random.default_rng(1)
        img = np.clip(0.18 * 2.0 ** rng.normal(0, 1.5, (96, 128, 1)) * np.array([1.0, 0.95, 0.9]), 1e-4, 8.0)
        st = analyze(img)
        des = PaletteDesign("t_cast", roles=[(-0.02, -0.03), (0.03, 0.04), (0.05, 0.06)], role_share=[0.3, 0.4, 0.3],
                            tone=[-0.5, -3.5, 1.5])
        washes = {}
        for cast in (1.0, 0.0):
            name = register(des, role_cast=cast)
            spec, _ = recommend_look(st, 12.0, "day_soft", name)
            washes[cast] = plan(st, spec)[1]["roles"]["washes"]
        self.assertGreater(washes[1.0][1][1], 0.01)                   # full cast: the mids are washed
        self.assertLess(washes[0.0][1][1], 1e-9)                      # separation only: the mids stay
        self.assertGreater(washes[0.0][0][1], 0.01)                   # but shadows still separate
        filmlib.unregister("design:t_cast")


if __name__ == "__main__":
    unittest.main()
