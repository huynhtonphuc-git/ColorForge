"""The slide films' simulated development, fast form (src/chromeforge/film_develop.py)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "chromeforge")]
import numpy as np, pytest, film, studio, first_developer_pde as pde, film_develop as F

CARDS = [c for c in studio.FILM_STOCK if c not in studio.FILM_LOOK]


@pytest.fixture(params=CARDS)
def card(request):
    return request.param, film.Stock(ROOT / "data" / "stocks" / f"{studio.FILM_STOCK[request.param]}.cfstock.json")


def test_every_film_has_its_own_and_defaults_are_as_simulated(card):
    c, S = card; p = pde.build_params(S, studio.pde_profile(c), interimage_strength=studio.film_defaults(c)["interimage"])
    assert F.file(S).exists() and S.name in str(F.load(F.file(S))["provenance"])
    assert p["interimage_strength"] == pytest.approx(p["sim"]["colour"]) and p["sim"]["edges"] == pytest.approx(1)
    assert .85 < pde.build_params(S, studio.pde_profile(c), texture=True)["sim"]["edges"] < 1.2


def test_even_greys_stay_the_sheets(card):
    for x in np.linspace(-3.1, 1.1, 23):
        g = np.full((32, 32, 3), x, np.float32); assert np.abs(F.apply(card[1], g, 12.0) - g).max() < 1e-3


def test_colour_separates_and_switches_off(card):
    g = np.full((32, 32, 3), -.8, np.float32); g[..., 0] -= .4; assert np.abs(F.apply(card[1], g, 12.0) - g).max() > .01
    assert np.abs(F.apply(card[1], g, 12.0, colour=0, edges=0) - g).max() < 1e-6


def test_smooth_and_never_backwards(card):
    S = card[1]
    for k in range(3):
        for other in (-1.8, -.8, .2):
            r = np.full((4, 4000, 3), other, np.float32); r[..., k] = np.linspace(-3, 1, 4000); s = F.share(S, F.apply(S, r, 12.0, edges=0))[0]
            assert np.abs(np.diff(s, axis=0)).max() < .01                                          # no jumps in any dye
            assert (np.maximum.accumulate(s[:, k]) - s[:, k]).max() < .01                          # more light never gives a layer more dye


def test_grey_edges_keep_the_sheets_sharpness(card):
    c, S = card; new = dict(pde.build_params(S, studio.pde_profile(c)), halation=(0., 0., 0.)); old = dict(new, sim=None)
    W = 4096; pitch = 36000 / W; x0 = float(np.interp(1.0, S.D[::-1, 1], S.loge[::-1])); xs = np.arange(W) / W
    for f in (5, 10, 20, 35):
        r = np.zeros((16, W, 3), np.float32) + np.float32(x0 + .004 * np.sin(2 * np.pi * round(f * 36) * xs))[None, :, None]
        a, b = (np.ptp(pde.apply(S, r, p, pitch)[0][8, W // 4:3 * W // 4, 1]) / .008 for p in (new, old)); assert abs(a - b) < .06, (c, f, a, b)


def test_graded_cards_keep_the_old_physics():
    assert "sim" not in studio.Studio._legacy_physics.__code__.co_names
