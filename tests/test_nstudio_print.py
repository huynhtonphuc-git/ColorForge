"""NegaForge studio print path (2026-12-21): a preview prints a finite picture, a 1:1 tile in negative view is the region's own
negative, and a preview printing on the page thread while the worker swaps the negative (film change) never fails: the print
works on one consistent negative + tables (a 500 'KeyError st' was found by the UI test). Run: env\\cf\\python.exe -m pytest tests -q"""
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "negaforge")]
import frontend as FE  # noqa: E402
import nstudio as NS  # noqa: E402
import runner as RN  # noqa: E402

FILMS = ("kodak_portra_400", "kodak_gold_200")


def _neg(film, h=48, w=64):
    """A small grey ramp developed by the engine, as the studio holds it."""
    raw = np.repeat(np.geomspace(0.01, 0.9, w)[None, :, None], h, 0) * np.ones(3)
    cfg = FE.negative_config(film, 5500.0, 0.0, enable_grain=False)
    return dict(D_neg_cmy=RN.develop_negative(raw, cfg, spectra=False)["D_neg_cmy"])


def _studio():
    st = NS.Studio(); s = NS.Session("synthetic.dng"); negs = {f: _neg(f) for f in FILMS}
    st._swap(s, negs[FILMS[0]], dict(NS.PHYSICS_DEFAULTS, film=FILMS[0])); st.current = s
    return st, s, negs


def test_preview_prints_finite():
    st, s, _ = _studio()
    p3 = st._print(s, s.neg["D_neg_cmy"], dict(NS.ADJUST_DEFAULTS))
    assert p3.shape == s.neg["D_neg_cmy"].shape and np.isfinite(p3).all()
    assert p3[..., 1].mean() > 0.01  # not black


def test_print_during_film_change():
    st, s, negs = _studio(); adj = dict(NS.ADJUST_DEFAULTS); errors = []; stop = threading.Event()

    def worker():  # the worker thread: film changes back and forth
        i = 0
        while not stop.is_set():
            i += 1; f = FILMS[i % 2]; st._swap(s, negs[f], dict(NS.PHYSICS_DEFAULTS, film=f))

    t = threading.Thread(target=worker); t.start()
    try:
        for k in range(12):  # the page thread: previews with changing printer lights
            try:
                p3 = st._print(s, s.neg["D_neg_cmy"], dict(adj, red=float(k % 3)))
                assert np.isfinite(p3).all()
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
    finally:
        stop.set(); t.join()
    assert not errors, errors


def test_lighttable_is_the_region():
    st, s, _ = _studio(); D = s.neg["D_neg_cmy"]
    whole = st._lighttable(s.physics["film"], D); part = st._lighttable(s.physics["film"], D[10:20, 5:30])
    assert part.shape[:2] == (10, 25) and np.allclose(part, whole[10:20, 5:30])
