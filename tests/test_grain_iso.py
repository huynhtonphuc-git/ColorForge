"""ISO RMS granularity (2026-12-05): ChromeForge's grain, read through the 48 um circular aperture at gross diffuse visual density
1.0 (ISO 5-3, granularity.py), equals the data sheet's RMS at any pixel pitch; and its colour statistics stay in the range measured
on private non-JPEG Kodachrome scans. Run: env\cf\python.exe -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "chromeforge")]
import fastops  # noqa: E402
import film  # noqa: E402
import granularity  # noqa: E402
import physical_grain as pg  # noqa: E402

STOCKS = ["kodachrome_64", "velvia_50_sheet", "ektachrome_100d_sheet"]


def _stock(name):
    p = ROOT / "data" / "stocks" / f"{name}.cfstock.json"
    if not p.exists():
        pytest.skip(f"no stock {name}")
    return film.Stock(p)


def _flat(st, upx, n, **kw):
    V = granularity.visual_density(st.base[None, :] + st.amounts @ st.dye.T)
    lh = float(np.interp(1.0, V[::-1], st.loge[::-1]))
    g = pg.apply(st, np.full((n, n, 3), lh, np.float32), upx, cloud_um=3.0 if st.process == "K-14" else 4.5, seed=3, **kw)
    cv = fastops.curves(st)
    a = np.stack([cv.amount(g[..., k], k) for k in range(3)], -1)
    return a, st.base + a @ st.dye.T


@pytest.mark.parametrize("name", STOCKS)
@pytest.mark.parametrize("upx", [2.0, 5.9, 12.0])
def test_sheet_rms_at_any_pitch(name, upx):
    st = _stock(name)
    _, sd = _flat(st, upx, int(min(1400, max(600, 900 * 5.9 / upx))))
    m = granularity.rms_granularity(granularity.visual_density(sd), upx)
    assert abs(m / st.rms - 1.0) < 0.06, (name, upx, m, st.rms)


def _scan_stats(name, **kw):
    """Grain read like the scans were measured (research/analysis/grain): R/G/B band densities at 11 um, high-passed at 6 px."""
    import cv2
    st = _stock(name)
    _, sd = _flat(st, 11.0, 700, **kw)
    wl = granularity.WL; T = 10.0 ** -sd
    D = np.stack([-np.log10(T[..., (wl >= lo) & (wl < lo + 100)].mean(-1)) for lo in (600, 500, 400)], -1).astype(np.float32)
    return granularity.channel_stats(D - cv2.GaussianBlur(D, (0, 0), 6.0))


def test_colour_grain_matches_scans():
    s = _scan_stats("kodachrome_64")
    assert 0.20 < s["chroma_luma"] < 0.40, s      # private non-JPEG Kodachrome scans 0.22-0.36
    assert s["corr_rg"] > 0.55 and s["corr_gb"] > 0.65, s
    assert _scan_stats("kodachrome_64", clump_weight=0.0)["chroma_luma"] > 0.45   # one-scale v2 grain: the RGB speckle


# ---- NegaForge (runner.iso_grain): each film's sheet RMS per Status M layer at net density 1.0, 48 um ----
def _nega():
    sys.path[:0] = [str(ROOT / "src" / "negaforge")]
    import dispe_engine.pipeline as P
    import dispe_engine.spectral_data as SD
    import runner
    SD._DB_INSTANCE = SD.SpectralDatabase(ROOT / "src" / "negaforge" / "data_rebuilt")
    return P, SD.get_db(), runner


@pytest.mark.parametrize("film,upx", [("kodak_portra_400", 3.0), ("kodak_vision3_500t", 9.0), ("fujifilm_pro_400h", 6.0)])
def test_negaforge_sheet_rms(film, upx):
    P, db, runner = _nega()
    prof = db.load_profile(film); target, _, _ = runner.film_granularity(film)
    sm = lambda D: -np.log10(np.maximum(runner._T_neg(D, prof) @ db.status_M, 1e-8))
    dmin = sm(np.zeros((1, 1, 3)))[0, 0]
    hs = np.linspace(-3, 3, 241)
    D0, _, _ = P.apply_stage3_sublayer_sensitometry(np.ones((1, len(hs), 3)) * (0.18 * 10 ** hs)[None, :, None], prof)
    M = sm(D0)[0] - dmin; n = int(max(500, 800 * 6 / upx))
    cfg = P.NegativeConfig(film_stock=film, enable_grain=True)
    for c in range(3):
        h = float(np.interp(1.0, M[:, c], hs))
        D0, Ds, _ = P.apply_stage3_sublayer_sensitometry(np.full((n, n, 3), 0.18 * 10 ** h), prof)
        m = granularity.rms_granularity(sm(runner.iso_grain(D0, Ds, prof, upx, cfg))[..., c], upx) / 1000.0
        assert abs(m / target[c] - 1.0) < 0.08, (film, "RGB"[c], m * 1000, target[c] * 1000)


def test_negaforge_films_differ():
    _, _, runner = _nega()
    g = {f: runner.film_granularity(f)[0][1] for f in ("kodak_ektar_100", "kodak_portra_160", "kodak_portra_400", "kodak_portra_800")}
    assert g["kodak_ektar_100"] < g["kodak_portra_160"] < g["kodak_portra_400"] < g["kodak_portra_800"]
