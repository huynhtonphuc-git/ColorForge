"""Bakes each slide film's solved data for the Rust app, with the Python 2.0 engine as the only source of the numbers.
Usage: env/cf/python.exe rust/tools/bake_chromeforge.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src/colorforge"), str(ROOT / "src/chromeforge")]
import colour
import numpy as np

import cfb
import film
import film_develop
import granularity
import grain
import looks
import spectral_exposure
import studio
import viewing_optics
import scanner_optics

OUT = ROOT / "rust/data/chromeforge"


def main():
    for sid in sorted(set(studio.FILM_STOCK.values())):
        st = film.Stock(ROOT / "data/stocks" / f"{sid}.cfstock.json"); M, _ = film.fit_exposure_matrix(st, film.daylight(5500)); sp = spectral_exposure.build_table(st)
        lamp = studio.Studio._lamp(st); dev = film_develop.load(film_develop.file(st)) if film_develop.file(st).exists() else {}
        a = dict(loge=st.loge, amounts=st.amounts, D=st.D, dye=st.dye, base=st.base, M=M, M32=sp["M"], log_phi=sp["log_phi"], lamp=lamp, v_k=grain.unit_visual_density(st, film.CMF[:, 1], lamp))
        for k in ("table", "weights", "sigmas_um"):
            if k in dev:
                a["dev_" + k] = np.asarray(dev[k], np.float32 if k != "sigmas_um" else np.float64)
        meta = dict(name=st.name, process=st.process, iso=float(st.iso), rms=float(st.rms))
        if dev:
            meta.update(dev_x0=float(dev["x0"]), dev_step=float(dev["step"]))
        cfb.write(OUT / f"{sid}.cfb", a, meta); print(sid, meta, {k: v.shape for k, v in a.items()}, flush=True)
    cfb.write(OUT / "common.cfb", dict(cmf=film.CMF, projector_lamp=viewing_optics.projector_lamp_spectrum(3200), visual_product=granularity.VISUAL_PRODUCT))
    cards = {}
    for f in studio.FILM_STOCK:
        graded = f in studio.FILM_LOOK; base = studio.FILM_BASE.get(f, f)
        cards[f] = dict(stock=studio.FILM_STOCK[f], tag=studio.FILM_TAG[f], base=base, defaults=studio.film_defaults(f), acutance=studio.film_acutance(f) if graded else None,
                        profile=studio.FILM_PROFILE.get(base) if graded else studio.pde_profile(f), look=looks.load(studio.FILM_LOOK[f]) if graded else None)
    import server
    scan = {k: list(v) for k, v in scanner_optics._mc_weights().items()}
    (OUT / "cards.json").write_text(json.dumps(dict(cards=cards, films=server.FILMS, formats=server.FORMATS, scanner_weights=scan), indent=1, default=lambda v: v.tolist()), encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src/colorforge_app")); main()
