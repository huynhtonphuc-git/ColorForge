"""Reference outputs of the Python 2.0 NegaForge engine, stage by stage. Private: output/rust_golden.
Usage: env/cf/python.exe rust/tools/golden_nega.py [film paper wb stops cct duv]..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bake_negaforge  # noqa: F401  sets the paths and the engine's data
import colour
import numpy as np

import cfb
import fastprint as FP
import frontend as FE
import grade as GR
import nstudio
import runner as RN
from dispe_engine.pipeline import PrintConfig
import dispe_engine.pipeline as P

OUT = bake_negaforge.ROOT / "output/rust_golden"
CASES = [("kodak_portra_400", "kodak_endura_premier", 0., "film_native_stops", 5500., 0.), ("kodak_ektar_100", "kodak_portra_endura", 1., "keep_raw_stops", 3200., .006),
         ("fujifilm_pro_400h", "fujifilm_crystal_archive_typeii", 0., "film_native_stops", 7200., -.01), ("kodak_vision3_500t", "kodak_2383", 0., "film_native_stops", 3400., 0.), ("kodak_vision3_250d", "kodak_2393", 1., "keep_raw_stops", 5000., .002)]
MOVED = dict(brightness=.3, temp=30., tint=-20., contrast=25., highlights=-30., midtones=15., shadows=20., saturation=20., hl_hue=40., hl_amt=30., mid_hue=120., mid_amt=-20., sh_hue=220., sh_amt=40.)


def scene():
    """A made-up scene: ramps over 16 stops, saturated patches, hard edges and point lights."""
    r = np.random.default_rng(5); h, w = 300, 420; y, x = np.mgrid[0:h, 0:w]; s = (2.0 ** (x / w * 16 - 9))[..., None] * np.ones(3)
    s[150:] = np.kron(r.uniform(.01, 1.2, (5, 14, 3)), np.ones((30, 30, 1))); s[40:60, ::37] = 40; return s.astype(np.float32)


def main():
    RN.FAST_BLUR = True; P._gaussian_blur_2d = RN._cv_blur; sc = scene(); db = FE.get_db()
    lights = [(.3127, .3290), (.4476, .4074), (.30, .34), (.38, .36), (.2850, .2950)]
    cfb.write(OUT / "nega_light.cfb", dict(xy=np.array(lights), cct=np.array([FE.light_from_report(dict(colour=dict(white_xy=l))) for l in lights])))
    for film, paper, beta, stops, cct, duv in CASES:
        raw, _, _ = FE.scene_to_engine_raw(sc, dict(colour=dict(white_xy=[.3, .3]))) if 0 else (np.maximum(np.einsum("...k,jk->...j", sc.astype(float), FE.bridge_matrix(cct, duv)), 0), 0, 0)
        kw = dict(beta_adaptation=beta, latitude_mode=stops, exposure_ev=.4, film_format_mm=36 * 420 / 4080)
        cfg = lambda **k: FE.negative_config(film, cct, duv, **{**kw, **k}); dev = lambda **k: RN.develop_negative(raw, cfg(**k), spectra=False)["D_neg_cmy"]
        H0, _ = RN.lift_raw_to_film_exposure(raw_rgb=raw, camera_name=FE.BRIDGE, scene_cct=cct, scene_tint=duv, film_stock=film, beta_adaptation=beta, exposure_ev=.4)
        a = dict(scene=sc, matrix=FE.bridge_matrix(cct, duv), lift=H0, halation=P.apply_stage2_scatter_and_halation(H0, 36000 / 4080, cfg()), plain=dev(enable_halation=False, enable_dir_couplers=False), nograin=dev(), sep=dev(eta_dir=.85 * 1.5), grain=dev(enable_grain=True))
        D = a["nograin"]; pc = PrintConfig(print_stock=paper, exposure_slide_ev=.25, use_printer_points=True, printer_points_rgb=(27., 25., 21.)); st = RN.print_setup(film, FP._plain(pc))
        H = RN.print_glare(RN.print_exposure(D, st, FP._plain(pc)), pc); a["paper_logH"] = np.log10(H)
        p3 = lambda r: colour.XYZ_to_RGB(r["XYZ_print"], FP.P3, illuminant=FP.D50, chromatic_adaptation_transform="Bradford", apply_cctf_encoding=False)
        Hp = H * 10.0 ** FP.offsets(pc); a["print"] = p3(RN.print_from_exposure(Hp, st, FP._plain(pc))); a["moved"] = p3(RN.print_from_exposure(Hp, st, FP._plain(pc), grade=GR.make(MOVED)))
        a["lighttable"] = colour.cctf_decoding(P.compute_stage6_negative_spectra_and_densitometry(D, db.load_profile(film))["srgb_neg_lighttable"], function="sRGB")
        cfb.write(OUT / f"nega_{film}.cfb", {k: np.asarray(v, np.float64 if k == "matrix" else np.float32) for k, v in a.items()}, dict(film=film, paper=paper, beta=beta, stops=stops, cct=cct, duv=duv, moved=MOVED)); print(film, flush=True)


if __name__ == "__main__":
    main()
