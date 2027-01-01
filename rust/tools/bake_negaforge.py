"""Bakes the negative films and print papers for the Rust app, with the Python 2.0 engine as the only source of the numbers.
Usage: env/cf/python.exe rust/tools/bake_negaforge.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src/negaforge"), str(ROOT / "src/colorforge"), str(ROOT / "src/chromeforge")]
import colour
import numpy as np

import cfb
import nstudio
import catalog
import frontend as FE
import runner as RN
from dispe_engine import pipeline as P, upsampling as U
from dispe_engine.spectral_data import get_db, get_film_latitude_spec

OUT = ROOT / "rust/data/negaforge"
D50 = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]


def latitude_limits(film):
    """The exposure window of 'original stops', as the engine finds it on the green curve (_apply_sensor_to_film_latitude_mapping)."""
    le = film.log_exposure; on = np.gradient(film.density_curves[:, 1], le) >= 0.08; k = np.log10(2.0)
    lo, hi = (max(float(le[np.argmax(on)]) + 0.08, -2.25), min(float(le[len(le) - 1 - np.argmax(on[::-1])]) - 0.08, 2.25)) if on.any() else (-1.95, 1.95)
    return [min(lo / k, -4.5), max(hi / k, 4.5)]


def planck_locus():
    """CCT and CIE 1960 uv along the Planckian locus, 0.1 % apart."""
    cm = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]; wl = cm.wavelengths * 1e-9; T = np.geomspace(1200, 40000, 3600)
    XYZ = np.stack([colour.colorimetry.planck_law(wl, t) @ cm.values for t in T]); return np.c_[T, colour.xy_to_UCS_uv(colour.XYZ_to_xy(XYZ))]


def linear_of(film, paper, st):
    """The engine's wide-latitude print calibration is a per-channel gain, a 3x3 mix about the mean, and a soft knee on the mean. Each is read out of the engine itself."""
    f = lambda h: P._apply_wide_latitude_print_calibration(np.asarray(h, float)[None], film, paper, st["light"], st["S_raw"])[0]
    e = 1e-3; L = np.stack([f([np.eye(3)[k] * e])[0] / e for k in range(3)], 1)  # inside the knee's straight part
    wide = bool(get_film_latitude_spec(film.stock)["is_wide_latitude"]); cine = st["light"] == "cine_bell_howell_rgb" or paper.support == "film"
    knee = (0.44 if cine else 0.38) if (wide or cine) else 0.0
    x = np.random.default_rng(0).uniform(-3, 3, (500, 3)); y = x @ L.T; m = y.mean(1, keepdims=True); c = 0.18
    m2 = np.where(np.abs(m) > c, np.sign(m) * (c + knee * np.tanh((np.abs(m) - c) / (knee * 1.35))), m) if knee else m
    assert np.abs(m2 + y - m - f(x)).max() < 1e-8, "the engine's print calibration has another form"
    return L, knee


def main():
    db = get_db(); a = {}; films, papers = {}, {}
    C, _ = db.get_camera_sensitivity(FE.BRIDGE); up = U._UPSAMPLER
    shape = colour.SpectralShape(380, 780, 5)
    R = colour.characterisation.read_training_data_rawtoaces_v1().copy().align(shape).values
    S = [colour.colorimetry.reshape_sd(colour.colorimetry.datasets.illuminants.SDS_BASIS_FUNCTIONS_CIE_ILLUMINANT_D_SERIES[k], shape=shape).values for k in ("S0", "S1", "S2")]
    a.update(wl=db.wavelengths, cmf=db.cie_xyz_cmfs, bridge=C, surfaces=np.c_[R, np.full(len(R), 0.18)].T, daylight=np.stack(S, 1), locus=planck_locus(),
             lift=up.get_camera_coeff_lut("UNIVERSAL", C).reshape(-1, 3), status_m=db.status_M)
    a["d55"] = db.get_standard_illuminant("D55")
    I = db.get_standard_illuminant("D50"); W = I[:, None] * db.cie_xyz_cmfs / np.sum(I * db.cie_xyz_cmfs[:, 1])
    to = lambda xyz, cs: colour.XYZ_to_RGB(xyz, colour.RGB_COLOURSPACES[cs], illuminant=D50, chromatic_adaptation_transform="Bradford", apply_cctf_encoding=False)
    a["lighttable"] = to(W, "sRGB")
    gran = json.loads((Path(db.data_dir) / "granularity.json").read_text())
    for f in catalog.FILMS:
        s = f["id"]; p = db.load_profile(s); spec = get_film_latitude_spec(s); cine = s.startswith(RN.IIE_UNMEASURED); rms, grid, shp = RN.film_granularity(s)
        a.update({f"{s}/sens": p.sensitivity_linear, f"{s}/ref": db.get_standard_illuminant(p.reference_illuminant), f"{s}/loge": p.log_exposure, f"{s}/curves": p.density_curves.T, f"{s}/dyes": p.channel_density, f"{s}/base": p.base_density,
                  f"{s}/rms": rms, f"{s}/rms_shape": shp, f"{s}/net": grid,
                  f"{s}/dir": (np.asarray(P.NegativeConfig().dir_matrix_base, float) if cine else RN.dir_matrix(p) / 0.85)})
        films[s] = dict(dir="engine" if cine else "measured", native=[float(spec["ev_toe"]), float(spec["ev_shoulder"])], original=latitude_limits(p), recommended=f["recommended_paper"], chroma=RN.film_chroma_gain(s))
        for q in catalog.papers_for(s):
            pid = q["id"]; st = RN.print_setup(s, nstudio.PrintConfig(print_stock=pid, use_printer_points=True)); pp = st["paper"]; cal = RN.load_print_calibration(s, pid); L, knee = linear_of(p, pp, st); k = f"{s}/{pid}"
            assert st["gains"] is None or np.allclose(st["gains"], 1, atol=1e-12)
            A = np.asarray(cal["A"], float) if cal else np.eye(3); b = np.asarray(cal["b"], float) if cal else np.zeros(3); g = films[s]["chroma"]
            G = g * np.eye(3) + (1 - g) / 3  # the film's chroma gain, as a matrix
            a.update({f"{k}/light": st["W_enl"], f"{k}/mix": L, f"{k}/aim": RN.paper_aim(pp) + RN.lad_timing(s, pid), f"{k}/calib": G @ A, f"{k}/shift": G @ b}); films[s].setdefault("knee", {})[pid] = knee
            if pid not in papers:
                Iv = db.get_standard_illuminant(pp.viewing_illuminant); n = np.sum(Iv * db.cie_xyz_cmfs[:, 1]); Wv = Iv[:, None] * db.cie_xyz_cmfs / n
                if pp.viewing_illuminant != "D50":
                    Wv = colour.adaptation.chromatic_adaptation_VonKries(Wv, Iv @ db.cie_xyz_cmfs / n, colour.xy_to_XYZ(D50), "Bradford")
                a.update({f"{pid}/loge": pp.log_exposure, f"{pid}/curves": pp.density_curves.T, f"{pid}/dyes": pp.channel_density, f"{pid}/base": pp.base_density, f"{pid}/view": to(Wv, "Display P3")}); papers[pid] = {}
        print(s, films[s], flush=True)
    assert RN.NEG_CLOUD_UM == 4.5 and nstudio.PREVIEW_SIDE == 1400
    cfb.write(OUT / "films.cfb", a, dict(films=films, gran_source=gran.get("_doc", "")))
    (OUT / "lists.json").write_text(json.dumps(dict(films=catalog.FILMS, papers=catalog.PAPERS, formats=nstudio.FORMATS, physics=nstudio.PHYSICS_DEFAULTS, adjust=nstudio.ADJUST_DEFAULTS), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
