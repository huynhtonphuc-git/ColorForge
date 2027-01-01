"""Reference outputs of the Python 2.0 ReversalForge engine on the cached small scans of real rolls. Private: output/rust_golden.
Usage: env/cf/python.exe rust/tools/golden_rev.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bake_reversalforge  # noqa: F401  sets the paths
import cv2
import numpy as np

import adapt
import adaptive_trichrome as ATC
import bridge
import cfb
import frame
import invert
import rstudio as RS
import scan
import trichrome as TC

ROOT = bake_reversalforge.ROOT; OUT = ROOT / "output/rust_golden"; ROLLS = ROOT / "output/reversalforge_rolls"
MOVED = dict(print_ev=.3, red=2., green=-3., blue=4., brightness=.2, temp=20., tint=-15., contrast=20., highlights=-20., midtones=10., shadows=15., saturation=15., hl_hue=40., hl_amt=20., mid_hue=120., mid_amt=-15., sh_hue=220., sh_amt=30.)
_rolls = {}


def film(fid, model, light):
    ssf, _ = invert.camera_ssf(model); I, fit = invert.fit_light(ssf, light); inv = invert.Inverter(fid, ssf, I); lut = inv.build_inverse_lut(n=21, d_max=3.0, reg=TC.NL_REG, dir_strength=TC.DIR_STRENGTH); n, g = TC.sheet_line(inv, bridge.db().load_profile(fid))
    cfb.write(OUT / f"rev_film_{fid}.cfb", dict(light_rgb=np.asarray(light, float), ssf=ssf, I=I, x0=inv.x0, base_T=inv.predicted_base_T(), lut=lut["data"], M=TC.matrix(inv), axis=invert.build_illuminant_locus(fid)["axis"], line=n), dict(film=fid, model=model, gamma=g, a=fit["a"], b=fit["b"]))


def load(rid, n=40, step=2):
    fs = sorted((ROLLS / f"{rid}_small").glob("*.npz")); z = [np.load(f) for f in fs[:: max(1, len(fs) // n)]]
    h = min(d["D"].shape[0] for d in z); return [(d["D"][:h:step, ::step], d["base_T"], bool(d["measured"])) for d in z]


def roll(name, S, light, model="NEX-5R"):
    """adapt.analyse itself, fed with small densities instead of raw files."""
    with tempfile.TemporaryDirectory() as t:
        keep = (adapt._ensure_calibrated, adapt.picture_files, adapt.small_density, scan.exif_info, scan.read_raw, scan.frame_calibration, scan.ROLL_DIR); files = [Path(t) / f"{i:03}.arw" for i in range(len(S))]
        try:
            adapt._ensure_calibrated = lambda *a, **k: None; adapt.picture_files = lambda p: files; adapt.small_density = lambda f, fix: dict(zip(("D", "base_T", "measured"), S[int(Path(f).stem)]))
            scan.exif_info = lambda f: dict(model=model); scan.read_raw = lambda f: (None,); scan.frame_calibration = lambda *a, **k: dict(light_centre=light); scan.ROLL_DIR = Path(t)
            r = adapt.analyse(files[0])
        finally:
            adapt._ensure_calibrated, adapt.picture_files, adapt.small_density, scan.exif_info, scan.read_raw, scan.frame_calibration, scan.ROLL_DIR = keep
    r["line"] = adapt.grey_line(r, .6); r["pooled"] = adapt.grey_line(r, .6, use_joint=False); r["light"] = list(map(float, light)); r["model"] = model; _rolls[name] = r; g = np.linspace(-.1, 2.5, 60)
    cfb.write(OUT / f"rev_roll_{name}.cfb", dict(D=np.stack([s[0] for s in S]), base_T=np.stack([s[1] for s in S]), measured=np.array([s[2] for s in S], np.uint8), curve=TC.eval_grey_curve(g, r["line"])), r)
    print(name, r["kind"], r["film_id"]["film_id"], r["line"]["rms"], r["line"]["kink_rms"] if "kink_rms" in r["line"] else None, r["sun"], flush=True)
    return r


def frame_case(name, r, D, base_T, measured, light, big=False, phys=None, model="NEX-5R"):
    """Studio.run_physics, the preview and a 1:1 region, on a given density picture."""
    adapt.analyse = lambda *a, **k: r
    st = RS.Studio(); s = RS.Session("x.arw"); s.rep = dict(model=model); s.cal = dict(light_centre=list(light), base_T=[float(v) for v in base_T], base_measured=measured); s.Dcam = np.ascontiguousarray(D, np.float32); s.input_key = ("high", "auto", "auto", "auto"); st.current = s
    p = dict(RS.PHYSICS_DEFAULTS, **(phys or {})); st.run_physics(s, p); a = dict(D=s.Dcam, small=s.small_D); tr = s.tri; st._measure(s); tm = s.timing["tri"]; H, W = s.D.shape[:2]
    E = st._separate(tr, s.small_D, tm.get("eff_sep", TC.SEP_STRENGTH)); a["E"] = E
    if tr["kind"] in ("colour_negative", "clear_negative"):
        m = s.frame_model; H0 = TC.expose(E, tr["gamma"]); a["veil"] = ATC.veil_total(m.veil, H0.shape, "floor", ATC.VEIL_KEEP); a["scene"] = m.scene(H0); a["clean"] = s.scene_small[1]
    a["view"] = st._positive(s, s.small_D, dict(RS.ADJUST_DEFAULTS)); a["moved"] = st._positive(s, s.small_D, dict(RS.ADJUST_DEFAULTS, **MOVED))
    reg = [H // 3, H // 3 + 200, W // 3, W // 3 + 260]
    if big:
        a["region"] = st.render_region({}, *reg); a["full"] = st._positive(s, s.D, dict(RS.ADJUST_DEFAULTS))[::3, ::3]
    info = dict(roll=r, film=s.film, gamma=tr["gamma"], noise_sigma=tr["noise_sigma"], base_T=s.cal["base_T"], measured=measured, light=list(map(float, light)), model=model, timing=tm, physics=p, moved=MOVED, region=reg, kind=tr["kind"])
    cfb.write(OUT / f"rev_frame_{name}.cfb", {k: np.asarray(v, np.float32) for k, v in a.items()}, json.loads(json.dumps(info, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))); print("frame", name, s.film, {k: tm.get(k) for k in ("quality", "light")}, flush=True)


def main():
    ids = ["7b3be00ca134ab43", "bd76aecbd2f03a3a", "e7712f39b4eea532"]; rc = {i: json.loads((ROLLS / f"{i}_trichrome_v3_auto.json").read_text()) for i in ids}; L = {i: rc[i]["light_centre"] for i in ids}
    film("fujifilm_400_us", "NEX-5R", L[ids[0]]); film("kodak_vision3_50d", "Canon EOS 5D", [.31, .52, .40])
    S = load(ids[0]); roll("a", S, L[ids[0]]); rng = np.random.default_rng(3)
    T = load(ids[1], 14); roll("b", T, L[ids[1]])
    un = [(D + np.float32([.03, .05, .02]) + np.float32(j), b * 10 ** j, False) for (D, b, _), j in zip(T, rng.normal(0, .02, (len(T), 3)))]
    roll("unmeasured", un, L[ids[1]])
    bend = [(np.stack([D[..., 0], D[..., 1], D[..., 2] + .25 * np.maximum(D[..., 1] - .45, 0)], -1).astype(np.float32), b * np.array([1, 1, 1.12]), m) for D, b, m in T]
    roll("crossed", bend, L[ids[1]])
    grey = [(np.repeat(D[..., 1:2], 3, -1) * np.float32([.98, 1, 1.03]) + rng.normal(0, .002, D.shape).astype(np.float32), np.array([.8, .8, .78]), m) for D, b, m in T[:6]]
    roll("bw", grey, L[ids[1]])
    pos = [(np.float32(1.6) - D - np.float32(1.9), np.array([.5, .5, .5]), m) for D, b, m in T[:6]]
    roll("slide", pos, L[ids[1]])
    for i in ids:
        fs = sorted((ROLLS / f"{i}_small").glob("*.npz"))
        for k in (3, 17, 30):
            z = np.load(fs[k]); frame_case(f"{i[:2]}_{k}", rc[i], z["D"], z["base_T"], bool(z["measured"]), L[i])
    z = np.load(fs[9]); D = cv2.resize(z["D"], (2400, 1600), interpolation=cv2.INTER_CUBIC) + rng.normal(0, .02, (1600, 2400, 3)).astype(np.float32); frame_case("big", rc[i], D, z["base_T"], True, L[i], big=True)
    frame_case("crossed", _rolls["crossed"], bend[4][0], bend[4][1], True, L[ids[1]]); frame_case("unmeasured", _rolls["unmeasured"], un[5][0], un[5][1], False, L[ids[1]])
    frame_case("bw", _rolls["bw"], grey[3][0], grey[3][1], True, L[ids[1]]); frame_case("slide", _rolls["slide"], pos[3][0], pos[3][1], True, L[ids[1]])


if __name__ == "__main__":
    main()
