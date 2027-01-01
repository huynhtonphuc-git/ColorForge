"""Reference outputs of the Python 2.0 CineForge engine. Private: output/rust_golden. The reference folder is not loaded, as in the public copy.
Usage: env/cf/python.exe rust/tools/golden_cine.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("rust/tools", "src/colorforge", "src/cineforge"): sys.path.insert(0, str(ROOT / p))
import numpy as np

import cfb
import cinestudio as CS
import ingest
from cineforge_engine import variants as V
from cineforge_engine.analysis.stats import analyze, make_proxy

OUT = ROOT / "output/rust_golden"; RAW = ROOT / "samples/cineforge"
plain = lambda v: json.loads(json.dumps(v, default=float))
MOVED = dict(exposure=.3, temp=20., tint=-15., contrast=25., highlights=-20., midtones=10., shadows=15., saturation=20., hl_hue=40., hl_amt=20., mid_hue=120., mid_amt=-15., sh_hue=220., sh_amt=30.)
CASES = [("neon", "playraw/playraw_35354*", {}), ("dusk", "playraw/playraw_50934*", {}), ("fog", "playraw/playraw_46284*", {}), ("snow", "playraw/playraw_47646*", {}), ("people", "playraw/playraw_54682*", {}), ("leaves", "playraw/playraw_43442*", {}),
         ("bread", "playraw/playraw_58701*", {}), ("gh7", "flagship/Lumix_GH7*", {}), ("half", "playraw/playraw_58828*", dict(strength=.5, n_film=3, tonal="night")), ("off", "playraw/playraw_45143*", dict(strength=0.)), ("blind", "playraw/playraw_48130*", dict(vision=False))]


def case(name, pattern, o):
    """Every look with its parameters, and what it was made from."""
    f = OUT / f"cine_{name}.cfb"; raw = next(RAW.glob(pattern)); o = dict(o); vision = o.pop("vision", True); scene, rep = ingest.load_scene(str(raw)); full = V._small(np.asarray(scene, np.float32), 1600); ev = CS.ev100(rep.get("capture"))
    had = V.depth_model.available, V.embed_model.available
    if not vision: V.depth_model.available = V.embed_model.available = lambda *a: False
    r = V.preview_image(full, ev, **o); im = V._small(full, V.PREVIEW_SIDE); proxy = make_proxy(im); a = dict(scene=full, neutral=r["neutral_rgb"])
    meta = dict(ev100=ev, options=o, vision=vision, stats=plain(analyze(proxy).to_dict()), looks=[])
    if vision: near, meta["relief"] = V.depth_model.nearness(r["neutral_rgb"]); a["near"] = near; a["seen"] = V.embed_model.embed_images([V.embed_model.prepare(r["neutral_rgb"][..., ::-1])])[0]
    for l in r["looks"]: a[f"look{l['id']}"] = l.pop("image_rgb"); meta["looks"].append(plain(l))
    a["finish"] = np.round(np.clip(V.finish_image(full, meta["looks"][0]), 0, 1) * 65535).astype(np.uint16); a["moved"] = np.round(CS.grade(a["look1"], MOVED) * 65535).astype(np.uint16); meta["moved"] = MOVED
    V.depth_model.available, V.embed_model.available = had; cfb.write(f, {k: np.ascontiguousarray(v) for k, v in a.items()}, meta); print(name, [l["label"] + l["note"][-60:] for l in meta["looks"]], flush=True)


for c in CASES:
    if len(sys.argv) < 2 or c[0] in sys.argv[1:]: case(*c)
