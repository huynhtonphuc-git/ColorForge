"""Bakes the film profiles and camera sensitivities ReversalForge measures a roll against, with the Python 2.0 engine as the only source.
Usage: env/cf/python.exe rust/tools/bake_reversalforge.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src/reversalforge"), str(ROOT / "src/colorforge")]
import numpy as np

import cfb
import rstudio as RS
import adapt
import bridge
import film_id

OUT = ROOT / "rust/data/reversalforge"
WORDS = dict(kodak="Kodak", fujifilm="Fujifilm", vision3="Vision3", colorplus="ColorPlus", ultramax="UltraMax", c200="C200")  # as the page's server writes them


def main():
    db = bridge.db(); a = {}; wl = np.asarray(db.wavelengths, float)
    for f in film_id.CANDIDATE_FILMS:
        p = db.load_profile(f); a.update({f"{f}/base": p.base_density, f"{f}/dyes": p.channel_density, f"{f}/loge": p.log_exposure, f"{f}/curves": np.asarray(p.density_curves).T, f"{f}/sens": p.sensitivity_linear})
    cams = db.list_cameras()
    a["cameras"] = np.stack([db.get_camera_sensitivity(c, use_pca_reconstruction=False)[0] for c in cams] + [db.get_camera_sensitivity("__mean__")[0]])
    ccts = [2600, 2900, 3200, 3600, 4000, 4500, 5000, 5500, 6500, 7500, 9000, 11000, 14000]; c1, c2 = 3.74177e-16, 1.4388e-2; lam = wl * 1e-9  # the lights of invert.build_illuminant_locus
    a["lights"] = np.stack([c1 / (lam ** 5 * (np.exp(np.clip(c2 / (lam * t), 1e-3, 100.0)) - 1.0)) if t < 4000 else db.reconstruct_scene_illuminant(float(t), 0.0) for t in ccts]); a["d55"] = db.reconstruct_scene_illuminant(5500.0, 0.0)
    a = {k: np.asarray(v, np.float64) for k, v in a.items()}
    a["wl"] = wl; cfb.write(OUT / "films.cfb", a, dict(films=list(film_id.CANDIDATE_FILMS), cameras=cams))
    name = lambda f: " ".join(WORDS.get(w, w.capitalize()) for w in f.split("_"))
    (OUT / "lists.json").write_text(json.dumps(dict(films=[dict(id=f, name=name(f)) for f in film_id.CANDIDATE_FILMS], kinds=list(adapt.KINDS), formats=RS.FORMATS, physics=RS.PHYSICS_DEFAULTS, adjust=RS.ADJUST_DEFAULTS, angle_max=RS.ANGLE_MAX), indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(a), "arrays", cams)


if __name__ == "__main__":
    main()
