"""Reference outputs of the Python raw input for the Rust tests (private: made from sample photos, never published).
Usage: env/cf/python.exe rust/tools/golden_raw.py demosaic | <raw file> ..."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src/colorforge"), str(ROOT / "src/chromeforge")]
import numpy as np

import cfb

OUT = ROOT / "output/rust_golden"


def demosaic():
    import cf_dng
    import camera_raw
    r = np.random.default_rng(5); H, W = 122, 158; yy, xx = np.mgrid[0:H, 0:W]
    base = 0.3 + 0.25 * np.sin(xx / 7) * np.cos(yy / 5) + 0.02 * r.standard_normal((H, W)); base[40:60, 50:90] += 0.9; a = dict(cfa=base.astype(np.float32))
    for p in ((0, 1, 1, 2), (2, 1, 1, 0), (1, 0, 2, 1), (1, 2, 0, 1)):
        a["rgb_" + "".join(map(str, p))] = cf_dng.demosaic(a["cfa"], p)
    n = (0.05 + 0.6 * np.linspace(0, 1, 1600)[None] * np.ones((1200, 1))); n = (n + np.sqrt(2e-4 * n + 1e-6) * r.standard_normal(n.shape)).astype(np.float32); a["noisy"] = n
    for p in ((0, 1, 1, 2), (1, 0, 2, 1)):
        e = camera_raw.estimate_noise(n, p); a["noise_" + "".join(map(str, p))] = np.array([e["a"], e["b"], e["points"]])
    from scipy.stats import chi2
    cfb.write(OUT / "demosaic.cfb", a, dict(expected=float(chi2.ppf(0.05, 63) / 63))); print("demosaic done")


def raw(path):
    import ingest
    import camera_raw
    import rawpy
    p = Path(path); a = {}; m = dict(file=str(p.resolve().relative_to(ROOT)).replace("\\", "/"))
    try:
        img, rep = ingest.load_scene(p, lens=False); H, W, _ = img.shape; y, x = H // 2 - 200, W // 2 - 300
        a["scene"] = img[y:y + 400, x:x + 600]; a["corner"] = img[:300, :400]; a["mean"] = img.mean((0, 1)).astype(np.float64); m.update(shape=[H, W], crop=[y, x], report=json.loads(json.dumps(rep, default=str)))
        if rep["source_class"] == "raw-camera":
            lensed, rep2 = ingest.load_scene(p); a["lens_scene"] = lensed[y:y + 400, x:x + 600]; a["lens_corner"] = lensed[:300, :400]; m["lens"] = json.loads(json.dumps(rep2["lens_correction"], default=str))
        try:
            with rawpy.imread(str(p)) as r:
                s = r.sizes; m["libraw"] = dict(raw=[s.raw_height, s.raw_width], visible=[s.height, s.width], margin=[s.top_margin, s.left_margin], flip=s.flip, black=[float(v) for v in r.black_level_per_channel], white=float(r.white_level),
                                            wb=[float(v) for v in r.camera_whitebalance], day=[float(v) for v in r.daylight_whitebalance], xyz=np.asarray(r.rgb_xyz_matrix).tolist(), desc=r.color_desc.decode(), pattern=np.asarray(r.raw_pattern).tolist())
        except rawpy.LibRawError as e:
            m["libraw_error"] = str(e)
        m["exif"] = camera_raw.exif_info(p)
    except Exception as e:
        m["error"] = f"{type(e).__name__}: {e}"
    cfb.write(OUT / "raw" / f"{p.stem}.cfb", a, m); print(p.name, m.get("shape"), m.get("error"), (m.get("report") or {}).get("source_class"), m.get("lens"), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        demosaic() if s == "demosaic" else raw(s)
