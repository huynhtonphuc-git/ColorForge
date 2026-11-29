"""Full-resolution batch grading: one graded file and one report per photo.

The look is decided and solved on the small proxy (as everywhere else); the solved parameters are
then rendered once at the photo's full resolution in float32. Output resolution = input resolution.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .analysis.stats import analyze, make_proxy
from .checker import check_grade
from .color.spaces import WORKING
from .display import DisplayParams, scene_white
from .imageio import load_image, read_exposure, save_image
from .pipeline import GradeParams, render
from .planner.tonalgrade import protect_mask, solve
from .sheet import IMAGE_EXT, _small, choose_look


def grade_file(src, dst, tonal=None, palette=None, strength=1.0, vision=None, design=None, bits=16, cine=0.0):
    """Grade one photo at full resolution. Returns the report dict (also written next to `dst`)."""
    src, dst = Path(src), Path(dst)
    t0 = time.time()
    im = np.asarray(load_image(src), dtype=np.float32)
    proxy = make_proxy(im)
    st = analyze(proxy)
    ex = read_exposure(src)
    ev100 = ex["ev100"] if ex else None
    spec, info, strength, direction, why = choose_look(st, ev100, _small(im, 960), tonal, palette, strength,
                                                       vision, design)
    if cine:
        from dataclasses import replace
        spec = replace(spec, cine=cine)             # cinema dial: tone and colourfulness toward film
    p, rep = solve(proxy, st, spec, strength)
    out = render(im, p, WORKING, protect_mask(im, st, spec, strength))
    save_image(dst, out, bits)
    # the checker compares small copies; it measures the grade, not the resolution
    small = _small(im, 960).astype(np.float64)
    chk = check_grade(render(small, GradeParams(display=DisplayParams(peak_in=scene_white(proxy)))),
                      render(small, p, WORKING, protect_mask(small, st, spec, strength)))
    report = {"source": src.name, "output": dst.name, "size": [int(im.shape[1]), int(im.shape[0])],
              "seconds": round(time.time() - t0, 1), "look": {"tonal": info["tonal"], "palette": info["palette"], "cine": cine},
              "scene_ev": info["scene_ev"], "scene_ev_source": info["scene_ev_source"],
              "direction": direction, "direction_why": why, "flags": chk["flags"],
              "params": p.to_dict(), "plan": rep}
    dst.with_suffix(".json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


def grade_folder(src_dir, out_dir, fmt="jpg", **kw):
    """Grade every image in src_dir. Returns the list of short result rows."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in Path(src_dir).rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXT)
    rows = []
    for f in files:
        try:
            r = grade_file(f, out_dir / f"{f.stem}.{fmt}", **kw)
            rows.append({"name": f.name, "look": f"{r['look']['tonal']} + {r['look']['palette']}",
                         "size": r["size"], "seconds": r["seconds"], "flags": r["flags"]})
        except Exception as e:                       # one unreadable file must not stop the run
            rows.append({"name": f.name, "error": f"{type(e).__name__}: {e}"[:200]})
        print(json.dumps(rows[-1]), flush=True)
    return rows
