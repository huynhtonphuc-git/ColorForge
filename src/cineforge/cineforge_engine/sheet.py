"""Contact sheets for calibration: run the engine over a folder and lay results out for review.

Each tile is the neutral rendering (top) over the auto grade (bottom), labelled with the scene
measurements, the look chosen, the solved parameters and any checker flags. A JSON table of every
number is written alongside. This is the tool used to tune the engine on real photographs.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .analysis.stats import analyze, make_proxy
from .checker import check_grade
from .color.spaces import WORKING
from .imageio import RAW_EXT, load_image, raw_preview, read_exposure
from .display import DisplayParams, scene_white
from .pipeline import GradeParams, render
from .planner.recommend import recommend_look
from .planner.tonalgrade import solve

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"} | RAW_EXT


def _small(im, long_side):
    h, w = im.shape[:2]
    k = long_side / max(h, w)
    return cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else im


def _to8(enc):
    return (np.clip(enc, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]


TILE_W, TILE_H, BAR_H = 720, 480, 58      # picture box and caption bar, in sheet pixels


def _fit(img, w=TILE_W, h=TILE_H):
    """Fit inside a w x h box on dark grey, keeping the photo's proportions."""
    k = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
    box = np.full((h, w, 3), 24, np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    box[y:y + im.shape[0], x:x + im.shape[1]] = im
    return box


def _bar(lines, w=TILE_W, h=BAR_H, colour=(235, 235, 235)):
    """Caption bar: plain light text on black, drawn at final size (never over the picture)."""
    bar = np.zeros((h, w, 3), np.uint8)
    for i, text in enumerate(lines[:2]):
        scale = 0.62
        while scale > 0.4 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > w - 20:
            scale -= 0.02
        cv2.putText(bar, text, (10, 23 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
    return bar


def choose_look(st, ev100, im, tonal=None, palette=None, strength=1.0, vision=None, design=None):
    """Decide the look for one photo. Returns (StyleSpec, info, strength, direction, reasons).

    Without `vision` the engine ranks tonal styles and palettes from its own measurements (the look
    library included). With it, the local model reads the scene first and fixed rules turn its
    answers into overrides. `design` forces (no model) or offers (with model) one palette design.
    """
    direction, why = {}, []
    if vision is not None:                     # the model reads the scene; the engine decides what it means
        from .vision.director import direct, direction_to_look
        _, first = recommend_look(st, ev100)
        direction = direct(vision, im)
        if design is None:                   # library: offer the design the engine ranks best, if it fits
            from .styles.looks import PALETTES
            top = [r for r in first["palette_ranking"] if PALETTES[r["name"]].design and r["score"] >= 0.6]
            if not top and first["tonal"] not in ("dusk", "night"):
                from .planner.recommend import recommend_palette
                top = [r.to_dict() for r in recommend_palette(st, "night")
                       if PALETTES[r.name].design and r.score >= 0.6]
            design = top[0]["name"] if top else None
        d_tonal, d_palette, d_strength, why = direction_to_look(
            direction, [r["name"] for r in first["tonal_ranking"]],
            [r["name"] for r in first["palette_ranking"]], design, light_measured=ev100 is not None)
        if d_tonal and d_tonal != first["tonal"] and d_palette is None:
            pass                                # palette is re-ranked for the new tonal style below
        tonal, palette, strength = tonal or d_tonal, palette or d_palette, strength * d_strength
    elif design and palette is None:
        palette = design
    try:
        spec, info = recommend_look(st, ev100, tonal, palette)
    except ValueError:                          # palette not offered by that tonal style: let the engine pick
        spec, info = recommend_look(st, ev100, tonal, None)
    return spec, info, strength, direction, why


def grade_one(path, use_preview=False, tonal=None, palette=None, strength=1.0, long_side=960,
              vision=None, design=None):
    """Grade one file at review size. Returns (tile: neutral over graded with captions, row dict)."""
    path = Path(path)
    is_raw = path.suffix.lower() in RAW_EXT
    im = raw_preview(path) if (is_raw and use_preview) else load_image(path)
    im = _small(im, long_side).astype(np.float64)
    ex = read_exposure(path)
    proxy = make_proxy(im)
    st = analyze(proxy)
    ev100 = ex["ev100"] if ex else None
    spec, info, strength, direction, why = choose_look(st, ev100, im, tonal, palette, strength, vision, design)
    p, rep = solve(proxy, st, spec, strength)
    out = render(im, p, WORKING)
    base = render(im, GradeParams(display=DisplayParams(peak_in=scene_white(proxy))))
    chk = check_grade(base, out)
    row = {"name": path.name, "scene_ev": info["scene_ev"], "ev_source": info["scene_ev_source"],
           "key": st.median, "spread": st.spread, "haze": st.haze, "chroma_p95": st.chroma_p95,
           "warm": st.warm_frac, "cool": st.cool_frac, "skin": st.skin_frac, "tonal": info["tonal"],
           "palette": info["palette"], "anchor": rep["palette"]["anchor"], "adapt": rep["palette"]["adapt"],
           "exposure": p.exposure, "contrast": p.contrast, "chroma": p.chroma, "flags": chk["flags"],
           "check": chk["metrics"], "direction": direction, "direction_why": why}
    src = "from EXIF" if info["scene_ev_source"] == "exif" else "guessed"
    line2 = f"light {info['scene_ev']:.1f} EV ({src})   key {st.median:+.1f} stops   range {st.spread:.1f} stops"
    if direction:
        line2 = "MODEL READS   " + "   ".join(f"{k}: {v}" for k, v in direction.items())
    top = _bar([f"ORIGINAL   {path.name}", line2])
    flags = ("   FLAGS: " + ", ".join(chk["flags"])) if chk["flags"] else ""
    bot = _bar([f"GRADED   {info['tonal']} + {info['palette']}{flags}",
                f"exposure {p.exposure:+.2f}   contrast {p.contrast:.2f}   chroma {p.chroma:.2f}   "
                f"palette hue {rep['palette']['anchor']:.0f} deg"], colour=(140, 220, 255))
    return np.vstack([top, _fit(_to8(base)), bot, _fit(_to8(out))]), row


def make_sheets(src_dir, out_dir, use_preview=False, per_sheet=4, **kw):
    """Grade every image in src_dir (recursively). Returns the list of row dicts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.jpg"):          # a rerun must not leave stale sheets behind
        old.unlink()
    files = sorted(f for f in Path(src_dir).rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXT)
    tiles, rows, skipped = [], [], []
    for f in files:
        try:
            tile, row = grade_one(f, use_preview, **kw)
        except Exception as e:                      # one unreadable file must not stop the run
            skipped.append({"name": f.name, "error": str(e)[:200]})
            continue
        tiles.append(tile)
        rows.append(row)
    for i in range(0, len(tiles), per_sheet):
        grp = tiles[i:i + per_sheet]
        while len(grp) % 2:
            grp.append(np.zeros_like(grp[0]))
        gap = np.zeros((grp[0].shape[0], 12, 3), np.uint8)
        sheet = np.vstack([np.hstack([grp[j], gap, grp[j + 1]]) for j in range(0, len(grp), 2)])
        ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out_dir / f"sheet_{i // per_sheet:02d}.jpg").write_bytes(buf.tobytes())
    summary = {"photos": len(rows), "skipped": skipped,
               "tonal": dict(Counter(r["tonal"] for r in rows)), "palette": dict(Counter(r["palette"] for r in rows)),
               "flags": dict(Counter(f for r in rows for f in r["flags"])),
               "flagged_photos": sum(bool(r["flags"]) for r in rows)}
    (out_dir / "table.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    return rows, summary
