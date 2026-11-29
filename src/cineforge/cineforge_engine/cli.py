"""Command line: analyse and auto-grade a photo, grade with explicit parameters, bake a LUT."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .color.spaces import SPACES
from .imageio import load_image, save_image
from .lut import build_lut, write_cube
from .pipeline import GradeParams, render


def _params(path):
    return GradeParams.from_json(Path(path).read_text(encoding="utf-8")) if path else GradeParams()


def _ev(a):
    """EV100 from --ev, else from the file's EXIF, else None (day/night then guessed from the image)."""
    if a.ev is not None:
        return a.ev
    from .imageio import read_exposure
    ex = read_exposure(a.src)
    return ex["ev100"] if ex else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cineforge", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("grade", help="grade an image")
    g.add_argument("src")
    g.add_argument("dst")
    g.add_argument("--params", help="JSON grade parameters (default: neutral grade + display render)")
    g.add_argument("--bits", type=int, choices=(8, 16), default=16)
    g.add_argument("--input-space", choices=sorted(SPACES), default="srgb")

    l = sub.add_parser("lut", help="bake the global grade into a .cube 3D LUT (log-shaper input)")
    l.add_argument("dst")
    l.add_argument("--params")
    l.add_argument("--size", type=int, default=65)

    t = sub.add_parser("template", help="write a parameter file with all defaults")
    t.add_argument("dst")

    n = sub.add_parser("analyze", help="measure a photo; rank tonal styles, then palette grades")
    n.add_argument("src")
    n.add_argument("--ev", type=float, help="camera EV100 if the file has no readable EXIF")
    n.add_argument("--input-space", choices=sorted(SPACES), default="srgb")
    n.add_argument("--json", action="store_true", help="print the full measurements as JSON")

    u = sub.add_parser("auto", help="pick tonal style + palette grade (or name them) and grade the photo")
    u.add_argument("src")
    u.add_argument("dst")
    u.add_argument("--tonal", help="tonal style; default: chosen from light and tone")
    u.add_argument("--palette", help="palette grade; default: chosen from the photo's colour")
    u.add_argument("--preset", help="use a fixed look from the preset library instead")
    u.add_argument("--strength", type=float, default=1.0)
    u.add_argument("--ev", type=float, help="camera EV100 if the file has no readable EXIF")
    u.add_argument("--report", help="write the analysis, rankings and plan as JSON")
    u.add_argument("--save-params", help="write the solved grade parameters as JSON")
    u.add_argument("--bits", type=int, choices=(8, 16), default=16)
    u.add_argument("--input-space", choices=sorted(SPACES), default="srgb")

    sub.add_parser("styles", help="list tonal styles, palette grades and presets")

    k = sub.add_parser("sheet", help="grade every photo in a folder into before/after contact sheets + table.json")
    k.add_argument("src_dir")
    k.add_argument("out_dir")
    k.add_argument("--preview", action="store_true",
                   help="for RAW files use the embedded camera JPEG instead of developing (no rawpy needed)")
    k.add_argument("--strength", type=float, default=1.0)
    k.add_argument("--design", help="palette design JSON (from `cineforge design`): force this look")
    k.add_argument("--library", default="Ref",
                   help="folder of reference sub-folders, one look each (default: Ref). Each becomes a look "
                        "the engine may choose per photo. Ignored with --design")
    k.add_argument("--no-library", action="store_true", help="use only the built-in looks")
    k.add_argument("--tonal", help="force a tonal style")
    k.add_argument("--direct", action="store_true",
                   help="let the local vision model read each scene (time, light, mood, subject) and steer "
                        "the look; with --design the design is used only where the scene suits it")

    b = sub.add_parser("batch", help="grade every photo in a folder at FULL resolution (one file + report each)")
    b.add_argument("src_dir")
    b.add_argument("out_dir")
    b.add_argument("--format", choices=("jpg", "png", "tif"), default="jpg", help="jpg is 8-bit; png / tif are 16-bit")
    b.add_argument("--strength", type=float, default=1.0)
    b.add_argument("--cine", type=float, default=0.8,
                   help="cinema dial 0..1 (0 = photo-editor tone; 0.8 = 'cinema deep', the user's pick)")
    b.add_argument("--design", help="palette design JSON: force this look")
    b.add_argument("--tonal", help="force a tonal style")
    b.add_argument("--direct", action="store_true", help="let the local vision model read each scene")
    b.add_argument("--library", default="Ref")
    b.add_argument("--no-library", action="store_true")

    v = sub.add_parser("preview", help="one photo (or folder) in, several SMALL looks out to choose from")
    v.add_argument("src", help="photo or folder")
    v.add_argument("out_dir")
    v.add_argument("--films", type=int, default=2, help="how many film-colour looks to offer (0 = none); 2 makes five looks")
    v.add_argument("--strength", type=float, default=1.0)
    v.add_argument("--tonal", help="force a tonal style")
    v.add_argument("--library", default="Ref")
    v.add_argument("--no-library", action="store_true")

    f = sub.add_parser("finish", help="render the look chosen from a preview at FULL resolution")
    f.add_argument("looks_json", help="<stem>.looks.json written by preview")
    f.add_argument("look", type=int, help="number of the chosen look")
    f.add_argument("dst", help="output file (.jpg 8-bit, .png / .tif 16-bit)")
    f.add_argument("--src", help="the photo, if it has moved since the preview")

    d = sub.add_parser("design", help="read reference pictures into a palette design (JSON)")
    d.add_argument("ref_dir", help="folder of reference pictures")
    d.add_argument("dst", help="design JSON to write")
    d.add_argument("--name")

    a = ap.parse_args(argv)
    if a.cmd == "grade":
        img = load_image(a.src, SPACES[a.input_space])
        save_image(a.dst, render(img, _params(a.params)), a.bits)
    elif a.cmd == "lut":
        write_cube(a.dst, build_lut(_params(a.params), a.size))
    elif a.cmd == "template":
        Path(a.dst).write_text(GradeParams().to_json() + "\n", encoding="utf-8")
    elif a.cmd == "analyze":
        from .analysis.stats import analyze, make_proxy
        from .planner.recommend import recommend_look
        st = analyze(make_proxy(load_image(a.src, SPACES[a.input_space])))
        _, info = recommend_look(st, _ev(a))
        if a.json:
            print(json.dumps({"stats": st.to_dict(), "look": info}, indent=2))
        else:
            print(f"scene EV {info['scene_ev']:.1f} (from {info['scene_ev_source']}), key {st.median:+.2f} stops, "
                  f"range {st.spread:.1f} stops, haze {st.haze:.2f}")
            print("tonal style (from light and tone):")
            for r in info["tonal_ranking"]:
                print(f"  {r['score']:.3f}  {r['name']}")
            print(f"palette grade for '{info['tonal']}' (from colour):")
            for r in info["palette_ranking"]:
                print(f"  {r['score']:.3f}  {r['name']:14s} anchor {r['anchor']:5.1f} deg, fit {r['palette_fit']:.2f}")
    elif a.cmd == "auto":
        from .auto import auto_grade
        out, params, report = auto_grade(load_image(a.src, SPACES[a.input_space]), a.tonal, a.palette,
                                         a.strength, _ev(a), a.preset)
        save_image(a.dst, out, a.bits)
        print(f"look: {report['plan']['style']}")
        if a.report:
            Path(a.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if a.save_params:
            Path(a.save_params).write_text(params.to_json() + "\n", encoding="utf-8")
    elif a.cmd == "sheet":
        from .sheet import make_sheets
        palette = None
        if not a.design and not a.no_library:
            from .reference import load_library
            names = load_library(a.library)
            if names:
                print("look library: " + ", ".join(names), file=sys.stderr)
        if a.design:
            from .reference import PaletteDesign, register
            palette = register(PaletteDesign.from_json(Path(a.design).read_text(encoding="utf-8")))
        if a.direct:
            from .vision import VisionModel
            vm = VisionModel()
            try:
                _, summary = make_sheets(a.src_dir, a.out_dir, a.preview, strength=a.strength, tonal=a.tonal,
                                         vision=vm, design=palette)
            finally:
                vm.stop()
        else:
            _, summary = make_sheets(a.src_dir, a.out_dir, a.preview, strength=a.strength, palette=palette,
                                     tonal=a.tonal)
        print(json.dumps(summary, indent=2))
    elif a.cmd == "preview":
        from .variants import preview_file, preview_folder
        if not a.no_library:
            from .reference import load_library
            load_library(a.library)
        kw = dict(n_film=a.films, tonal=a.tonal, strength=a.strength)
        if Path(a.src).is_dir():
            preview_folder(a.src, a.out_dir, **kw)
        else:
            d = preview_file(a.src, a.out_dir, **kw)
            for l in d["looks"]:
                print(f"{l['id']}  {l['label']}")
            print(f"sheet: {Path(a.out_dir) / (Path(a.src).stem + '__looks.jpg')}  ({d['seconds']} s)")
    elif a.cmd == "finish":
        from .variants import finish_file
        print(json.dumps(finish_file(a.looks_json, a.look, a.dst, a.src), indent=2))
    elif a.cmd == "batch":
        from .batch import grade_folder
        palette = None
        if not a.design and not a.no_library:
            from .reference import load_library
            load_library(a.library)
        if a.design:
            from .reference import PaletteDesign, register
            palette = register(PaletteDesign.from_json(Path(a.design).read_text(encoding="utf-8")))
        kw = dict(strength=a.strength, tonal=a.tonal, cine=a.cine)
        if a.direct:
            from .vision import VisionModel
            vm = VisionModel()
            try:
                grade_folder(a.src_dir, a.out_dir, a.format, vision=vm, design=palette, **kw)
            finally:
                vm.stop()
        else:
            grade_folder(a.src_dir, a.out_dir, a.format, design=palette, **kw)
    elif a.cmd == "design":
        from .reference import build_design_from_folder
        des = build_design_from_folder(a.ref_dir, a.name)
        Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
        Path(a.dst).write_text(des.to_json() + "\n", encoding="utf-8")
        print(des.describe())
    elif a.cmd == "styles":
        from .styles import PALETTES, STYLES, TONAL
        for title, group in (("tonal styles", TONAL), ("palette grades", PALETTES), ("presets", STYLES)):
            print(title + ":")
            for sp in group.values():
                print(f"  {sp.name:18s} {sp.description}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
