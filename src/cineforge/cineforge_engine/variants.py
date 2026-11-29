"""One photo in, several small looks out; the full-resolution render happens only for the look chosen.

  preview_image(array) / finish_image(array, look)   the same two steps on pictures in memory (for an app)
  preview_file(photo, out_dir)        solves every candidate look on the proxy, writes one small JPEG per
                                      look, a contact sheet and <stem>.looks.json (each look's solved
                                      parameters)
  finish_file(photo, looks_json, id, dst)   renders the chosen look at the photo's full resolution

Five looks: cinema deep + depth as the recommended Look #1 (or cinema deep when depth is
unavailable), cinema deep as the non-depth alternative, the lighter cinema step, and two colour
looks from the film look library (looks/film_looks.json: numbers only, no film frame is shipped).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .analysis.stats import analyze, make_proxy
from .color.spaces import WORKING
from .display import DisplayParams, scene_white
from .imageio import RAW_EXT, load_image, load_raw, read_exposure, save_image
from .pipeline import GradeParams, render
from .planner import award_prior, cine_critic
from .planner.depthsep import full_map, plan_depth
from .planner.tonalgrade import solve
from .vision import depth as depth_model, embed as embed_model
from .sheet import IMAGE_EXT, _bar, _small, _to8, choose_look

# User verdict 2026-11-14 on 42 preview sheets: "cinema deep" (0.8) was the pick on every sample.
# It is therefore the base of every offered look; the lighter step stays as the alternative.
CINE_DEEP, CINE_LIGHT = 0.8, 0.4      # films are keyed for a dark room: never all the way (1.0)
PREVIEW_SIDE = 1100
N_FILM = 2                            # with the three cinema looks this makes five looks per photo


def candidates(im_small, st, ev100, n_film=N_FILM, tonal=None, strength=1.0, vision=None, creative=0,
               award: bool = True, award_reach: float = award_prior.DEFAULT_REACH, base_rgb=None, embedding=None):
    """[(label, StyleSpec, strength, note, depth)] for one photo, the recommended look first.
    depth = True asks for subject / background separation from the depth map on top of the look."""
    spec, info, k, _, _ = choose_look(st, ev100, im_small, tonal=tonal, strength=strength, vision=vision)
    look = f"{info['tonal']} + {info['palette']}"
    deep = replace(spec, cine=CINE_DEEP)
    award_tag = ""
    if award and k > 0.0 and award_prior.available():
        deep, aw = award_prior.apply_award_prior(
            deep, st, info["tonal"], display_rgb=base_rgb, embedding=embedding, reach=award_reach,
        )
        if aw.get("used"):
            award_tag = f" [ML prior: {aw['mode']}]"
    out = []
    if depth_model.available():
        out.append((f"cinema deep + depth: {look}", deep, k,
                    "recommended: cinema-deep tone and colour with background lowered, cooled and quietened behind the subject" + award_tag, True))
    out.append((f"cinema deep: {look}", deep, k,
                f"the photo's own colours; tone and colourfulness {CINE_DEEP:.0%} of the way to film" + award_tag, False))
    out.append((f"cinema: {look}", replace(spec, cine=CINE_LIGHT), k,
                f"lighter: tone and colourfulness {CINE_LIGHT:.0%} of the way to film", False))
    if n_film > 0:
        from .reference import filmlib
        looks = filmlib.load_looks()
        if looks:
            if base_rgb is None:
                proxy = make_proxy(im_small)
                base_rgb = render(im_small, GradeParams(display=DisplayParams(peak_in=scene_white(proxy))))
            for fl in filmlib.pick_looks(info["tonal"], base_rgb, n_film, looks, embedding=embedding):
                pname = filmlib.register_film(filmlib.look_design(fl))
                try:
                    fspec, _, fk, _, _ = choose_look(st, ev100, im_small, tonal=info["tonal"], palette=pname,
                                                     strength=strength)
                finally:
                    filmlib.unregister(pname)
                # the film gives the COLOUR separation; the tone is the cinema-deep tone of the look
                # above (not the film group's own key), so the film looks sit as steadily as it does
                fspec = replace(fspec, cine=CINE_DEEP, tone_reach=0.0)
                out.append((f"film colour {fl['id']}: {fl['name']}", fspec, fk,
                            f"cinema-deep tone + colour seen in {fl['films']} films"
                            + (", e.g. " + "; ".join(fl["seen_in"][:2]) if fl.get("seen_in") else ""), False))
    if creative > 0:
        from .styles.creative import CREATIVE_LOOKS, compose_creative, recommend_creative
        from .styles.looks import TONAL
        t_obj = TONAL[info["tonal"]]
        for cname in recommend_creative(st, creative):
            lk = CREATIVE_LOOKS[cname]
            out.append((f"creative: {lk.title}", compose_creative(t_obj, cname), strength, lk.description, False))
    return out


def preview_image(im, ev100=None, n_film=N_FILM, tonal=None, strength=1.0, vision=None, side=PREVIEW_SIDE, creative=0,
                  award: bool = True, award_reach: float = award_prior.DEFAULT_REACH, critic: bool = True):
    """The looks for one picture already in memory (for an app; no file is read or written).

    im: scene-referred linear BT.2020 D65 (H, W, 3) float, any size (CF-Scene is this space). It is
    reduced to `side` px on the long edge. ev100: scene light level from the exposure data
    (EV at ISO 100), or None to let the engine guess from the picture.
    Returns {"neutral_rgb": uint8 RGB, "looks": [{"id", "label", "note", "strength", "depth", "spec",
    "params", "image_rgb": uint8 RGB}]}. Keep a look's dict (without image_rgb) to finish it later.
    """
    im = _small(np.asarray(im), side).astype(np.float64)
    proxy = make_proxy(im)
    st = analyze(proxy)
    base = render(im, GradeParams(display=DisplayParams(peak_in=scene_white(proxy))))
    use_critic = bool(critic and strength > 0.0 and cine_critic.available())
    pool = ThreadPoolExecutor(max_workers=max(2, min(7, os.cpu_count() or 1)))
    try:
        # the depth map (only the depth look uses it) is measured while the scene is embedded and the looks chosen
        depth_job = pool.submit(depth_model.nearness, base) if depth_model.available() else None
        emb = None
        if strength > 0.0 and embed_model.available() and (n_film > 0 or use_critic or (award and award_prior.available())):
            emb = embed_model.embed_images([embed_model.prepare(_to8(base)[..., ::-1])])[0]
        cands = candidates(im, st, ev100, n_film, tonal, strength, vision, creative=creative,
                           award=award, award_reach=award_reach, base_rgb=base, embedding=emb)
        near = near_small = None
        relief = 0.0
        if depth_job is not None:
            near_small, relief = depth_job.result()
            if any(c[4] for c in cands):           # one depth map serves every look that asks for it
                near = full_map(near_small, im)

        def one(spec, k, use_depth, p=None):       # looks are independent: solve and render them side by side
            if p is None:
                p, _ = solve(proxy, st, spec, k)
                if use_depth:
                    p = replace(p, **plan_depth(proxy, near_small, relief, k))
            return p, _to8(render(im, p, WORKING, None, near if use_depth else None))

        # look 1 waits for CineCritic; every other look solves and renders meanwhile
        jobs = [None if (i == 0 and use_critic) else pool.submit(one, c[1], c[2], c[4]) for i, c in enumerate(cands)]
        if use_critic:
            from .styles.looks import TONAL
            label0, spec0, k0, note0, depth0 = cands[0]
            tonal_name = spec0.name.split("+")[0]
            tonal_name = tonal_name if tonal_name in TONAL else "day_soft"
            base_proxy_enc = np.clip(render(proxy, GradeParams(display=DisplayParams(peak_in=scene_white(proxy)))), 0.0, 1.0)
            win_spec, win_p, crep = cine_critic.select_and_polish(
                proxy, st, spec0, tonal_name, k0, base_proxy_enc,
                near_small=near_small if depth0 else None, relief=relief, emb_neutral=emb,
            )
            tag = f" [CineCritic: {crep['recipe']}, d={crep['margin']:+.2f}]" if crep.get("used") else ""
            cands[0] = (label0, win_spec, k0, note0 + tag, depth0)
            jobs[0] = pool.submit(one, win_spec, k0, depth0, win_p)
        done = [j.result() for j in jobs]
    finally:
        pool.shutdown(wait=True)
    looks = [{"id": i, "label": label, "note": note, "strength": k, "depth": use_depth,
              "spec": spec.to_dict(), "params": p.to_dict(), "image_rgb": img[..., ::-1]}
             for i, ((label, spec, k, note, use_depth), (p, img)) in enumerate(zip(cands, done), 1)]
    return {"neutral_rgb": _to8(base)[..., ::-1], "looks": looks}


def finish_image(im, look):
    """Render one look (a dict from preview_image or from <stem>.looks.json) on the full-size picture.

    im: scene-referred linear BT.2020 D65 (H, W, 3). Returns display-encoded sRGB floats in 0..1 at
    the same resolution (float32); write them with imageio.save_image or convert to 8/16 bit.
    """
    im = np.asarray(im, dtype=np.float32)
    p = GradeParams.from_dict(look["params"])  # the solved look: nothing is measured again but depth
    near = None
    if look.get("depth"):                          # the map is measured again, then follows the full-size edges
        base = render(_small(im, PREVIEW_SIDE), GradeParams(display=DisplayParams(peak_in=scene_white(make_proxy(im)))))
        near = full_map(depth_model.nearness(base)[0], im)
    return render(im, p, WORKING, None, near)


def preview_file(src, out_dir, n_film=N_FILM, tonal=None, strength=1.0, vision=None, side=PREVIEW_SIDE):
    """Write the small looks for one photo. Returns the looks list (also saved as <stem>.looks.json)."""
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # a RAW is developed at half size here: four times less work, and the preview is small anyway
    full = load_raw(src, half_size=True) if src.suffix.lower() in RAW_EXT else load_image(src)
    ex = read_exposure(src)
    res = preview_image(full, ex["ev100"] if ex else None, n_film, tonal, strength, vision, side)
    w = res["neutral_rgb"].shape[1]
    tiles = [np.vstack([_bar(["0  NEUTRAL (no grade)", src.name[:70]], w=w), res["neutral_rgb"][..., ::-1]])]
    looks = []
    for look in res["looks"]:
        img = np.ascontiguousarray(look.pop("image_rgb")[..., ::-1])
        look["preview"] = f"{src.stem}__{look['id']}.jpg"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out_dir / look["preview"]))
        tiles.append(np.vstack([_bar([f"{look['id']}  {look['label']}"[:90], look["note"][:110]], w=w,
                                     colour=(140, 220, 255)), img]))
        looks.append(look)
    cols = 3
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack((tiles[r:r + cols] + [blank] * cols)[:cols]) for r in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    if sheet.shape[1] > 3300:                              # keep the sheet easy to open
        k = 3300.0 / sheet.shape[1]
        sheet = cv2.resize(sheet, (3300, round(sheet.shape[0] * k)), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out_dir / f"{src.stem}__looks.jpg"))
    doc = {"source": str(src), "seconds": round(time.time() - t0, 1), "looks": looks}
    (out_dir / f"{src.stem}.looks.json").write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    return doc


def preview_folder(src_dir, out_dir, **kw):
    files = sorted(f for f in Path(src_dir).rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXT)
    rows = []
    for f in files:
        try:
            d = preview_file(f, out_dir, **kw)
            rows.append({"name": f.name, "looks": len(d["looks"]), "seconds": d["seconds"]})
        except Exception as e:                           # one unreadable file must not stop the run
            rows.append({"name": f.name, "error": f"{type(e).__name__}: {e}"[:200]})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def finish_file(looks_json, look_id, dst, src=None, bits=16):
    """Render look `look_id` of a preview at the photo's full resolution. Returns a short report."""
    doc = json.loads(Path(looks_json).read_text(encoding="utf-8"))
    look = next((x for x in doc["looks"] if x["id"] == int(look_id)), None)
    if look is None:
        raise ValueError(f"no look {look_id} in {looks_json}; available: {[x['id'] for x in doc['looks']]}")
    src = Path(src or doc["source"])
    t0 = time.time()
    im = np.asarray(load_image(src), dtype=np.float32)
    save_image(dst, finish_image(im, look), bits)
    return {"source": src.name, "output": str(dst), "look": look["label"],
            "size": [int(im.shape[1]), int(im.shape[0])], "seconds": round(time.time() - t0, 1)}
