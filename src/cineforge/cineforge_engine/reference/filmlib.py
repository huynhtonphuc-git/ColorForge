"""Film library: grade a photo toward what graded films did with a SIMILAR scene.

Each library entry is one film frame reduced to numbers: an embedding of what it shows
(vision/embed.py) and the palette-design measurements of reference/design.py. For a photo, the
frames showing the most similar scene are found, the most coherent group of looks among them is
kept, and their measurements are merged into one PaletteDesign. The planner then grades toward
that design exactly as it does for a `Ref/` folder: a difference per tonal zone, never a copy, and
light accents only where the photo has such lights.

No frame is stored in the library, only these numbers (tools/study_films.py builds it).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .design import PaletteDesign, _accents

LIB_PATH = Path(__file__).resolve().parents[2] / "data" / "looks" / "filmlib.npz"  # src/cineforge/data/looks (moved 2026-11-15)
POOL = 16          # most similar frames considered (assumption)
PER_FILM = 2       # at most this many of them from one film, so one film cannot be the whole answer
GROUP = 6          # frames merged into the design (assumption)
_cache = {}

# Which light classes of film frames (from the dataset's own human tags) may stand as reference for
# each tonal style. A sunlit photo is never graded toward a night frame, however alike the place.
DAY = ("day_sunny", "day_soft", "day_overcast", "mixed")
LIGHT_FOR = {
    "day_hard": DAY, "day_soft": DAY, "atmosphere": DAY,
    "dusk": ("day_soft", "day_overcast", "mixed", "practical", "artificial", "fire", "night_moon"),
    "night": ("practical", "artificial", "fire", "night_moon"),
}


def light_class(rec) -> str:
    """One coarse light class per frame, from the dataset's tags (no model of ours involved)."""
    lt, li = set(rec.get("lighting_type", [])), set(rec.get("lighting", []))
    if "Moonlight" in lt:
        return "night_moon"
    if "Firelight" in lt:
        return "fire"
    if "Sunny" in lt or ("Daylight" in lt and "Hard light" in li and "Overcast" not in lt):
        return "day_sunny"
    if "Overcast" in lt:
        return "day_overcast"
    if "Daylight" in lt and not (lt & {"Artificial light", "Practical light", "Fluorescent"}):
        return "day_soft"
    if "Daylight" in lt:
        return "mixed"
    if "Practical light" in lt:
        return "practical"
    if lt & {"Artificial light", "Fluorescent"}:
        return "artificial"
    return "other"


def trim_bars(img8):
    """Drop black letterbox / pillarbox bars from a display-encoded uint8 picture."""
    m = img8.max(-1)
    rows, cols = np.where(m.max(1) > 16)[0], np.where(m.max(0) > 16)[0]
    if len(rows) < 16 or len(cols) < 16:
        return img8
    return img8[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def build(root, out=LIB_PATH, batch=32):
    """index.jsonl + measures.jsonl + frames/ -> one .npz of numbers."""
    import cv2
    from ..vision import embed
    root = Path(root)
    recs = {}
    for line in open(root / "index.jsonl", encoding="utf-8"):
        r = json.loads(line)
        recs[r["file"]] = r
    rows, seen = [], set()
    for line in open(root / "measures.jsonl", encoding="utf-8"):
        m = json.loads(line)
        if m["file"] in recs and m["file"] not in seen and not m.get("mono") and "bin_chroma" in m:
            seen.add(m["file"])
            rows.append({**recs[m["file"]], **m})
    old = {}
    if Path(out).exists():                        # frames embedded by an earlier build are not embedded again
        z = np.load(out, allow_pickle=False)
        old = {str(f): e for f, e in zip(z["files"], z["emb"].astype(np.float32))}
    new = [r for r in rows if r["file"] not in old]
    for i in range(0, len(new), batch):
        ims = []
        for r in new[i:i + batch]:
            im = cv2.imdecode(np.fromfile(str(root / "frames" / r["file"]), np.uint8), cv2.IMREAD_COLOR)
            ims.append(embed.prepare(trim_bars(im[..., ::-1])))
        for r, e in zip(new[i:i + batch], embed.embed_images(ims)):
            old[r["file"]] = e
        if (i // batch) % 10 == 0:
            print(f"embedded {i + len(ims)} / {len(new)}", flush=True)
    embs = [np.stack([old[r["file"]] for r in rows])]
    films = sorted({r["film"] for r in rows})
    fid = {f: i for i, f in enumerate(films)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(emb=np.concatenate(embs).astype(np.float16),
        roles=np.array([r["roles"] for r in rows], np.float32), share=np.array([r["share"] for r in rows], np.float32),
        light_hist=np.array([r["light_hist"] for r in rows], np.float32),
        light_energy=np.array([r["light_energy"] for r in rows], np.float32),
        bin_chroma=np.array([r["bin_chroma"] for r in rows], np.float32),
        chroma_p95=np.array([r["chroma_p95"] for r in rows], np.float32),
        tone=np.array([r["tone"] for r in rows], np.float32),
        film=np.array([fid[r["film"]] for r in rows], np.int32), films=np.array(films),
        files=np.array([r["file"] for r in rows]), cls=np.array([light_class(r) for r in rows]))
    looks, arrays["look"] = build_looks(arrays)
    np.savez_compressed(out, **arrays)
    Path(out).with_name("film_looks.json").write_text(json.dumps(looks, indent=1), encoding="utf-8")
    return len(rows), len(films), len(looks)


def load(path=None):
    path = Path(LIB_PATH if path is None else path)
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime)
    if _cache.get("key") != key:
        z = np.load(path, allow_pickle=False)
        lib = {k: z[k] for k in z.files}
        lib["emb"] = lib["emb"].astype(np.float32)
        _cache["lib"], _cache["key"] = lib, key
    return _cache["lib"]


def neighbours(vec, lib, pool=POOL, per_film=PER_FILM, classes=None):
    """Indices of the most similar frames, best first, at most `per_film` from any one film,
    only among frames whose light class is in `classes` (all frames if None)."""
    sims = lib["emb"] @ vec
    ok = np.ones(len(sims), bool) if classes is None else np.isin(lib["cls"], list(classes))
    out, count = [], {}
    for i in np.argsort(-sims):
        if not ok[i]:
            continue
        f = int(lib["film"][i])
        if count.get(f, 0) >= per_film:
            continue
        count[f] = count.get(f, 0) + 1
        out.append(int(i))
        if len(out) >= pool:
            break
    return out, sims


def coherent_group(idx, lib, size=GROUP):
    """Among the similar frames, the `size` whose looks agree most with each other.

    Averaging every neighbour mixes opposite looks into grey. The look of a frame is taken as its
    three ambient role colours; the group is the frame with the nearest `size - 1` neighbours in
    that look space, together with those neighbours.
    """
    look = lib["roles"][idx].reshape(len(idx), -1)
    d = np.linalg.norm(look[:, None, :] - look[None, :, :], axis=-1)
    size = min(size, len(idx))
    near = np.sort(d, axis=1)[:, :size].sum(1)
    c = int(np.argmin(near[:max(1, len(idx) // 2)]))     # the centre is one of the nearer half
    return [idx[j] for j in np.argsort(d[c])[:size]]


def _design(grp, w, lib, name) -> PaletteDesign:
    w = np.asarray(w, np.float64) / max(float(np.sum(w)), 1e-9)
    hist = (lib["light_hist"][grp] * w[:, None]).sum(0)
    return PaletteDesign(
        name=name, sources=sorted({str(lib["films"][lib["film"][i]]) for i in grp}),
        roles=[tuple(float(v) for v in (lib["roles"][grp, z] * w[:, None]).sum(0)) for z in range(3)],
        role_share=[float(v) for v in (lib["share"][grp] * w[:, None]).sum(0)],
        accents=_accents(hist, lib["bin_chroma"][grp].max(0)),
        chroma_p95=float((lib["chroma_p95"][grp] * w).sum()),
        key=float((lib["tone"][grp, 0] * w).sum()),
        spread=float(((lib["tone"][grp, 2] - lib["tone"][grp, 1]) * w).sum()),
        tone=[float(v) for v in (lib["tone"][grp] * w[:, None]).sum(0)])


def _embed(display_rgb):
    from ..vision import embed
    x = np.asarray(display_rgb)
    if x.dtype != np.uint8:
        x = (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return embed.embed_images([embed.prepare(x)])[0]


def film_design(display_rgb, lib=None, name="film", tonal=None) -> tuple:
    """Display-encoded picture of the photo (neutral rendering) -> (PaletteDesign, info): the
    consensus of several films. `tonal`: the photo's tonal style; limits references to matching light.

    Measured 2026-11-14: a consensus of films is a dull design (opposite looks cancel); prefer
    film_variants, which keeps each film's look whole."""
    lib = lib or load()
    if lib is None:
        raise FileNotFoundError("film library not built (looks/filmlib.npz)")
    pool, sims = neighbours(_embed(display_rgb), lib, classes=LIGHT_FOR.get(tonal))
    grp = coherent_group(pool, lib)
    w = np.array([sims[i] for i in grp], np.float64)
    des = _design(grp, np.maximum(w - 0.8 * w.min(), 1e-6), lib, name)
    info = {"films": des.sources, "frames": [str(lib["files"][i]) for i in grp],
            "classes": [str(lib["cls"][i]) for i in grp], "similarity": [round(float(sims[i]), 3) for i in grp]}
    return des, info


def film_variants(display_rgb, lib=None, tonal=None, n=3, per_film=3) -> list:
    """The `n` films whose frames show the most similar scene, each as its own design.

    Returns [(PaletteDesign, info)], most similar film first. Each design is read from that film's
    own matching frames only (up to `per_film`), so a film's look arrives whole instead of being
    averaged with other films' looks."""
    lib = lib or load()
    if lib is None:
        raise FileNotFoundError("film library not built (looks/filmlib.npz)")
    pool, sims = neighbours(_embed(display_rgb), lib, pool=POOL * 2, per_film=per_film,
                            classes=LIGHT_FOR.get(tonal))
    by_film = {}
    for i in pool:
        by_film.setdefault(int(lib["film"][i]), []).append(i)
    out = []
    for f, grp in list(by_film.items())[:n]:              # dict keeps the order of first (best) appearance
        title = str(lib["films"][f])
        des = _design(grp, [sims[i] for i in grp], lib, "film_" + "".join(c if c.isalnum() else "_" for c in title))
        out.append((des, {"film": title, "frames": [str(lib["files"][i]) for i in grp],
                          "classes": [str(lib["cls"][i]) for i in grp],
                          "similarity": [round(float(sims[i]), 3) for i in grp]}))
    return out


# How a film design is applied (assumptions, judged on sheets 2026-11-14):
ROLE_REACH = 0.6      # zone colours go this far toward the design's separation ...
ROLE_CAST = 0.4       # ... but only this share of its overall cast (the rest stays the photo's balance)
TONE_REACH = 0.25     # films are keyed for a dark room; a photo takes a quarter of that
EDITOR_CHROMA_P95 = 0.081   # measured: median of 410 human edits (docs/round6_data)
AMBIENT_DESAT = 0.0   # the ambient is not greyed to make lights pop (that is for neon designs)


def register_film(design: PaletteDesign) -> str:
    """Register a film design as a palette grade (see design.register). Returns the palette name."""
    from dataclasses import replace
    from .design import LIBRARY, register
    # films are less colourful than photo edits (film study); meet halfway so the photo's own light
    # (a golden hour) is not drained
    design = replace(design, chroma_p95=0.5 * (design.chroma_p95 + EDITOR_CHROMA_P95))
    pname = register(design, role_reach=ROLE_REACH, tone_reach=TONE_REACH, role_cast=ROLE_CAST,
                     ambient_desat=AMBIENT_DESAT)
    LIBRARY[pname] = design
    return pname


def unregister(pname: str) -> None:
    """Remove a per-photo film design again, so it is not offered to the next photo."""
    from ..styles.looks import PALETTES, TONAL
    from .design import LIBRARY
    for t in TONAL.values():
        t.palettes.pop(pname, None)
    PALETTES.pop(pname, None)
    LIBRARY.pop(pname, None)


# ---------------------------------------------------------------- the look library (numbers only)
# Frames are grouped by their LOOK (ambient colour per tonal zone, colourfulness, key), separately
# for day light and for dark / artificial light. Each group becomes one named PaletteDesign. The
# library file holds no picture and no embedding of a single frame's look: only group medians.
LOOKS_PATH = LIB_PATH.with_name("film_looks.json")
LOOK_GROUPS = {"day": DAY, "dark": ("practical", "artificial", "fire", "night_moon")}
GROUPS_FOR = {"day_hard": ("day",), "day_soft": ("day",), "atmosphere": ("day",),
              "dusk": ("day", "dark"), "night": ("dark",)}
LOOKS_PER_GROUP = 8      # assumption: enough to separate the families seen, few enough to stay distinct
MIN_FILMS = 8            # a look seen in fewer films than this is one film's habit, not a family
_HUES = ((20, "red"), (45, "orange"), (80, "amber"), (115, "yellow"), (165, "green"), (215, "teal"),
         (255, "blue"), (300, "violet"), (345, "magenta"), (360, "red"))


def _hue_name(a, b, floor=0.008):
    import math
    if math.hypot(a, b) < floor:
        return "neutral"
    h = math.degrees(math.atan2(b, a)) % 360.0
    return next(n for lim, n in _HUES if h <= lim)


def _look_features(lib, idx):
    """Look space: the three role colours (Oklab), colourfulness, and key at 0.01 Oklab per stop."""
    return np.concatenate([lib["roles"][idx].reshape(len(idx), -1), lib["chroma_p95"][idx, None] * 0.5,
                           lib["tone"][idx, :1] * 0.01], axis=1).astype(np.float64)


def build_looks(lib, k=LOOKS_PER_GROUP, seed=7):
    """Cluster the library's frames into named looks. Returns (looks: list of dict, look id per frame)."""
    from scipy.cluster.vq import kmeans2
    look_of = np.full(len(lib["film"]), -1, np.int32)
    looks = []
    for group, classes in LOOK_GROUPS.items():
        idx = np.where(np.isin(lib["cls"], list(classes)))[0]
        if len(idx) < k * 10:
            continue
        feats = _look_features(lib, idx)
        _, lab = kmeans2(feats, k, seed=seed, minit="++", iter=50)
        for c in range(k):
            mem = idx[lab == c]
            films = lib["film"][mem]
            if len(set(films.tolist())) < MIN_FILMS:
                continue
            roles = np.median(lib["roles"][mem], axis=0)
            tone = np.median(lib["tone"][mem], axis=0)
            hist = lib["light_hist"][mem].sum(0)
            top = [str(lib["films"][f]) for f, _ in sorted(
                ((f, int((films == f).sum())) for f in set(films.tolist())), key=lambda t: -t[1])[:5]]
            sh, hi = _hue_name(*roles[0]), _hue_name(*roles[2])
            depth = "low key" if tone[0] < np.median(lib["tone"][idx, 0]) - 0.6 else (
                "bright" if tone[0] > np.median(lib["tone"][idx, 0]) + 0.6 else "mid key")
            lid = len(looks)
            looks.append({"id": lid, "group": group, "name": f"{sh} shadows, {hi} highlights, {depth}",
                          "frames": int(len(mem)), "films": int(len(set(films.tolist()))), "seen_in": top,
                          "roles": [[float(v) for v in r] for r in roles],
                          "role_share": [float(v) for v in np.median(lib["share"][mem], axis=0)],
                          "accents": [list(a) for a in _accents(hist, np.percentile(lib["bin_chroma"][mem], 90, axis=0))],
                          "chroma_p95": float(np.median(lib["chroma_p95"][mem])),
                          "tone": [float(v) for v in tone]})
            look_of[mem] = lid
    return looks, look_of


def load_looks(path=None):
    path = Path(LOOKS_PATH if path is None else path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def look_design(look) -> PaletteDesign:
    return PaletteDesign(name=f"film{look['id']:02d}", sources=look["seen_in"],
                         roles=[tuple(r) for r in look["roles"]], role_share=look["role_share"],
                         accents=[tuple(a) for a in look["accents"]], chroma_p95=look["chroma_p95"],
                         key=look["tone"][0], spread=look["tone"][2] - look["tone"][1], tone=look["tone"])


MIN_APART = 0.02     # Oklab: two offered looks differ at least this much in their role colours (assumption)


def pick_looks(tonal, display_rgb=None, n=3, looks=None, lib=None, embedding=None) -> list:
    """The `n` looks to offer a photo: right light group, mutually distinct, and (when the picture
    and the embedding model are available) ranked by how often films used each look for scenes
    like this one. Without the model the looks are ranked by how many films use them."""
    looks = looks if looks is not None else load_looks()
    cand = [l for l in looks if l["group"] in GROUPS_FOR.get(tonal, ("day", "dark"))]
    votes = {l["id"]: 0.0 for l in cand}
    ranked_by = "films"
    if embedding is not None or display_rgb is not None:
        from ..vision import embed
        lib = lib or load()
        if lib is not None and "look" in lib and (embedding is not None or embed.available()):
            vec = embedding if embedding is not None else _embed(display_rgb)
            pool, sims = neighbours(vec, lib, pool=60, per_film=2, classes=LIGHT_FOR.get(tonal))
            for i in pool:
                lid = int(lib["look"][i])
                if lid in votes:
                    votes[lid] += float(sims[i])
            ranked_by = "similar scenes"
    order = sorted(cand, key=lambda l: (-votes[l["id"]], -l["films"]))
    out = []
    for l in order:
        r = np.asarray(l["roles"]).ravel()
        if all(np.linalg.norm(r - np.asarray(o["roles"]).ravel()) >= MIN_APART for o in out):
            out.append({**l, "votes": round(votes[l["id"]], 2), "ranked_by": ranked_by})
        if len(out) >= n:
            break
    return out
