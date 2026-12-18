"""ReversalForge adaptive roll analysis for the three-channel engine (trichrome.py), 2026-12-18.

The three-channel engine needs four things about a roll: what kind of film it is, the film's grey line (each layer's contrast and
speed relative to green), the ratio of sunlit white, and the film's dye cross-talk. Read once per roll from small scans of all its
frames, without denoise, and cached in scan.ROLL_DIR. Nothing here depends on the film chosen, so a wrong or unknown film name
changes only the cross-talk matrix and the green contrast (both from the film's data sheet).

  kind      colour_negative   orange mask: the base passes much less blue than red (C-41, ECN-2 with rem-jet removed)
            clear_negative    colour, unmasked base (E-6 cross-processed in C-41, early unmasked films)
            bw_negative       one record: the three channels' densities are one function of each other
            slide             positive: the picture lies below the "base" read on the rebate, because a slide's unexposed rebate is
                              black (Dmax). A mounted slide without sprocket holes cannot be told apart: set kind="slide"
  grey      per band of green density, the commonest colour, each frame voting once (trichrome.grey_points)
  sun       the densest bands that enough frames fill (trichrome.sun_ratio), else SUN_DEFAULT

Thresholds measured on three colour rolls (2026-12-18): base B/R transmission 0.29 (Kodak ColorPlus 200), 0.34 (Vision3 test
roll); channel residual / green spread per frame >= 0.085 (median 0.17-0.38); picture below base <= 2.6 % of a frame."""
import hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import scan, frame
import trichrome as T

VERSION = 1
SIDE = 900          # px, long side of the cached small densities
ROLL_MAX = 40       # frames read per roll (spread over it)
MASK_RATIO = 0.6    # base B/R transmission below this: an orange mask (measured 0.29-0.34; unmasked bases near 1) (assumption)
BW_RESID = 0.05     # roll median of the channels' residual / green spread below this: one record (colour rolls >= 0.085) (assumption)
SLIDE_BELOW = 0.3   # roll median share of the picture below the rebate's density above this: a positive (negatives <= 0.026) (assumption)
KINDS = ("colour_negative", "clear_negative", "bw_negative", "slide")
FILM_FOR = dict(colour_negative="kodak_ultramax_400", clear_negative="kodak_ultramax_400", bw_negative="kodak_ultramax_400", slide="kodak_ultramax_400")
# the film whose data sheet gives cross-talk and green contrast when the roll's film is not named (assumption: a typical C-41 film)


def picture_files(path):
    """The folder's picture frames: the scan's own format, without the bare-light and blank-film frames."""
    path = Path(path).resolve(); folder = path.parent; skip = set(scan.light_frame_names(folder))
    rb = scan.roll_base(path); skip |= {rb["name"]} if rb else set()
    return sorted(f for f in folder.iterdir() if f.suffix.lower() == path.suffix.lower() and f.name not in skip)


def _cache_dir(folder):
    return scan.ROLL_DIR / (scan._roll_file(folder).stem + "_small")


def small_density(f, fix="auto"):
    """Scan densities of one frame at SIDE px: calibrated, straightened, cropped to the picture, no denoise. Cached."""
    f = Path(f); o = _cache_dir(f.parent) / f"{f.stem}_{fix}.npz"
    if o.exists():
        z = np.load(o); return dict(D=z["D"], base_T=z["base_T"], measured=bool(z["measured"]))
    rgb = scan.read_raw(f)[0]; cal = scan.frame_calibration(f, rgb, light_fix=fix); D = scan.scan_density(scan._small(rgb, 2 * SIDE)[0], cal); del rgb
    h, w = D.shape[:2]; sk = cal.get("skew", 0.0); bm = bool(cal.get("base_measured"))
    if 0.1 < abs(sk) < 5:
        D = cv2.warpAffine(D, cv2.getRotationMatrix2D((w / 2, h / 2), sk, 1.0), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    box = frame.film_box(cv2.resize(D, (800, max(1, int(800 * h / w))), interpolation=cv2.INTER_AREA), (h, w)) if bm else None
    y0, y1, x0, x1 = box or frame.frame_box(cv2.resize(D, (615, max(1, int(615 * h / w))), interpolation=cv2.INTER_AREA), (h, w)); D = D[y0:y1, x0:x1]
    if bm:
        c = frame.trim_edges(D); D = D[c[0]:D.shape[0] - c[1], c[2]:D.shape[1] - c[3]]
    D = cv2.resize(D, (SIDE, max(1, int(SIDE * D.shape[0] / D.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)
    o.parent.mkdir(parents=True, exist_ok=True); np.savez(o, D=D, base_T=np.asarray(cal["base_T"], float), measured=bm); return dict(D=D, base_T=np.asarray(cal["base_T"], float), measured=bm)


def _inner(D, k=0.03):
    h, w = D.shape[:2]; a, b = int(h * k), int(w * k); return D[a:h - a, b:w - b]


def kind_of(frames, base_T):
    """Film kind from the frames' small densities and the base transmission (per camera channel, relative to the light)."""
    below, resid = [], []
    for D in frames:
        x = _inner(D)[::3, ::3].reshape(-1, 3); x = x[np.isfinite(x).all(-1)]; g = x[:, 1]
        below.append(float((g < -0.05).mean())); A = np.stack([g, np.ones_like(g)], -1)
        e = [x[:, c] - A @ np.linalg.lstsq(A, x[:, c], rcond=None)[0] for c in (0, 2)]; resid.append(float(np.sqrt(np.mean(np.square(e)))) / max(float(g.std()), 1e-3))
    b = np.asarray(base_T, float); m = dict(base_blue_red=round(float(b[2] / max(b[0], 1e-6)), 3), below_base=round(float(np.median(below)), 4), channel_residual=round(float(np.median(resid)), 3))
    kind = "slide" if m["below_base"] > SLIDE_BELOW else "bw_negative" if m["channel_residual"] < BW_RESID else "colour_negative" if m["base_blue_red"] < MASK_RATIO else "clear_negative"
    return kind, m


def analyse(path, fix="auto", status=lambda **k: None):
    """The roll's analysis for this file's folder (cached): kind, grey points, sun ratio, frames used."""
    path = Path(path).resolve(); files = picture_files(path) or [path]
    cache = scan.ROLL_DIR / (scan._roll_file(path.parent).stem + f"_trichrome_{fix}.json")
    if cache.exists():
        r = json.loads(cache.read_text())
        if r.get("version") == VERSION and r.get("files") == len(files):
            return r
    pick = [files[int(i)] for i in np.unique(np.linspace(0, len(files) - 1, min(ROLL_MAX, len(files))).round())]; done = [0]

    def one(f):
        r = small_density(f, fix); done[0] += 1; status(engine="physics", message=f"Reading the roll ({done[0]}/{len(pick)})"); return r
    with ThreadPoolExecutor(3) as ex:
        S = list(ex.map(one, pick))
    frames = [_inner(s["D"]) for s in S]; base = np.median([s["base_T"] for s in S], 0); kind, m = kind_of(frames, base)
    if kind == "slide":  # the slide's density from the light, not from its black rebate: the clearest film becomes 0
        off = -np.log10(np.maximum(base, 1e-6)); frames = [D + np.float32(off) for D in frames]
        clear = np.percentile(np.concatenate([D[::3, ::3].reshape(-1, 3) for D in frames]), 0.1, 0); frames = [D - np.float32(clear) for D in frames]
        m["slide_clear"] = np.round(clear, 4).tolist()  # density of the clearest film from the light
    G, RB, V = T.grey_points(frames); sun = T.sun_ratio(G, RB, V, len(frames))
    r = dict(version=VERSION, files=len(files), frames=[f.name for f in pick], kind=kind, measures=m, base_T=np.round(base, 4).tolist(),
             grey=dict(G=np.round(G, 4).tolist(), RB=np.round(RB, 4).tolist(), votes=V.tolist()),
             sun=sun or list(T.SUN_DEFAULT), sun_source="measured: the roll's densest well-filled bands" if sun else "default (thin roll): median of three measured rolls",
             base_measured=bool(np.mean([s["measured"] for s in S]) > 0.5), when=time.strftime("%Y-%m-%d %H:%M:%S"))
    scan.ROLL_DIR.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(r, indent=1)); return r


def grey_line(roll, gamma):
    """The roll's grey line for a film of green contrast gamma."""
    G = np.asarray(roll["grey"]["G"], float); RB = np.asarray(roll["grey"]["RB"], float).reshape(-1, 2)
    if roll["kind"] == "bw_negative" or len(G) < 3:  # one record (or too few points): the layers move together
        return dict(gamma=[gamma] * 3, speed=[1.0] * 3, rms=0.0)
    return T.fit_line(G, RB, gamma, roll["sun"])
