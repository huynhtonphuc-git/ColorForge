"""ReversalForge v2 adaptive roll analysis for the three-channel engine.

Fixes Problem 12 (order bug: calibrates roll light/base before listing picture frames),
adds likelihood-based film identification (film_id.py), builds the physical daylight +
Planckian illuminant locus, and runs the joint roll + illuminant estimator
(trichrome.fit_joint_roll) with honest uncertainty/confidence outputs.

Backward compatible with all v1 signatures and tests/reversalforge_tests/test_adapt.py.
"""
import json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import scan, frame, invert, film_id
import trichrome as T

VERSION = 4
SIDE = 900          # px, long side of cached small densities
ROLL_MAX = 40       # max frames read per roll
MASK_RATIO = 0.6    # base B/R below this: orange mask (measured 0.29-0.34; unmasked ~1) (assumption)
BW_RESID = 0.05     # channel residual / green spread below this: B&W (colour >= 0.085) (assumption)
SLIDE_BELOW = 0.3   # share of picture below rebate density above this: slide (negatives <= 0.026) (assumption)
KINDS = ("colour_negative", "clear_negative", "bw_negative", "slide")
FILM_FOR = dict(
    colour_negative="kodak_ultramax_400",
    clear_negative="kodak_ultramax_400",
    bw_negative="kodak_ultramax_400",
    slide="kodak_ultramax_400",
)


def _ensure_calibrated(path, fix="auto", status=lambda **k: None):
    """Fix for order bug (Problem 12): ensure roll light/base calibration exists before
    listing picture frames, so bare-light and blank-film frames are never counted as pictures."""
    path = Path(path).resolve()
    folder = path.parent
    fc_light = scan._roll_file(folder).with_name(scan._roll_file(folder).stem + "_light.json")
    fc_base = scan._base_file(folder)
    if not fc_light.exists() or not fc_base.exists():
        status(engine="input", message="Calibrating roll light and base before reading frames")
        rgb = scan.read_raw(path)[0]
        scan.frame_calibration(path, rgb, status=status, light_fix=fix)


def picture_files(path):
    """The folder's picture frames: the scan's own format, without bare-light and blank-film frames."""
    path = Path(path).resolve()
    folder = path.parent
    skip = set(scan.light_frame_names(folder))
    rb = scan.roll_base(path)
    skip |= {rb["name"]} if rb else set()
    return sorted(f for f in folder.iterdir() if f.suffix.lower() == path.suffix.lower() and f.name not in skip)


def _cache_dir(folder):
    return scan.ROLL_DIR / (scan._roll_file(folder).stem + "_small")


def small_density(f, fix="auto"):
    """Scan densities of one frame at SIDE px: calibrated, straightened, cropped, no denoise. Cached."""
    f = Path(f)
    o = _cache_dir(f.parent) / f"{f.stem}_{fix}.npz"
    if o.exists():
        z = np.load(o)
        return dict(D=z["D"], base_T=z["base_T"], measured=bool(z["measured"]))
    rgb = scan.read_raw(f)[0]
    cal = scan.frame_calibration(f, rgb, light_fix=fix)
    D = scan.scan_density(scan._small(rgb, 2 * SIDE)[0], cal)
    del rgb
    h, w = D.shape[:2]
    sk = cal.get("skew", 0.0)
    bm = bool(cal.get("base_measured"))
    if 0.1 < abs(sk) < 5:
        D = cv2.warpAffine(D, cv2.getRotationMatrix2D((w / 2, h / 2), sk, 1.0), (w, h),
                           flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    box = frame.film_box(cv2.resize(D, (800, max(1, int(800 * h / w))), interpolation=cv2.INTER_AREA), (h, w)) if bm else None
    y0, y1, x0, x1 = box or frame.frame_box(cv2.resize(D, (615, max(1, int(615 * h / w))), interpolation=cv2.INTER_AREA), (h, w))
    D = D[y0:y1, x0:x1]
    if bm:
        c = frame.trim_edges(D)
        D = D[c[0]:D.shape[0] - c[1], c[2]:D.shape[1] - c[3]]
    D = cv2.resize(D, (SIDE, max(1, int(SIDE * D.shape[0] / D.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)
    o.parent.mkdir(parents=True, exist_ok=True)
    np.savez(o, D=D, base_T=np.asarray(cal["base_T"], float), measured=bm)
    return dict(D=D, base_T=np.asarray(cal["base_T"], float), measured=bm)


def _inner(D, k=0.03):
    h, w = D.shape[:2]
    a, b = int(h * k), int(w * k)
    return D[a:h - a, b:w - b]


def kind_of(frames, base_T):
    """Film kind from the frames' small densities and base transmission."""
    below, resid = [], []
    for D in frames:
        x = _inner(D)[::3, ::3].reshape(-1, 3)
        x = x[np.isfinite(x).all(-1)]
        g = x[:, 1]
        below.append(float((g < -0.05).mean()))
        A = np.stack([g, np.ones_like(g)], -1)
        e = [x[:, c] - A @ np.linalg.lstsq(A, x[:, c], rcond=None)[0] for c in (0, 2)]
        resid.append(float(np.sqrt(np.mean(np.square(e)))) / max(float(g.std()), 1e-3))
    b = np.asarray(base_T, float)
    m = dict(
        base_blue_red=round(float(b[2] / max(b[0], 1e-6)), 3),
        below_base=round(float(np.median(below)), 4),
        channel_residual=round(float(np.median(resid)), 3),
    )
    kind = (
        "slide" if m["below_base"] > SLIDE_BELOW
        else "bw_negative" if m["channel_residual"] < BW_RESID
        else "colour_negative" if m["base_blue_red"] < MASK_RATIO
        else "clear_negative"
    )
    return kind, m


def _estimate_neutral_slopes(G, RB):
    G = np.asarray(G, float)
    RB = np.asarray(RB, float).reshape(-1, 2)
    m = (G >= 0.15) & (G <= 1.25)
    if m.sum() >= 3:
        sr = float(np.polyfit(G[m], RB[m, 0], 1)[0])
        sb = float(np.polyfit(G[m], RB[m, 1], 1)[0])
        return [sr, 1.0, sb]
    return None


def analyse(path, fix="auto", status=lambda **k: None, light_model="white_led"):
    """The roll's v2 analysis (cached): kind, grey points, per-frame bands, sun ratio,
    film ID posterior, physical illuminant locus, and confidence metrics."""
    path = Path(path).resolve()
    _ensure_calibrated(path, fix=fix, status=status)
    files = picture_files(path) or [path]
    cache = scan.ROLL_DIR / (scan._roll_file(path.parent).stem + f"_trichrome_v3_{fix}.json")
    if cache.exists():
        r = json.loads(cache.read_text())
        if r.get("version") == VERSION and r.get("files") == len(files):
            return r

    pick = [files[int(i)] for i in np.unique(np.linspace(0, len(files) - 1, min(ROLL_MAX, len(files))).round())]
    done = [0]

    def one(f):
        r = small_density(f, fix)
        done[0] += 1
        status(engine="physics", message=f"Reading the roll ({done[0]}/{len(pick)})")
        return r

    with ThreadPoolExecutor(3) as ex:
        S = list(ex.map(one, pick))

    base = np.median([s["base_T"] for s in S], 0)
    base_measured = bool(np.mean([s["measured"] for s in S]) > 0.5)
    # v4: On rolls without a blank-film base frame (e.g. Roll 0390 Reflx Lab 100 / 0384),
    # re-anchor every frame to the roll's robust median base_T, then measure & subtract the
    # true roll-wide plastic-base + C-41 fog D_min offset BEFORE fitting grey points & spline!
    reanchored_frames = []
    for s in S:
        D_f = _inner(s["D"])
        if not s["measured"]:
            D_f = T.reanchor_base(D_f, s["base_T"], base)
        reanchored_frames.append(D_f)
    kind, m = kind_of(reanchored_frames, base)
    if not base_measured and kind in ("colour_negative", "clear_negative"):
        d_min_roll = T.estimate_roll_dmin(reanchored_frames)
        frames = [(D - d_min_roll).astype(np.float32) for D in reanchored_frames]
        m["d_min_roll"] = np.round(d_min_roll, 5).tolist()
    else:
        d_min_roll = np.zeros(3, dtype=np.float32)
        frames = reanchored_frames
    if kind == "slide":
        off = -np.log10(np.maximum(base, 1e-6))
        frames = [D + np.float32(off) for D in frames]
        clear = np.percentile(np.concatenate([D[::3, ::3].reshape(-1, 3) for D in frames]), 0.1, 0)
        frames = [D - np.float32(clear) for D in frames]
        m["slide_clear"] = np.round(clear, 4).tolist()

    G, RB, V = T.grey_points(frames)
    f_bands = T.frame_band_peaks(frames) if kind in ("colour_negative", "clear_negative") else []
    sun = T.sun_ratio(G, RB, V, len(frames))
    slopes = _estimate_neutral_slopes(G, RB)

    # Identify camera & light for likelihood film ID
    f0 = pick[0]
    info = scan.exif_info(f0)
    ssf, cam_prov = invert.camera_ssf(info.get("model"))
    cal0 = scan.frame_calibration(f0, scan.read_raw(f0)[0], light_fix=fix)
    I_spd, lfit = invert.fit_light(ssf, cal0["light_centre"], model=light_model)
    fid = film_id.identify_film(base, ssf, I_spd, slope_rgb=slopes, kind=kind)
    locus = invert.build_illuminant_locus(fid["film_id"])

    # Serialize per-frame band peaks compactly
    f_bands_ser = [
        dict(fi=int(p["fi"]), G=np.round(p["G"], 4).tolist(), RB=np.round(p["RB"], 4).tolist(), N=np.round(p["N"], 1).tolist())
        for p in f_bands
    ]

    r = dict(
        version=VERSION,
        files=len(files),
        frames=[f.name for f in pick],
        kind=kind,
        measures=m,
        base_T=np.round(base, 4).tolist(),
        d_min_roll=np.round(d_min_roll, 5).tolist(),
        grey=dict(G=np.round(G, 4).tolist(), RB=np.round(RB, 4).tolist(), votes=V.tolist()),
        frame_bands=f_bands_ser,
        sun=sun or list(T.SUN_DEFAULT),
        sun_source="measured: the roll's densest well-filled bands" if sun else "default (thin roll): median of three measured rolls",
        sun_measured=bool(sun is not None),
        film_id=fid,
        light_model=light_model,
        light_fit=lfit,
        light_centre=np.round(cal0["light_centre"], 5).tolist(),
        illum_axis=np.round(locus["axis"], 4).tolist(),
        base_measured=base_measured,
        when=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    scan.ROLL_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(r, indent=1))
    return r


def grey_line(roll, gamma, use_joint=True):
    """The roll's grey line for a film of green contrast gamma.
    Uses the joint roll + physical illuminant estimator when per-frame bands are present,
    else falls back cleanly to pooled `fit_line` (keeps test_adapt.py passing).
    """
    G = np.asarray(roll["grey"]["G"], float)
    RB = np.asarray(roll["grey"]["RB"], float).reshape(-1, 2)
    if roll["kind"] == "bw_negative" or len(G) < 3:
        return dict(gamma=[gamma] * 3, speed=[1.0] * 3, rms=0.0, confidence=0.0 if len(G) < 3 else 1.0)
    f_bands = roll.get("frame_bands")
    if use_joint and f_bands and len(f_bands) >= 3:
        fb = [dict(fi=p["fi"], G=np.asarray(p["G"], float), RB=np.asarray(p["RB"], float), N=np.asarray(p["N"], float)) for p in f_bands]
        axis = roll.get("illum_axis")
        return T.fit_joint_roll(fb, gamma, roll["sun"], illum_axis=axis)
    res = T.fit_line(G, RB, gamma, roll["sun"])
    res["confidence"] = round(float(np.exp(-0.5 * (res["rms"] / 0.045) ** 2)), 3)
    return res
