"""ReversalForge stage 1: a camera scan of a negative -> camera-native transmittance and scan densities.

A camera "scan" is a raw photo of film on a light source. We need, per pixel, the density of the film in the camera's own channels,
relative to the unexposed film (base + fog, i.e. the orange mask):  D_cam = -log10(x / B(x, y)), where x is camera-native raw
(black-subtracted, no white balance, no colour matrix: the camera is a densitometer here) and B the raw value of base + fog at that
pixel. B varies over the frame with the light pad's unevenness and the lens fall-off (measured on the test roll: +-15 % between holes,
not radial), so the light is a smooth field: log L_c(x, y) = a_c + b1 x + b2 y + b3 x^2 + b4 x y, x and y in -1..1 on the sensor.

Roll calibration (all frames of a roll share the light, lens and exposure, so frames without sprocket holes use their roll's):
  light   sprocket holes (no film): their raw RGB is the light itself; their positions give the light field     measured
  base    the rebate around the holes after flat-fielding: base + fog transmittance                             measured
  field   shape above, shared by the three channels; between the two hole rows it is interpolated              assumption
  frames without holes use the roll's mean light with a flat field (their framing differs)                     assumption
"""
import hashlib, json, time
from pathlib import Path

import cv2
import numpy as np
import rawpy

import bridge  # noqa: F401  (puts src/colorforge on sys.path)
from camera_raw import estimate_noise, exif_info
from cf_dng import demosaic

ROOT = Path(__file__).resolve().parents[2]
ROLL_DIR = ROOT / "output" / "reversalforge_rolls"
_ROLLS = {}
LIGHT_TOL = 0.2     # log10: a frame's own hole light may differ from its roll's by the light field's spread, not more (assumption)


def read_raw(path, denoiser=None, strength=0.15, also_noisy=False):
    """Camera-native linear RGB (black-subtracted, /white, no white balance or matrix), full resolution, the camera's orientation
    applied. denoiser: shared PMRID RawDenoiser or None. also_noisy: also return the scan without denoise. strength < 1 keeps part of the input's own high frequencies: on a film scan
    those hold the grain, which must survive (checked by research/analysis/reversalforge/grain_check.py)."""
    with rawpy.imread(str(path)) as r:
        raw = np.asarray(r.raw_image_visible, np.float32); cols = np.asarray(r.raw_colors_visible); black = np.asarray(r.black_level_per_channel, np.float32)
        white = float(r.white_level); flip = r.sizes.flip
    fix = lambda c: 1 if c == 3 else int(c)
    pattern = [fix(cols[0, 0]), fix(cols[0, 1]), fix(cols[1, 0]), fix(cols[1, 1])]
    lv = black[cols]; cfa = (raw - lv) / np.maximum(white - lv, 1); clip = raw >= white * 0.995
    H, W = cfa.shape; H -= H % 2; W -= W % 2; cfa = cfa[:H, :W]; clip = clip[:H, :W]; info = exif_info(path)
    rep = dict(file=Path(path).name, make=info["make"], model=info["model"], iso=info["iso"], exposure_s=info["exposure_s"], clipped_pct=round(float(clip.mean() * 100), 3))
    est = estimate_noise(cfa, pattern); rep["noise"] = est; noisy = cfa
    if denoiser is not None and est:
        out, change, dn = denoiser(cfa, pattern, est["a"], est["b"], keep_lowfreq_sigma=4.0, strength=strength)
        cfa = np.where(clip, cfa, out); rep["denoise"] = dict(dn, change_sigma_median=float(np.median(change)))
    turn = lambda a: np.rot90(a, {3: 2, 5: 1, 6: 3}.get(flip, 0)).copy()
    rgb = turn(demosaic(cfa, pattern))
    if also_noisy:  # the same scan without denoise too (dust is found on it; its luma texture can be given back): one raw read
        return rgb, rep, (rgb if noisy is cfa else turn(demosaic(noisy, pattern)))
    return rgb, rep


def _small(rgb, side=1600):
    k = min(1.0, side / max(rgb.shape[:2])); return cv2.resize(rgb, (max(1, int(rgb.shape[1] * k)), max(1, int(rgb.shape[0] * k))), interpolation=cv2.INTER_AREA), k


def _xy(shape):
    H, W = shape[:2]; y, x = np.mgrid[0:H, 0:W].astype(np.float32); return x / max(W - 1, 1) * 2 - 1, y / max(H - 1, 1) * 2 - 1


def _terms(x, y):
    return [x, y, x * x, x * y]


def find_holes(small):
    """Sprocket holes: bright compact blobs well above the film. Returns list of (mean RGB, x, y) or []."""
    g = small[..., 1]; med = float(np.median(g)); top = float(np.percentile(g, 99.95))
    if top < 3.0 * med:
        return []
    m = (g > 0.6 * top).astype(np.uint8); m = cv2.erode(m, np.ones((5, 5), np.uint8)); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    H, W = g.shape; px = H * W; holes = []
    for i in range(1, n):
        if px * 2e-5 < st[i, 4] < px * 4e-3:
            holes.append((small[lab == i].mean(0), cen[i][0] / (W - 1) * 2 - 1, cen[i][1] / (H - 1) * 2 - 1))
    return holes if len(holes) >= 4 else []


def light_field(cal, shape):
    """Relative light field (H, W), 1 at the sensor centre: the measured flat of the roll's light frames when there is one, else
    the smooth model."""
    if cal.get("flat") is not None:
        f = np.asarray(cal["flat"], np.float32); return cv2.resize(f, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    c = cal.get("field", [0.0] * 4); x, y = _xy(shape); return np.exp(sum(np.float32(k) * t for k, t in zip(c, _terms(x, y)))).astype(np.float32)


def calibrate(small, holes):
    """Light at the sensor centre L0 (RGB), its field, and base + fog transmittance T_base (RGB), from one frame with sprocket holes."""
    L = np.array([h[0] for h in holes], np.float64); x = np.array([h[1] for h in holes]); y = np.array([h[2] for h in holes]); n = len(L)
    T = np.stack(_terms(x, y), -1); span = [np.ptp(x) > 0.2, np.ptp(y) > 0.2]; use = [j for j, ok in enumerate([span[0], span[1], span[0], span[0] and span[1]]) if ok]  # a term only if the holes span it
    A = np.zeros((3 * n, 3 + len(use))); yv = np.log(L).T.ravel()
    for c in range(3):
        A[c * n:(c + 1) * n, c] = 1; A[c * n:(c + 1) * n, 3:] = T[:, use]
    sol = np.linalg.lstsq(A, yv, rcond=None)[0]; field = [0.0] * 4
    for j, v in zip(use, sol[3:]):
        field[j] = float(v)
    cal = dict(light_centre=np.exp(sol[:3]).tolist(), field=field, holes=n, fit_rms_log=float(np.sqrt(np.mean((A @ sol - yv) ** 2))))
    Tf = small / (np.asarray(cal["light_centre"])[None, None, :] * light_field(cal, small.shape)[..., None])
    b = rebate_T(Tf); cal["base_T"] = None if b is None else b.tolist(); return cal


def rebate_T(T):
    """Base + fog from the rebate: the film in a ring around the sprocket holes (never exposed in the camera). Median, so edge
    printing and dust do not count; the ring starts past the holes' blurred edges."""
    H, W = T.shape[:2]; m = max(3, int(max(H, W) * 0.012)); hole = (T[..., 1] >= 0.6).astype(np.uint8)
    inner = cv2.dilate(hole, np.ones((2 * m + 1, 2 * m + 1), np.uint8)); outer = cv2.dilate(hole, np.ones((6 * m + 1, 6 * m + 1), np.uint8))
    ring = (outer > 0) & (inner == 0) & np.isfinite(T).all(-1)
    return np.median(T[ring], 0) if ring.sum() > 100 else None


def base_T(T):
    """Base + fog: the clearest film (rebate, unexposed areas). Pixels brighter than film (holes, edges beyond the film) are excluded."""
    s = np.log10(np.clip(T, 1e-6, None)).sum(-1); m = max(3, int(max(T.shape[:2]) * 0.012))
    near = cv2.dilate((T[..., 1] >= 0.6).astype(np.uint8), np.ones((2 * m + 1, 2 * m + 1), np.uint8)) > 0  # holes and their blurred edges
    film = np.isfinite(s) & ~near
    b = None
    for _ in range(2):
        if film.mean() < 0.2:
            return None  # no film here, or the light is wrong
        v = s[film]; t = np.percentile(v, 99.7); b = np.median(T[film & (s >= t)], 0)
        film = film & (T[..., 1] < 1.4 * b[1])
    return b


def _roll_file(folder):
    return ROLL_DIR / (hashlib.sha1(str(Path(folder).resolve()).lower().encode()).hexdigest()[:16] + ".json")


def roll_calibration(path, status=lambda **k: None):
    """The roll's calibration for this file's folder: from memory, the cache file, or measured on the folder's frames with holes."""
    folder = Path(path).resolve().parent; key = str(folder).lower(); info = exif_info(path); setting = [info["iso"], info["exposure_s"]]
    cal = _ROLLS.get(key)
    if cal is None and _roll_file(folder).exists():
        cal = json.loads(_roll_file(folder).read_text())
    if cal is not None and cal.get("setting") == setting:
        _ROLLS[key] = cal; return cal
    status(engine="input", message="Calibrating the roll from frames with sprocket holes")
    cals = []
    for f in sorted(p for p in folder.iterdir() if p.suffix.lower() == Path(path).suffix.lower()):
        i = exif_info(f)
        if [i["iso"], i["exposure_s"]] != setting:
            continue
        small, _ = _small(read_raw(f)[0]); holes = find_holes(small)
        if holes:
            c = calibrate(small, holes); c["frame"] = f.name
            if c["base_T"] is not None and c["fit_rms_log"] < 0.05:
                cals.append(c)
        if len(cals) >= 5:
            break
    if not cals:
        return None
    med = lambda k: np.median([c[k] for c in cals], 0).tolist()
    cal = dict(light_centre=med("light_centre"), base_T=med("base_T"), frames=[c["frame"] for c in cals], setting=setting,
               spread_base_T=np.std([c["base_T"] for c in cals], 0).tolist(), when=time.strftime("%Y-%m-%d %H:%M:%S"))
    ROLL_DIR.mkdir(parents=True, exist_ok=True); _roll_file(folder).write_text(json.dumps(cal, indent=1)); _ROLLS[key] = cal
    return cal


FIELD_MIN_FRAMES = 8   # the roll's light field from frames without holes needs at least this many (assumption)


def roll_field(path, status=lambda **k: None):
    """The light field of the roll's frames without sprocket holes, in scan.light_field's terms (natural log, 0 at the centre).
    A side-lit diffuser is uneven (the test roll: one side 0.1-0.15 log brighter); with no holes in the frame there is nothing
    clear to read it from, but the light stays put while the pictures change, so the median over the frames of the scan's log
    signal at each position is the light's own shape (its lopsided part: see below) (scene content averages out; the two halves of the test roll agree within
    0.035 log, the field spans 0.2). Neutral (one shape for R, G, B: the colour across the frame varied 0.015 log at most).
    Cached with the roll calibration. `assumption`: scenes average out over the roll."""
    folder = Path(path).resolve().parent; cal = roll_calibration(path, status)
    if cal is None:
        return None
    if cal.get("field_noholes_v") == 2:
        return cal["field_noholes"]
    status(engine="input", message="Measuring the light's evenness over the roll"); setting = cal["setting"]; logs = []; skip = light_frame_names(folder)
    for f in sorted(p for p in folder.iterdir() if p.suffix.lower() == Path(path).suffix.lower() and p.name not in skip):
        i = exif_info(f)
        if [i["iso"], i["exposure_s"]] != setting:
            continue
        small, _ = _small(read_raw(f)[0], 400)
        if not find_holes(small):
            logs.append(np.log(np.maximum(small.mean(-1), 1e-6)))
    field = None
    if len(logs) >= FIELD_MIN_FRAMES and len({l.shape for l in logs}) == 1:
        med = np.median(np.stack(logs), 0); x, y = _xy(med.shape)
        A = np.stack([np.ones_like(x)] + _terms(x, y), -1).reshape(-1, 5); sol = np.linalg.lstsq(A, med.reshape(-1), rcond=None)[0]
        # only the lopsided part: the taking lens's vignetting is in every frame too, symmetric about the centre (x^2), and is
        # part of the picture; a side-lit diffuser is lopsided (x, y, xy). On the test roll x^2 was 0.19 and corrected it left a
        # bright veil at the frame edges.
        k = [float(v) for v in sol[1:]]; field = dict(field=[k[0], k[1], 0.0, k[3]], frames=len(logs), symmetric_dropped=k[2])
    cal["field_noholes"] = field; cal["field_noholes_v"] = 2; _roll_file(folder).write_text(json.dumps(cal, indent=1)); _ROLLS[str(folder).lower()] = cal
    return field


# ---- light frames: raw photos of the bare light source (no film) shot with the roll (user practice from 2026-11-22, Roll 0384).
# They are a flat field: the light's colour, its level and its unevenness (lens fall-off included) at every sensor position,
# measured, so frames without sprocket holes need no model of the light. On Roll 0384 two light frames agreed within 0.01 log;
# the light was uneven by up to +0.25 log in two corners (not a low-order polynomial) and neutral within 0.01 log.
LIGHT_HP = 0.012       # log10: high-pass std of a bare-light frame at 400 px is below this (Roll 0384 light frames 0.003-0.005; assumption)
LIGHT_HUE = 0.02       # log10: and its colour is the same everywhere (std of log B/G and R/G below this; assumption)
LIGHT_AGREE = 0.03     # log10: light frames of one group agree in shape and level per second within this (assumption)
FLAT_SIGMA = 0.02      # flat smoothed by a Gaussian of this share of the long side: the bare diffuser's dust specks go (they are
                       # not on the film frames: measured on Roll 0384, -0.004 against -0.033 log in the flat), its shape stays
FLAT_SIDE = 192        # stored flat grid, long side
BASE_RANK = 80         # roll base + fog: the frame at this percentile of the frames' clearest film (an outlier frame, e.g. a
                       # light leak at the roll's end, does not set it; assumption)


def _is_light(small):
    """small: camera RGB at about 400 px. True when the frame holds no picture: no structure, one colour."""
    L = np.log10(np.maximum(small, 1e-6)); H, W = L.shape[:2]; c = (slice(H // 6, -H // 6), slice(W // 6, -W // 6))  # inner part: a holder edge may show at the border
    g = L[..., 1]; hp = g - cv2.GaussianBlur(g, (0, 0), max(H, W) * 0.04)
    return bool(hp[c].std() < LIGHT_HP and (L[..., 0] - g)[c].std() < LIGHT_HUE and (L[..., 2] - g)[c].std() < LIGHT_HUE)


def roll_light(path, status=lambda **k: None):
    """The roll's light frames, if any: dict(frames, level_per_s (RGB at the sensor centre per second of exposure), flat (grid,
    1 at the centre), film_frames, base_T) or None. Measured once per folder and cached with the roll calibration."""
    folder = Path(path).resolve().parent; f_cache = _roll_file(folder).with_name(_roll_file(folder).stem + "_light.json")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() == Path(path).suffix.lower())
    if f_cache.exists():
        c = json.loads(f_cache.read_text())
        if c.get("version") == 2 and c.get("files") == len(files):
            return c.get("light")
    status(engine="input", message="Looking for frames of the bare light"); lights, films = [], []
    for f in files:
        rgb = read_raw(f)[0]; small, _ = _small(rgb, 400); t = exif_info(f)["exposure_s"]
        (lights if _is_light(small) else films).append((f, small, t))
    light = None
    if lights:
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), max(a.shape) * FLAT_SIGMA)[a.shape[0] // 6:-a.shape[0] // 6, a.shape[1] // 6:-a.shape[1] // 6]
        shp = [blur(np.log(np.maximum(s.mean(-1), 1e-6))) for _, s, _ in lights]; lvl = [np.log10(s[s.shape[0] // 2 - 10:s.shape[0] // 2 + 10, s.shape[1] // 2 - 10:s.shape[1] // 2 + 10].mean((0, 1)) / t) for _, s, t in lights]
        n = len(lights); ok = [[max(np.percentile(np.abs((shp[i] - shp[i].mean()) - (shp[j] - shp[j].mean())) / np.log(10), 99), np.abs(lvl[i] - lvl[j]).max()) < LIGHT_AGREE for j in range(n)] for i in range(n)]
        mid = np.median([int("".join(ch for ch in f.stem if ch.isdigit()) or 0) for f, _, _ in films]) if films else 0
        num = lambda i: int("".join(ch for ch in lights[i][0].stem if ch.isdigit()) or 0)
        best = max(range(n), key=lambda i: (sum(ok[i]), -abs(num(i) - mid)))  # the largest agreeing group, nearest the film frames
        grp = [i for i in range(n) if ok[best][i]]; status(engine="input", message=f"Measuring the light from {len(grp)} light frame(s)")
        acc = None; ts = []
        for i in grp:
            rgb = read_raw(lights[i][0])[0]; acc = rgb / lights[i][2] if acc is None else acc + rgb / lights[i][2]; ts.append(lights[i][2])
        acc /= len(grp); H, W = acc.shape[:2]; k = FLAT_SIDE / max(H, W); sm = cv2.resize(acc, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), FLAT_SIGMA * FLAT_SIDE, borderType=cv2.BORDER_REFLECT); h, w = sm.shape[:2]
        centre = sm[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3].mean((0, 1)); flat = sm.mean(-1) / centre.mean()
        light = dict(frames=[lights[i][0].name for i in grp], others=[l[0].name for i, l in enumerate(lights) if i not in grp], exposure_s=ts,
                     level_per_s=centre.tolist(), flat=np.round(flat, 5).tolist(), film_frames=len(films),
                     colour_spread_log=round(float(np.abs(np.log10(sm / sm.mean(-1, keepdims=True) / (centre / centre.mean()))).max()), 4),
                     source="measured: light frames (bare light source, no film) of the roll; flat smoothed, neutral (assumption)")
        ks = [flat_strength(s, light["flat"]) for _, s, _ in films]  # how strongly the lobes show on the film frames
        light["flat_strength"] = round(float(np.median(ks)), 3) if ks else 1.0; light["flat_strength_frames"] = {f.name: round(k, 2) for (f, _, _), k in zip(films, ks)}
        light["flat_strength_source"] = "median over the roll's frames of a per-frame fit (assumption: the same on every frame; a single frame's fit is swamped by its picture)"
        bases = []
        for f, s, t in films:  # base + fog: the clearest film of each frame, relative to the light behind it
            b = base_T(s / (np.asarray(light["level_per_s"], np.float32) * np.float32(t) * light_field(dict(flat=light["flat"]), s.shape)[..., None]))
            if b is not None and np.all(np.asarray(b) < 1.2):
                bases.append(np.asarray(b, np.float64))
        if bases:
            sc = [float(np.log10(b).sum()) for b in bases]; light["base_T"] = bases[int(np.argsort(sc)[min(len(sc) - 1, int(len(sc) * BASE_RANK / 100))])].tolist()
            light["base_spread_log"] = np.round(np.std(np.log10(bases), 0), 4).tolist(); light["base_source"] = f"clearest film over {len(bases)} frames, {BASE_RANK}th percentile frame (assumption: the roll's deepest shadows reach base + fog)"
        else:
            light = None
    ROLL_DIR.mkdir(parents=True, exist_ok=True); f_cache.write_text(json.dumps(dict(version=2, files=len(files), light=light, light_names=[l[0].name for l in lights])))
    return light


def light_frame_names(folder):
    """Names of the folder's bare-light frames (after roll_light measured them), to leave out of roll statistics."""
    f = _roll_file(folder).with_name(_roll_file(folder).stem + "_light.json")
    return set(json.loads(f.read_text()).get("light_names", [])) if f.exists() else set()


FLAT_FIT_SIDE = 300     # light-fix strength fitted on the frame at this long side (px; assumption)
FLAT_FIT_HP = 25 / 300  # both the frame and the flat high-passed at this share of the long side: the flat's edge lobes stay, broad
                        # scene trends go (assumption)
FLAT_FIT_MIN = 0.01     # log10: only where the high-passed flat deviates by more than this (the lobes; assumption)
FLAT_FIT_MAX = 1.25     # fitted strength clipped to [0, this] (assumption). Measured on Roll 0384: per-frame fits spread 0 to 1.3,
                        # repeat scans of one frame within about 0.3, roll median 0.55 (the light frames are shot without film)


def flat_strength(rgb, flat):
    """How strongly the roll's measured flat shows on this frame: least squares of the frame's high-passed log light against the
    high-passed log flat, over the flat's lobes. 1 = as on the light frames, 0 = not at all."""
    small, _ = _small(rgb, FLAT_FIT_SIDE); g = np.log10(np.maximum(small, 1e-6)).mean(-1).astype(np.float32); ok = small.min(-1) > 1e-5
    f = np.log10(np.maximum(cv2.resize(np.asarray(flat, np.float32), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA), 1e-6))
    sig = FLAT_FIT_HP * max(g.shape); hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), sig)
    F = hp(f); G = hp(np.where(ok, g, np.median(g[ok]) if ok.any() else 0).astype(np.float32)); w = ok & (np.abs(F) > FLAT_FIT_MIN)
    if w.sum() < 50:
        return 0.0
    return float(np.clip((G[w] * F[w]).sum() / (F[w] ** 2).sum(), 0.0, FLAT_FIT_MAX))


# ---- base frame: one raw of the roll's own blank film (unexposed, developed) in the same holder (user practice from Roll 551).
# It is the best reference there is: the light, its unevenness AND the orange mask at every position, through film as the pictures
# are. Roll 551: the light's two bright lobes are about half as strong through film as on the bare-light frames, and they move
# with the film holder (up to 60 of 800 px between shots), not with the camera. Shifted by the holder's edge, this one frame
# predicts the clear film edge of the roll's other 40 frames within 0.003-0.008 log (0.016 in the last 10 % at the lobes).
BASE_HP = 0.012         # log10: a blank frame has no structure: high-pass std between the hole rows below this (assumption)
BASE_AGREE = 0.06       # log10: and it is as clear as the rebate beside its own holes (assumption)
BASE_SIDE = 800         # stored grid, long side
BASE_TRIM = 0.03        # log10: a frame's own rebate may move its base by at most this (shutter, lamp drift; assumption)


def holder_left(small):
    """First column (px) of film past the opaque holder at the left, or 0 when the holder is not in view."""
    H = small.shape[0]; m = np.median(small[H * 3 // 8:H * 5 // 8, :, 1], 0); i = np.where(m > 0.03 * np.percentile(m, 90))[0]
    return int(i[0]) if len(i) else 0


def _hole_mask(small, grow):
    g = small[..., 1]; top = float(np.percentile(g, 99.5)); r = 2 * int(round(grow * max(g.shape))) + 1
    return cv2.dilate((g > 0.4 * top).astype(np.uint8), np.ones((r, r), np.uint8)) > 0


def _is_base(small):
    """small: camera RGB at about 400 px. True for a frame of blank film: sprocket holes, no picture, clear as its rebate."""
    if not find_holes(small):
        return False
    L = np.log10(np.maximum(small, 1e-6)); H, W = L.shape[:2]; c = (slice(H // 4, -H // 4), slice(W // 4, -W // 4)); g = L[..., 1]
    if (g - cv2.GaussianBlur(g, (0, 0), W * 0.04))[c].std() > BASE_HP:
        return False
    ring = _hole_mask(small, 0.02) & ~_hole_mask(small, 0.008); ring[:, :W // 4] = ring[:, -W // 4:] = False
    return bool(ring.sum() > 50 and np.abs(np.median(L[ring], 0) - np.median(L[c].reshape(-1, 3), 0)).max() < BASE_AGREE)


def _base_file(folder):
    return _roll_file(folder).with_name(_roll_file(folder).stem + "_base.npz")


_BASES = {}


def roll_base(path, status=lambda **k: None):
    """The roll's base frame, if any: dict(name, logB (h, w2, 3) log10 raw of blank film on the light with the holder's left edge at
    column x0, wider than the sensor, t exposure, light (RGB of the bare light at the centre)) or None. Cached per folder."""
    folder = Path(path).resolve().parent; fc = _base_file(folder); files = sorted(p for p in folder.iterdir() if p.suffix.lower() == Path(path).suffix.lower())
    key = str(folder).lower()
    if key not in _BASES and fc.exists():
        z = np.load(fc, allow_pickle=False); _BASES[key] = dict(n=int(z["n"]), v=int(z["v"]), name=str(z["name"]), logB=z["logB"], x0=int(z["x0"]), t=float(z["t"]), light=z["light"], lobe=float(z["lobe"]))
    b = _BASES.get(key)
    if b is not None and b["n"] == len(files) and b["v"] == 1:
        return b if b["name"] else None
    status(engine="input", message="Looking for a frame of blank film"); lt = roll_light(path, status); skip = light_frame_names(folder); best = None
    for f in files:
        if f.name in skip:
            continue
        full = read_raw(f)[0]
        if _is_base(_small(full, 400)[0]):
            small = _small(full, BASE_SIDE)[0]; g = float(np.median(small[small.shape[0] // 3:-small.shape[0] // 3, small.shape[1] // 3:-small.shape[1] // 3, 1]))
            if best is None or g / exif_info(f)["exposure_s"] > best[2]:
                best = (f, small, g / exif_info(f)["exposure_s"])
    r = dict(n=len(files), v=1, name="", logB=np.zeros((1, 1, 3), np.float32), x0=0, t=1.0, light=np.ones(3), lobe=0.0)
    if best:
        f, small, _ = best; H, W = small.shape[:2]; x0 = holder_left(small); a = np.log10(np.maximum(small, 1e-6)); ok = ~_hole_mask(small, 0.012); ok[:, :x0 + 6] = False; w = ok.astype(np.float32)

        def blur(v, w, s):
            d = cv2.GaussianBlur(w, (0, 0), s); return np.stack([cv2.GaussianBlur(v[..., c].astype(np.float32) * w, (0, 0), s) / np.maximum(d, 1e-6) for c in range(3)], -1), d
        fine, d1 = blur(a, w, 5.0); wide, _ = blur(a, w, 25.0); m = np.clip(d1 * 4, 0, 1)[..., None]; B = m * fine + (1 - m) * wide  # under the holes: filled from around them
        pad = W // 5; out = np.pad(B, ((0, 0), (0, pad), (0, 0)), mode="edge"); lobe = 0.0
        if lt:  # past the base frame's right border: the bare light's shape at the strength it shows through film, joined at the seam
            ls = _small(read_raw(folder / lt["frames"][0])[0], BASE_SIDE)[0]; sh = x0 - holder_left(ls); E = cv2.GaussianBlur(np.log10(np.maximum(ls, 1e-6)).mean(-1).astype(np.float32), (0, 0), 3.0)
            E = cv2.warpAffine(E, np.float32([[1, 0, sh], [0, 1, 0]]), (W + pad, H), borderMode=cv2.BORDER_REPLICATE)
            reg = (slice(H // 6, -H // 6), slice(int(W * 0.6), W - 2)); X = E[reg] - E[reg].mean(); Y = B.mean(-1)[reg]; lobe = float(np.clip((X * (Y - Y.mean())).sum() / (X ** 2).sum(), 0, 1))
            edge = int(np.argmax(E[H // 4:-H // 4].min(0)[W // 2:] < E[reg].mean() - 0.3)) + W // 2  # the light frame's own holder edge
            E = E[:, np.minimum(np.arange(W + pad), edge - 6 if edge > W // 2 else W + pad - 1)]
            seam = B[:, W - 6:W - 2].mean(1, keepdims=True); out[:, W - 2:] = seam + lobe * (E[:, W - 2:, None] - E[:, W - 6:W - 2].mean(1)[:, None, None])
        holes = find_holes(small); light = np.median([h[0] for h in holes if abs(h[1]) < 0.5] or [h[0] for h in holes], 0)
        r.update(name=f.name, logB=out.astype(np.float32), x0=x0, t=float(exif_info(f)["exposure_s"]), light=np.asarray(light, np.float64), lobe=lobe)
    ROLL_DIR.mkdir(parents=True, exist_ok=True); np.savez(fc, **r); _BASES[key] = r
    return r if r["name"] else None


def film_skew(holes):
    """Tilt (degrees) of the film on the sensor from its rows of sprocket holes, or 0 (fewer than 3 holes in a row). holes: find_holes
    positions with the picture's width/height ratio applied by the caller."""
    an = []
    for sg in (-1, 1):
        p = np.array([(x, y) for _, x, y in holes if y * sg > 0])
        if len(p) >= 3 and np.ptp(p[:, 0]) > 0.5:
            an.append((np.degrees(np.arctan(np.polyfit(p[:, 0], p[:, 1], 1)[0])), len(p)))
    return float(np.average([a for a, _ in an], weights=[n for _, n in an])) if an else 0.0


def _from_base(path, rgb, b):
    """Calibration of a frame from the roll's base frame: shifted to this frame's holder edge, scaled by shutter time, trimmed on the
    frame's own rebate."""
    small = _small(rgb, BASE_SIDE)[0]; H, W = small.shape[:2]; t = exif_info(path)["exposure_s"]; left = holder_left(small); sh = left - b["x0"] if left and b["x0"] else 0
    B = cv2.warpAffine(b["logB"], np.float32([[1, 0, sh], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REPLICATE) + np.float32(np.log10(t / b["t"]))
    ring = _hole_mask(small, 0.022) & ~_hole_mask(small, 0.008); ring[:, :left + 12] = False; trim = np.zeros(3)
    if ring.sum() > 200:
        trim = np.median((np.log10(np.maximum(small, 1e-6)) - B)[ring], 0)
        trim = trim if np.abs(trim).max() < BASE_TRIM else np.zeros(3)
    B = 10.0 ** (B + trim.astype(np.float32)); c = B[H // 2 - 4:H // 2 + 5, W // 2 - 4:W // 2 + 5].mean((0, 1)).astype(np.float64); light = b["light"] * t / b["t"]
    holes = [(v, x * W / H, y) for v, x, y in find_holes(small)]
    return dict(light_centre=light.tolist(), base_T=(c / light).tolist(), flat=B / c.astype(np.float32), field=[0.0] * 4, base_measured=True, skew=round(film_skew(holes), 3),
                holder_shift=sh / W, rebate_trim_log=np.round(trim, 4).tolist(), source=f"measured: the roll's blank film frame {b['name']} (light, unevenness and mask in one), moved with the film holder, trimmed on this frame's rebate")


def frame_calibration(path, rgb, status=lambda **k: None, light_fix=False):
    """Calibration for this frame: its own sprocket holes, else the roll's light frames (measured flat), else the roll's holes,
    else (no holes anywhere) the frame's own clearest film.
    light_fix: "auto" (default in the app): with light frames, their measured flat at the roll's fitted strength; "on": rolls with
    light frames get the full flat, rolls with holes the median light field of the frames without holes; "off": no correction."""
    rb = roll_base(path, status) if light_fix in (True, "on", "auto") else None
    if rb:
        return _from_base(path, rgb, rb)
    small, _ = _small(rgb); holes = find_holes(small); roll = None
    lt = roll_light(path, status); lt = lt if lt and lt.get("base_T") else None
    if holes:
        c = calibrate(small, holes)
        # the light frames are the ground truth when the roll has them: the roll's own hole calibration may be built from the
        # same false holes (Roll 0384: bright picture read as holes, 3-9x too dim, agreeing with each other)
        ref = (np.asarray(lt["level_per_s"]) * exif_info(path)["exposure_s"]) if lt else None
        if ref is None:
            roll = roll_calibration(path, status); ref = None if roll is None else np.asarray(roll["light_centre"])
        if ref is None or np.abs(np.log10(np.asarray(c["light_centre"]) / ref)).max() < LIGHT_TOL:
            c["source"] = "this frame's sprocket holes and rebate"; return c
        # the "holes" are bright picture, not the light (seen on the test roll: 7x too dim, the film's colour): use the roll's
    if lt:
        t = exif_info(path)["exposure_s"]; k = 1.0 if light_fix in (True, "on") else lt.get("flat_strength", 1.0) if light_fix == "auto" else 0.0
        flat = (np.asarray(lt["flat"], np.float64) ** k).round(5).tolist() if k > 0 else None
        return dict(light_centre=(np.asarray(lt["level_per_s"]) * t).tolist(), flat=flat, flat_strength=round(k, 3), field=[0.0] * 4, base_T=lt["base_T"],
                    source=f"roll light frames ({', '.join(lt['frames'])}), scaled by shutter time {t:g} s (assumption: shutter times exact), "
                           + (f"measured flat at strength {k:.2f}" + (" (roll median fit)" if light_fix == "auto" else "") if k > 0 else "flat field (light fix off or not seen)") + f"; base: {lt['base_source']}")
    roll = roll or roll_calibration(path, status)
    if roll:
        fld = roll_field(path, status) if light_fix in (True, "on") else None
        if fld:
            return dict(roll, field=fld["field"], source="roll calibration (" + ", ".join(roll["frames"]) + f"), light field from the median of {fld['frames']} frames without holes")
        return dict(roll, field=[0.0] * 4, source="roll calibration (" + ", ".join(roll["frames"]) + "), flat light field")
    L0 = np.percentile(small.reshape(-1, 3), 99.95, 0)  # no light reference: base found relative to the frame's clearest film
    return dict(light_centre=L0.tolist(), field=[0.0] * 4, base_T=base_T(small / L0).tolist(), source="this frame's clearest film (no sprocket holes on the roll): assumption")


def scan_density(rgb, cal):
    """D_cam: camera-channel density above base + fog, per pixel. Same shape as rgb."""
    B = np.asarray(cal["light_centre"], np.float32) * np.asarray(cal["base_T"], np.float32)
    fall = light_field(cal, rgb.shape); fall = fall[..., None] if fall.ndim == 2 else fall  # a base frame's flat has its own colour shape
    return -np.log10(np.maximum(rgb, 1e-6) / (B * fall)).astype(np.float32)
