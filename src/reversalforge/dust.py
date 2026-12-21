"""ReversalForge dust and scratch removal, automatic, on the scan densities (before inversion, where dust is simplest to see).

Dust and hair on the film block light: small specks of extra density, nearly equal in the three camera channels (they are grey,
the dyes are not). Scratches through the emulsion are the opposite: thin lines with less density. Detection is classical
(morphological top-hat against the film's own grain level); repair fills each speck from its surroundings (normalised convolution: the mean of the clean pixels nearby)
and gives it back grain of the local strength, so the fill does not show as a smooth patch. Only pixels in the mask change; the
mask is returned (and written with the export), as for every repair step in ColorForge.

Thresholds and sizes are `assumption` (set on the Reflex Lab Pro 100 test roll, 2026-11-17)."""
import cv2
import numpy as np

K_SIGMA = 7.0        # a speck must stand this many grain sigmas above its surroundings
MIN_STEP = 0.05      # and at least this much density (log10)
MAX_AREA = 4e-4      # largest speck, fraction of the frame (hair and short scratches are elongated, still small in area)
DUST_DIR = (0.317, 0.314, 0.369)  # dust: shares of its density step in the camera's R, G, B (nearly grey; a little more blue: small
DUST_TOL = 0.04      # particles scatter blue more). Measured on clean sky specks of the test roll (NEX-5R); a speck's shares must
                     # lie within DUST_TOL of these. Bright picture detail on the negative is less red (0.26, 0.38, 0.37). `assumption`
K_TEXTURE = 4.0      # and stand this many times above the local texture of the picture around it (edges, detail are not dust)
K_PEAK = 8.0         # and its peak must stand this many times above the local mean top-hat (grain level around it)
K_GROW = 5.0         # a speck grows over joined pixels above this many times the local level
STRAIGHT = 0.04     # a component whose minor/major spread is below this is a straight line: a picture edge, not dust or hair
OFF_FILM = (-0.15, 3.0)  # density outside this: holes and light past the film edge, or the opaque holder (never repaired)
HAIR_K, HAIR_LEN, HAIR_ASPECT, HAIR_RG = 0.6, 24, 4.0, 0.07  # hair pass: threshold share, length (px, full size), length^2/area,
                     # |R - G| share. Thin hairs are faint and bluer than specks (finer features scatter blue more), but R ~ G stays
FLAT_TEX = 2.0       # flat pass: where the busiest texture nearby stays under this many grain sigmas (sky, walls, skin), a print
FLAT_K_SIGMA, FLAT_MIN_STEP, FLAT_TOL, FLAT_K_PEAK = 4.0, 0.025, 0.08, 5.0  # stretches a 0.03 density speck into a white dot, and
                     # grain cannot pass for dust: lower thresholds there, looser grey test (small specks' shares are noisy), lines kept
LINE_ON = 0.3        # a straight piece is a picture line when the ridge past its ends stays above this share of its peak
FLAT_LINE = 80       # in flat areas a straight line counts as a hair only up to this length (px, full size): window bars, poles are longer
CLUSTER_R, CLUSTER_N = 48, 3  # specks with this many kept neighbours within CLUSTER_R px (full size) are texture (gravel, foliage
                     # glints), not dust, which is sparse (the test roll: one speck per ~6000 px of sky) `assumption`
SCRATCH_ASPECT, SCRATCH_LEN = 5.0, 40  # clear specks count only as long thin lines (emulsion scratches); short ones are picture detail


def _grain_sigma(D):
    hp = D - cv2.GaussianBlur(D, (0, 0), 2.0); return 1.4826 * np.median(np.abs(hp - np.median(hp)), axis=(0, 1))


def _label_max(v, ll, order, starts, n):
    """Per-label maximum of v (H, W) over labels 1..n-1, from the labelled pixels only (the same as ndimage.maximum, without
    sorting the whole picture). ll: labels of the labelled pixels; order sorts them; starts: first index of each label."""
    out = np.zeros(n, v.dtype)
    out[1:] = np.maximum.reduceat(v[ll[0], ll[1]][order], starts)
    return out


PASSES = ("dust", "hair", "scratch", "flat")


def detect(D, film_mask=None, scale=1.0, passes=PASSES):
    """D: scan densities (H, W, 3). Returns uint8 mask (1 = repaired) and a short report."""
    H, W = D.shape[:2]; r = max(3, int(round(7 * scale))); ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    sig = _grain_sigma(D); thr = np.maximum(K_SIGMA * sig, MIN_STEP).astype(np.float32)
    up = np.stack([D[..., c] - cv2.morphologyEx(D[..., c], cv2.MORPH_OPEN, ker) for c in range(3)], -1)    # dense specks: dust, hair
    dn = np.stack([cv2.morphologyEx(D[..., c], cv2.MORPH_CLOSE, ker) - D[..., c] for c in range(3)], -1)  # clear specks: emulsion scratches
    on_film = ((cv2.blur(D.min(-1), (31, 31)) > OFF_FILM[0]) & (cv2.blur(D.max(-1), (31, 31)) < OFF_FILM[1])).astype(np.uint8)
    on_film = cv2.erode(on_film, np.ones((6 * r + 1, 6 * r + 1), np.uint8))
    if film_mask is not None:
        on_film &= film_mask
    mask = np.zeros((H, W), np.uint8); kept = dict(dust=0, hair=0, scratch=0, flat=0); w = (0, 0); sg = 4.0 * scale
    for name, s in ((n_, dict(dust=up, hair=up, scratch=dn, flat=up)[n_]) for n_ in passes):
        base = D - s  # the picture without specks
        tex = np.stack([np.sqrt(np.maximum(cv2.GaussianBlur(base[..., c] ** 2, w, sg) - cv2.GaussianBlur(base[..., c], w, sg) ** 2, 0)) for c in range(3)], -1)
        big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * r + 1, 6 * r + 1))
        tex = np.stack([cv2.dilate(tex[..., c], big) for c in range(3)], -1)  # the busiest texture near the pixel: specks next to edges and detail are left alone
        t = thr * HAIR_K if name == "hair" else (np.maximum(FLAT_K_SIGMA * sig, FLAT_MIN_STEP).astype(np.float32) if name == "flat" else thr)
        cand = (((s > t) & (s > K_TEXTURE * tex)).sum(-1) >= 2).astype(np.uint8)
        cand &= on_film
        flat = (tex.max(-1) < FLAT_TEX * float(sig.max())).astype(np.uint8)
        if name == "flat":
            cand &= flat
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        if n <= 1:
            continue
        area = st[1:, 4]; idx = np.arange(1, n)
        lvl = cv2.blur(s.min(-1), (16 * r + 1, 16 * r + 1)); lvl = np.maximum(lvl, 0.5 * float(np.median(lvl)))  # local grain level: grain grows with density
        yy, xx = np.nonzero(lab); ll = lab[yy, xx]; cnt = np.maximum(np.bincount(ll, minlength=n), 1)
        order = np.argsort(ll, kind="stable"); starts = np.concatenate([[0], np.cumsum(cnt[1:])[:-1]])  # every label 1..n-1 has pixels
        peak = np.stack([_label_max(s[..., c], (yy, xx), order, starts, n) for c in range(3)], -1)
        my, mx = np.bincount(ll, yy, n) / cnt, np.bincount(ll, xx, n) / cnt
        syy = np.bincount(ll, yy * yy, n) / cnt - my ** 2; sxx = np.bincount(ll, xx * xx, n) / cnt - mx ** 2; sxy = np.bincount(ll, xx * yy, n) / cnt - mx * my
        tr, det = syy + sxx, syy * sxx - sxy ** 2; dsc = np.sqrt(np.maximum(tr * tr / 4 - det, 0)); l1, l2 = tr / 2 + dsc, np.maximum(tr / 2 - dsc, 0)
        straight = (l2 / np.maximum(l1, 1e-9) < STRAIGHT) & (l1 > 9)  # longer than ~10 px and thin and straight
        wt = np.maximum(s.sum(-1), 0).ravel() ** 2  # the speck's core counts most (its rim mixes with the picture)
        sums = np.stack([np.bincount(lab.ravel(), wt * s[..., c].ravel(), minlength=n)[1:] for c in range(3)], -1)
        shares = sums / np.maximum(sums.sum(-1, keepdims=True), 1e-12); off = np.abs(shares - np.array(DUST_DIR)).max(-1)
        lv = lvl[np.clip(my.round().astype(int), 0, H - 1), np.clip(mx.round().astype(int), 0, W - 1)][1:]
        kp = FLAT_K_PEAK if name == "flat" else (HAIR_K if name == "hair" else 1.0) * K_PEAK
        ok = (area >= 3) & (area <= MAX_AREA * H * W) & (np.sort(peak[1:], -1)[:, 1] >= kp * lv)  # two channels at least
        L = np.maximum(st[1:, 2], st[1:, 3])
        if name == "dust":
            ok &= (off < DUST_TOL) & ~straight[1:]
        elif name == "flat":
            hairy = (np.abs(shares[:, 0] - shares[:, 1]) < HAIR_RG) & (shares[:, 2] >= shares[:, :2].max(-1) - 0.02)
            ok &= ((off < FLAT_TOL) | hairy) & (~straight[1:] | (L <= FLAT_LINE * scale))  # grey dust, or a hair's colour (R ~ G, more blue)
        elif name == "hair":
            fl = flat[np.clip(my.round().astype(int), 0, H - 1), np.clip(mx.round().astype(int), 0, W - 1)][1:] > 0  # in flat surroundings a straight line is no edge
            ok &= (~straight[1:] | (fl & (L <= FLAT_LINE * scale))) & (L >= HAIR_LEN * scale) & (L * L / np.maximum(area, 1) >= HAIR_ASPECT) & (np.abs(shares[:, 0] - shares[:, 1]) < HAIR_RG) & (shares[:, 2] >= shares[:, :2].max(-1) - 0.02)
        else:
            ok &= (L >= SCRATCH_LEN * scale) & (L * L / np.maximum(area, 1) >= SCRATCH_ASPECT)
        if name in ("flat", "hair") and ok.any():  # a straight piece whose ridge runs on past its ends is part of a picture line
            sm_ = s.mean(-1); pkm = _label_max(sm_, (yy, xx), order, starts, n)
            for i in idx[ok & straight[1:]]:
                if sxy[i] == 0 and sxx[i] == syy[i]:
                    continue
                v = np.array([sxy[i], l1[i] - sxx[i]]) if abs(sxy[i]) > 1e-9 else (np.array([1.0, 0.0]) if sxx[i] >= syy[i] else np.array([0.0, 1.0]))
                v = v / max(np.hypot(*v), 1e-9); Lm = np.sqrt(12 * l1[i]); t_ = np.arange(0.6 * Lm, 1.6 * Lm + 1)
                for sgn in (1, -1):
                    px = np.clip((mx[i] + sgn * t_ * v[0]).round().astype(int), 0, W - 1); py = np.clip((my[i] + sgn * t_ * v[1]).round().astype(int), 0, H - 1)
                    if (sm_[py, px] > LINE_ON * pkm[i]).mean() > 0.5:
                        ok[i - 1] = False; break
        if name == "flat" and ok.any():  # clusters are texture
            pts = np.zeros((H, W), np.float32); pts[np.clip(my[1:][ok].round().astype(int), 0, H - 1), np.clip(mx[1:][ok].round().astype(int), 0, W - 1)] = 1
            cr = max(3, int(CLUSTER_R * scale)); near = cv2.boxFilter(pts, -1, (2 * cr + 1, 2 * cr + 1), normalize=False)
            nb = near[np.clip(my[1:].round().astype(int), 0, H - 1), np.clip(mx[1:].round().astype(int), 0, W - 1)]
            ok &= nb < CLUSTER_N
        keep = np.zeros(n, np.uint8); keep[idx[ok]] = 1; core = keep[lab]; kept[name] = int(ok.sum())
        # hysteresis: weaker pixels joined to a kept speck belong to it (a hair's faint tail, a speck's soft rim)
        weak = ((((s > K_GROW * lvl[..., None]) & (s > MIN_STEP / 2)).sum(-1) >= 2) & (on_film > 0) & (cv2.dilate(core, big) > 0)) | (core > 0)  # up to 3r from the core: a hair's tail
        n2, lab2 = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
        hit = np.zeros(n2, np.uint8); hit[np.unique(lab2[core > 0])] = 1; hit[0] = 0
        if name != "scratch" and hit.any():  # grown pieces joined into a long straight line: a window bar or pole, not dust or hair
            yy, xx = np.nonzero(hit[lab2]); ll = lab2[yy, xx]; c2 = np.maximum(np.bincount(ll, minlength=n2), 1)
            m_y, m_x = np.bincount(ll, yy, n2) / c2, np.bincount(ll, xx, n2) / c2
            vy = np.bincount(ll, yy * yy, n2) / c2 - m_y ** 2; vx = np.bincount(ll, xx * xx, n2) / c2 - m_x ** 2; vxy = np.bincount(ll, xx * yy, n2) / c2 - m_x * m_y
            t2, d2 = vy + vx, vy * vx - vxy ** 2; q2 = np.sqrt(np.maximum(t2 * t2 / 4 - d2, 0)); a1, a2 = t2 / 2 + q2, np.maximum(t2 / 2 - q2, 0)
            long_line = (a2 / np.maximum(a1, 1e-9) < STRAIGHT) & (np.sqrt(12 * a1) > FLAT_LINE * scale)  # length of a uniform bar: sqrt(12 var)
            hit[long_line] = 0
        mask |= hit[lab2]
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    return mask, dict(specks=kept["dust"], flat_specks=kept["flat"], hairs=kept["hair"], scratches=kept["scratch"], pixels_pct=round(float(mask.mean() * 100), 4), grain_sigma=[round(float(x), 4) for x in sig],
                      method="morphological top-hat + hysteresis, normalised-convolution fill + matched grain (classical, assumption thresholds)")


def detect_fast(D, film_mask=None, passes=PASSES, sigma_report=True):
    """detect() on a half-size picture (4x faster), mask brought back to full size. Specks under ~2 px at full size are left.
    sigma_report: measure the full-size grain sigma for the report (a full-frame median; skip it when the report is not kept)."""
    H, W = D.shape[:2]
    if max(H, W) < 2000:
        return detect(D, film_mask, passes=passes)
    small = cv2.resize(D, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    fm = None if film_mask is None else cv2.resize(film_mask, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    m, rep = detect(small, fm, scale=0.5, passes=passes)
    m = cv2.dilate(cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
    rep["pixels_pct"] = round(float(m.mean() * 100), 4); rep["grain_sigma"] = [round(float(x), 4) for x in _grain_sigma(D)] if sigma_report else rep["grain_sigma"]; rep["detected_at"] = "half size"
    return m, rep


def repair(D, mask, seed=0):
    """Fill masked pixels from their surroundings and give them grain of the local strength. Pixels outside the mask are untouched."""
    if not mask.any():
        return D
    out = D.copy(); rng = np.random.default_rng(seed); ys, xs = np.nonzero(mask); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 24; y0, x0 = max(0, y0 - pad), max(0, x0 - pad); y1, x1 = min(D.shape[0], y1 + pad), min(D.shape[1], x1 + pad)
    sub = D[y0:y1, x0:x1]; m = mask[y0:y1, x0:x1]; sig = _grain_sigma(sub)
    noise = cv2.GaussianBlur(rng.standard_normal(sub.shape).astype(np.float32), (0, 0), 0.8); noise /= max(float(noise.std()), 1e-6)
    shared = noise[..., :1]  # film grain is largely common to the three layers seen through broad camera channels
    keep = (m == 0).astype(np.float32); fill = np.zeros_like(sub); have = np.zeros(m.shape, bool)
    for sg in (2.0, 4.0, 8.0, 16.0, 32.0):  # normalised convolution: mean of the unmasked pixels nearby, wider until every pixel has some
        wsum = cv2.GaussianBlur(keep, (0, 0), sg); new = (wsum > 0.05) & ~have
        for c in range(3):
            fill[..., c] = np.where(new, cv2.GaussianBlur(sub[..., c] * keep, (0, 0), sg) / np.maximum(wsum, 1e-6), fill[..., c])
        have |= new
        if have[m > 0].all():
            break
    for c in range(3):
        f = fill[..., c]
        g = 0.7 * shared[..., 0] + 0.71 * noise[..., c] * 0.7
        out[y0:y1, x0:x1, c] = np.where(m > 0, f + sig[c] * g / max(float(g.std()), 1e-6), sub[..., c])
    return out
