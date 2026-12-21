"""ReversalForge v2 picture tools: frame finding, orientation, physical um-scale
density-aware chroma cleaning, and um-scale neutral sharpening.

Spatial effects are parameterized in micrometres (um) on 35 mm film (36,000 um wide)
so results are identical across scan resolutions and output resolution = input resolution.
"""
import cv2
import numpy as np

BAND, STEP = 0.2, 0.04
OUTSIDE = (0.1, 2.5)
EDGE_STRIP, STRIP_OVER = 0.03, 0.3
MARGIN = 0.004

FILM_WIDTH_UM = 36000.0  # ISO 1007 35 mm full-frame width (standard)
R, K = 8, 3.0            # v1 defaults retained for backward compatibility
R_UM = 58.0              # guided-filter radius in um on 35 mm film (~8 px at 4950 px wide; assumption)
SHARPEN_UM = 8.8         # neutral USM sigma in um on 35 mm film (~1.2 px at 4900 px wide; assumption)


def px_per_um(shape, film_width_um=FILM_WIDTH_UM):
    """Physical scan resolution in pixels per micrometre on 35 mm film."""
    return max(shape[1], shape[0]) / float(film_width_um)


def frame_box(Dcam_small, shape):
    """Picture box (y0, y1, x0, x1) at full size `shape` from a small scan-density map."""
    m = cv2.GaussianBlur(np.clip(Dcam_small.mean(-1), -0.5, 3.0).astype(np.float32), (0, 0), 1.0)
    h, w = m.shape
    box = [0, h, 0, w]
    ok = lambda seg: seg.size > 0 and (float(np.median(seg)) < OUTSIDE[0] or float(np.median(seg)) > OUTSIDE[1])
    for ax, n in ((0, h), (1, w)):
        g = np.abs(np.median(np.gradient(m, axis=ax), axis=1 - ax))
        prof = np.median(m, axis=1 - ax)
        b = int(BAND * n)
        lo = [i for i in range(1, b) if g[i] > STEP and ok(prof[max(0, i - 8):i - 2])]
        hi = [i for i in range(n - b, n - 1) if g[i] > STEP and ok(prof[i + 3:i + 9])]
        box[2 * ax:2 * ax + 2] = [max(lo) + 2 if lo else 0, min(hi) - 1 if hi else n]
        e = max(1, int(EDGE_STRIP * n))
        inner = prof[e:n - e]
        top = float(inner.max()) + STRIP_OVER if inner.size else np.inf
        i = 0
        while i < e and prof[i] > top:
            i += 1
        j = n
        while j > n - e and prof[j - 1] > top:
            j -= 1
        box[2 * ax] = max(box[2 * ax], i + 1 if i else 0)
        box[2 * ax + 1] = min(box[2 * ax + 1], j - 1 if j < n else n)
    H, W = shape[:2]
    sy, sx = H / h, W / w
    my, mx = int(MARGIN * H), int(MARGIN * W)
    y0, y1, x0, x1 = int(box[0] * sy), int(round(box[1] * sy)), int(box[2] * sx), int(round(box[3] * sx))
    y0, y1 = (y0 + my if y0 else 0), (y1 - my if y1 < H else H)
    x0, x1 = (x0 + mx if x0 else 0), (x1 - mx if x1 < W else W)
    if (y1 - y0) < 0.5 * H or (x1 - x0) < 0.5 * W:
        return (0, H, 0, W)
    return (y0, y1, x0, x1)


PITCH, GAP, PIC_H, PIC_W = 4.75, 25.38, 24.0, 36.0
INSET_MM = 0.2


def film_box(D, shape, inset=INSET_MM):
    """Picture box (y0, y1, x0, x1) from sprocket holes (ISO 1007 35 mm geometry)."""
    m = cv2.GaussianBlur(np.clip(D.mean(-1), -1.5, 3.0).astype(np.float32), (0, 0), 1.0)
    h, w = m.shape
    n, _, st, cen = cv2.connectedComponentsWithStats((m < -0.4).astype(np.uint8))
    hs = [(st[i], cen[i]) for i in range(1, n) if 0.02 * w < st[i][2] < 0.09 * w and st[i][3] > 0.006 * w]
    rows = [sorted((c[0], s[1], s[1] + s[3]) for s, c in hs if (c[1] < h / 2) == top) for top in (True, False)]
    d = np.concatenate([np.diff([r[0] for r in q]) for q in rows if len(q) > 1] or [[]])
    d = d[(d > 0.08 * w) & (d < 0.16 * w)]
    if not len(d):
        return None
    mm = float(np.median(d)) / PITCH
    e0 = float(np.median([r[2] for r in rows[0]])) if rows[0] else None
    e1 = float(np.median([r[1] for r in rows[1]])) if rows[1] else None
    g = (GAP - PIC_H) / 2 * mm
    if e0 is not None and e1 is not None:
        if abs((e1 - e0) / mm - GAP) > 1.0:
            return None
        c = (e0 + e1) / 2
        y0, y1 = c - PIC_H / 2 * mm, c + PIC_H / 2 * mm
    elif e0 is not None:
        y0 = e0 + g
        y1 = y0 + PIC_H * mm
    else:
        y1 = e1 - g
        y0 = y1 - PIC_H * mm
    a, b = int(max(0, y0 + mm)), int(min(h, y1 - mm))
    band = m[a:b]
    hold = np.median(band, 0) > 1.9
    v = np.clip(np.where(hold[None], 0, band), 0, 0.5).mean(0)
    cs = np.concatenate([[0], np.cumsum(v)])
    s = max(3, int(0.35 * mm))
    avg = lambda i, j: (cs[np.clip(j, 0, w)] - cs[np.clip(i, 0, w)]) / s
    mid = w // 2
    hl, hr = np.where(hold[:mid])[0], np.where(hold[mid:])[0]
    lo = int(hl[-1]) + 2 if len(hl) else -w
    hi = mid + int(hr[0]) - 1 if len(hr) else 2 * w
    best = None
    for W_mm in (35.6, 35.8, 36.0, 36.2, 36.4):
        x = np.arange(-int(1.5 * mm), w)
        r = x + int(round(W_mm * mm))
        ok = r < w + 1.5 * mm
        x, r = x[ok], r[ok]
        if not len(x):
            continue
        sc = (
            np.minimum(avg(x + 1, x + 1 + s) - avg(x - 1 - s, x - 1), 0.12)
            + np.minimum(avg(r - 1 - s, r - 1) - avg(r + 1, r + 1 + s), 0.12)
            - 0.01 * abs(W_mm - PIC_W)
        )
        sc = sc - 0.05 * (np.maximum(lo - x, 0) + np.maximum(r - hi, 0))
        i = int(np.argmax(sc))
        if best is None or sc[i] > best[0]:
            best = (float(sc[i]), x[i], r[i])
    if best is None:
        return None
    H, W = shape[:2]
    k = W / w
    q = inset * mm
    box = (int(max(0, y0 + q) * k), int(min(h, y1 - q) * k), int(max(0, best[1] + q) * k), int(min(w, best[2] - q) * k))
    return box if box[1] - box[0] > 0.5 * H and box[3] - box[2] > 0.5 * W else None


def trim_edges(D, most=0.013, step=0.04):
    """Pixels to cut (top, bottom, left, right) for soft holder/gap lines left inside the box."""
    H, W = D.shape[:2]
    k = 900 / W
    m = cv2.resize(D.mean(-1).astype(np.float32), (900, max(8, int(round(H * k)))), interpolation=cv2.INTER_AREA)
    n = max(4, int(most * 900))
    out = []
    for e in (m, m[::-1], m.T, m.T[::-1]):
        e = e[:n + 8]
        v = np.median(e - e[n:n + 8].mean(0), 1)[:n]
        j = np.where(np.abs(np.diff(v)) > step)[0]
        out.append(int(np.ceil((j[-1] + 2) / k)) if len(j) and j[0] <= 3 else 0)
    return tuple(out)


def orient(a, mirror=False, turns=0, inverse=False):
    if a is None:
        return None
    if inverse:
        a = np.rot90(a, -turns)
        return a[:, ::-1] if mirror else a
    a = a[:, ::-1] if mirror else a
    return np.rot90(a, turns)


def _box(x, r):
    r = max(1, int(r))
    return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def chroma_clean(D, r=None, k=K, r_um=R_UM, density_aware=True):
    """Density-aware, um-scale guided chroma cleaning. Neutral part (grain, edges) untouched.

    In thin shadows (low D), separation amplifies noise disproportionately; `density_aware=True`
    smoothly increases local chroma shrinkage toward the local mean where D is low while
    preserving crisp colour detail in well-exposed midtones and highlights.
    """
    D = np.asarray(D, np.float32)
    rad = max(2, int(round(r_um * px_per_um(D.shape)))) if r is None else max(1, int(r))
    Y = D.mean(-1)
    sig_g = max(0.7, 0.12 * rad)
    I = cv2.GaussianBlur(Y, (0, 0), sig_g)
    n = 1.4826 * float(np.median(np.abs(Y - cv2.GaussianBlur(Y, (0, 0), max(1.0, 0.25 * rad)))))
    eps = np.float32(max(k * n, 1e-4) ** 2)
    mI = _box(I, rad)
    vI = np.maximum(_box(I * I, rad) - mI * mI, 0.0)
    out = np.empty_like(D)

    if density_aware:
        # Stronger smoothing in thin shadows (D < 0.15) using a second wider box pass blended by density
        rad_sh = max(rad + 2, int(round(rad * 1.9)))
        w_sh = np.exp(-np.maximum(Y, 0.0) / 0.14).astype(np.float32)
        eps_sh = eps * np.float32(4.5)
        mI_s = _box(I, rad_sh)
        vI_s = np.maximum(_box(I * I, rad_sh) - mI_s * mI_s, 0.0)

    for c in range(3):
        p = D[..., c] - Y
        mp = _box(p, rad)
        a = (_box(I * p, rad) - mI * mp) / (vI + eps)
        b = mp - a * mI
        c_mid = _box(a, rad) * I + _box(b, rad)
        if density_aware:
            mp_s = _box(p, rad_sh)
            a_s = (_box(I * p, rad_sh) - mI_s * mp_s) / (vI_s + eps_sh)
            b_s = mp_s - a_s * mI_s
            c_sh = _box(a_s, rad_sh) * I + _box(b_s, rad_sh)
            out[..., c] = Y + (1.0 - w_sh) * c_mid + w_sh * c_sh
        else:
            out[..., c] = Y + c_mid
    return out


def sharpen_neutral(D, amount, sigma=None, sigma_um=SHARPEN_UM):
    """Unsharp mask on the neutral dye mean only, parameterized in um on 35 mm film."""
    D = np.asarray(D, np.float32)
    sig = max(0.5, sigma_um * px_per_um(D.shape)) if sigma is None else float(sigma)
    Y = D.mean(-1)
    return D + (np.float32(amount) * (Y - cv2.GaussianBlur(Y, (0, 0), sig)))[..., None]
