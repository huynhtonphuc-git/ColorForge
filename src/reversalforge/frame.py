"""ReversalForge picture tools: the picture's frame on the scan, its orientation, and colour noise in the dye amounts.

frame_box   the picture area inside the film's frame edges. A frame edge is a straight density step across the whole scan,
            near its border, with film base, a sprocket hole or the opaque holder just outside it (picture content outside a
            step is not an edge: a building's vertical edge stays). `assumption` thresholds, set on the Reflex Lab Pro 100 roll.
orient      mirror (a negative shot through its base reads backwards) and quarter turns; applied to every array of a session.
chroma_clean  colour noise down, film grain and detail kept. The inversion from camera densities to dye amounts amplifies the
            channel differences (the cross-talk matrix, trichrome.matrix), so a camera scan's sensor noise shows as colour
            blotches. Split each pixel into its neutral part (mean of the three dye amounts: the grain, the detail) and its colour
            part (differences). The neutral part is untouched. The colour part goes through a guided filter steered by the neutral
            part: in flat areas it becomes the local mean (box radius R), across picture edges it follows them. Local means of the
            colour, i.e. the low frequencies, are kept, so it changes no colour or tone; it is classical (no AI). `assumption` R, K.
sharpen_neutral  a lab scanner's capture sharpening (unsharp mask) on the neutral part only, so it adds no colour fringes.
"""
import cv2
import numpy as np

BAND, STEP = 0.2, 0.04          # edge search in the outer 20 % of each side; a step of 0.04 density per pixel (on a 615 px wide map)
OUTSIDE = (0.1, 2.5)            # just outside an edge: base or hole (below 0.1) or holder (above 2.5)
EDGE_STRIP, STRIP_OVER = 0.03, 0.3  # border strip: within 3 % of the side, median density 0.3 over any inner row/column (assumption)
MARGIN = 0.004                 # inset past the found edge, fraction of the side (the edge itself is soft)
R, K = 8, 3.0                   # chroma_clean: box radius at full size (px), edge threshold in neutral-noise sigmas


def frame_box(Dcam_small, shape):
    """Picture box (y0, y1, x0, x1) at full size `shape` from a small scan-density map; the whole scan if no frame edge is found."""
    m = cv2.GaussianBlur(np.clip(Dcam_small.mean(-1), -0.5, 3.0).astype(np.float32), (0, 0), 1.0); h, w = m.shape; box = [0, h, 0, w]
    ok = lambda seg: seg.size > 0 and (float(np.median(seg)) < OUTSIDE[0] or float(np.median(seg)) > OUTSIDE[1])
    for ax, n in ((0, h), (1, w)):
        g = np.abs(np.median(np.gradient(m, axis=ax), axis=1 - ax)); prof = np.median(m, axis=1 - ax); b = int(BAND * n)
        lo = [i for i in range(1, b) if g[i] > STEP and ok(prof[max(0, i - 8):i - 2])]
        hi = [i for i in range(n - b, n - 1) if g[i] > STEP and ok(prof[i + 3:i + 9])]
        box[2 * ax:2 * ax + 2] = [max(lo) + 2 if lo else 0, min(hi) - 1 if hi else n]
        # a holder edge right at the border, too thin for the step search (Roll 0384: 1 % of the width, density 1.5-3): rows or
        # columns far denser than any inside the picture (a whole column of the picture cannot be)
        e = max(1, int(EDGE_STRIP * n)); inner = prof[e:n - e]; top = float(inner.max()) + STRIP_OVER if inner.size else np.inf
        i = 0
        while i < e and prof[i] > top:
            i += 1
        j = n
        while j > n - e and prof[j - 1] > top:
            j -= 1
        box[2 * ax] = max(box[2 * ax], i + 1 if i else 0); box[2 * ax + 1] = min(box[2 * ax + 1], j - 1 if j < n else n)
    H, W = shape[:2]; sy, sx = H / h, W / w; my, mx = int(MARGIN * H), int(MARGIN * W)
    y0, y1, x0, x1 = int(box[0] * sy), int(round(box[1] * sy)), int(box[2] * sx), int(round(box[3] * sx))
    y0, y1 = (y0 + my if y0 else 0), (y1 - my if y1 < H else H); x0, x1 = (x0 + mx if x0 else 0), (x1 - mx if x1 < W else W)
    if (y1 - y0) < 0.5 * H or (x1 - x0) < 0.5 * W:
        return (0, H, 0, W)  # implausible: keep everything
    return (y0, y1, x0, x1)


# ---- 35 mm geometry (ISO 1007 film: 35 mm wide, hole pitch 4.75, holes 2.8 high starting 2.01 from the edge; picture 36 x 24)
PITCH, GAP, PIC_H, PIC_W = 4.75, 25.38, 24.0, 36.0   # mm: hole pitch, between the two hole rows' inner edges, picture
INSET_MM = 0.2          # crop this far inside the picture's edge (gate edge is soft, its corners round; assumption)


def film_box(D, shape, inset=INSET_MM):
    """Picture box (y0, y1, x0, x1) at full size from a small scan-density map (film level, blank film at 0) that shows sprocket
    holes: scale from their pitch, top and bottom from their inner edges, left and right where a 36 mm wide picture best starts and
    ends between blank film. None without two usable neighbouring holes."""
    m = cv2.GaussianBlur(np.clip(D.mean(-1), -1.5, 3.0).astype(np.float32), (0, 0), 1.0); h, w = m.shape
    n, _, st, cen = cv2.connectedComponentsWithStats((m < -0.4).astype(np.uint8)); hs = [(st[i], cen[i]) for i in range(1, n) if 0.02 * w < st[i][2] < 0.09 * w and st[i][3] > 0.006 * w]
    rows = [sorted((c[0], s[1], s[1] + s[3]) for s, c in hs if (c[1] < h / 2) == top) for top in (True, False)]
    d = np.concatenate([np.diff([r[0] for r in q]) for q in rows if len(q) > 1] or [[]]); d = d[(d > 0.08 * w) & (d < 0.16 * w)]
    if not len(d):
        return None
    mm = float(np.median(d)) / PITCH; e0 = float(np.median([r[2] for r in rows[0]])) if rows[0] else None; e1 = float(np.median([r[1] for r in rows[1]])) if rows[1] else None
    g = (GAP - PIC_H) / 2 * mm
    if e0 is not None and e1 is not None:
        if abs((e1 - e0) / mm - GAP) > 1.0:
            return None
        c = (e0 + e1) / 2; y0, y1 = c - PIC_H / 2 * mm, c + PIC_H / 2 * mm
    elif e0 is not None:
        y0 = e0 + g; y1 = y0 + PIC_H * mm
    else:
        y1 = e1 - g; y0 = y1 - PIC_H * mm
    a, b = int(max(0, y0 + mm)), int(min(h, y1 - mm)); band = m[a:b]; hold = np.median(band, 0) > 1.9  # columns behind the opaque holder
    v = np.clip(np.where(hold[None], 0, band), 0, 0.5).mean(0); cs = np.concatenate([[0], np.cumsum(v)]); s = max(3, int(0.35 * mm)); avg = lambda i, j: (cs[np.clip(j, 0, w)] - cs[np.clip(i, 0, w)]) / s
    mid = w // 2; hl, hr = np.where(hold[:mid])[0], np.where(hold[mid:])[0]; lo = int(hl[-1]) + 2 if len(hl) else -w; hi = mid + int(hr[0]) - 1 if len(hr) else 2 * w
    best = None
    for W_mm in (35.6, 35.8, 36.0, 36.2, 36.4):
        x = np.arange(-int(1.5 * mm), w); r = x + int(round(W_mm * mm)); ok = (r < w + 1.5 * mm); x, r = x[ok], r[ok]
        if not len(x):
            continue
        sc = np.minimum(avg(x + 1, x + 1 + s) - avg(x - 1 - s, x - 1), 0.12) + np.minimum(avg(r - 1 - s, r - 1) - avg(r + 1, r + 1 + s), 0.12) - 0.01 * abs(W_mm - PIC_W)
        sc = sc - 0.05 * (np.maximum(lo - x, 0) + np.maximum(r - hi, 0)); i = int(np.argmax(sc))  # the picture cannot lie behind the holder
        if best is None or sc[i] > best[0]:
            best = (float(sc[i]), x[i], r[i])
    if best is None:
        return None
    H, W = shape[:2]; k = W / w; q = inset * mm
    box = (int(max(0, y0 + q) * k), int(min(h, y1 - q) * k), int(max(0, best[1] + q) * k), int(min(w, best[2] - q) * k))
    return box if box[1] - box[0] > 0.5 * H and box[3] - box[2] > 0.5 * W else None


def trim_edges(D, most=0.013, step=0.04):
    """Pixels to cut (top, bottom, left, right) where the holder's or the gap's soft edge still shows along a whole side of the crop:
    the line medians there jump by more than `step` density between neighbours at 900 px width, which a picture does not do."""
    H, W = D.shape[:2]; k = 900 / W; m = cv2.resize(D.mean(-1).astype(np.float32), (900, max(8, int(round(H * k)))), interpolation=cv2.INTER_AREA); n = max(4, int(most * 900)); out = []
    for e in (m, m[::-1], m.T, m.T[::-1]):
        e = e[:n + 8]; v = np.median(e - e[n:n + 8].mean(0), 1)[:n]; j = np.where(np.abs(np.diff(v)) > step)[0]; out.append(int(np.ceil((j[-1] + 2) / k)) if len(j) and j[0] <= 3 else 0)
    return tuple(out)


def orient(a, mirror=False, turns=0, inverse=False):
    """Mirror left-right, then turn by `turns` quarter turns anticlockwise; inverse=True undoes it."""
    if a is None:
        return None
    if inverse:
        a = np.rot90(a, -turns)
        return a[:, ::-1] if mirror else a
    a = a[:, ::-1] if mirror else a
    return np.rot90(a, turns)


def _box(x, r):
    return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def chroma_clean(D, r=R, k=K):
    """D: dye amounts (H, W, 3) float32. Returns D with the colour part guided-filtered and the neutral part unchanged."""
    Y = D.mean(-1); I = cv2.GaussianBlur(Y, (0, 0), 1.0)
    n = 1.4826 * float(np.median(np.abs(Y - cv2.GaussianBlur(Y, (0, 0), 2.0)))); eps = np.float32(max(k * n, 1e-4) ** 2)
    mI = _box(I, r); vI = _box(I * I, r) - mI * mI; out = np.empty_like(D)
    for c in range(3):
        p = D[..., c] - Y; mp = _box(p, r); a = (_box(I * p, r) - mI * mp) / (vI + eps); b = mp - a * mI
        out[..., c] = Y + _box(a, r) * I + _box(b, r)
    return out


def sharpen_neutral(D, amount, sigma):
    """Unsharp mask of the mean of the three dye amounts, added to all three: local means (colour, tone) unchanged."""
    Y = D.mean(-1); return D + (np.float32(amount) * (Y - cv2.GaussianBlur(Y, (0, 0), sigma)))[..., None]
