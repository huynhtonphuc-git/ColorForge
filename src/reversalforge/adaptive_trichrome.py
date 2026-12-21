"""Adaptive Tri-Chrome: ReversalForge's per-frame positive (2026-12-21). No AI, no learned or fitted look: every
correction is measured on the frame itself, in scene exposure H (linear, after the roll's grey line and the 3-colour
separation of trichrome.py).

1  Veil V (flare, fog, leak, mask rest): extra exposure that formed no image. Additive, >= 0, smooth. Lower envelope
   of the frame: per-tile floors, expectile fit of a ridged 2nd-order surface, only dark tiles count (a sky tile shows
   the sky), never above the darkest nearby pixels. Removed ("floor"): its grey part, keeping VEIL_KEEP so the darkest
   tones keep a toe; and in full the tint of the black point of every dark tile (1/TILES of the frame), spread
   between dark tiles. A tint at the black of a whole region is added light (pink leak, flare); a coloured object has
   its colour above its own black, so it is not touched. Subtracted in H, never scaled: real colours keep contrast.
2  Frame light: MAP of the frame's grey in log chromaticity, prior along / across the illuminant locus.
3  Grey ridge: per luminance band, where the frame's greys sit in log chromaticity (R/G, B/G). Candidate peaks per
   band, path through the bands by dynamic programming (peak mass, closeness to the roll's grey or to a whole-frame
   cast, smoothness); in the toe the bands' blacks count as grey. Removed per pixel by its luminance only, so it
   cannot bleed. In the toe the colour also fades (little dye signal there).
4  Colour noise: self-guided filter on the log chromaticities (offset >= 3 x shadow grain), eps from the measured
   chroma noise; keeps any colour edge above the noise. Radius in um on the film.
5  Meter and tone: trichrome.meter(adaptive) and trichrome.render.
6  Print contrast on luminance only: the frame's own scene log-luminance range mapped onto L* with soft knees (as the
   negative's density range would be printed), then texture and clarity bands of L* with edge-preserving bases (no
   halos). One factor per pixel on RGB, so the colour (chromaticity) is unchanged.
Values stay signed (grain around black) until the colour noise filter; one clip at 0 after it, since a clip before
it lifts each layer by its own grain and tints the blacks.

Measure once on the preview (FrameModel), apply at any size. Numbers marked `assumption` are chosen, not measured."""
from __future__ import annotations

import cv2
import numpy as np

import trichrome as TC

FILM_W_UM = 36000.0
TILES = 14            # tiles across the long side for the veil envelope (assumption)
TILE_PCT = 1.0        # percentile of a tile taken as its floor (assumption)
TAU = 0.03            # expectile of the envelope fit: the surface lies under ~97 % of tile floors (assumption)
CAP_ERODE = 3         # tile-floor cap: min over this many tiles square (assumption)
FLOOR_SPREAD = 1.0     # black-point tint spread between dark tiles, in tiles (assumption)
DARK_TILE = 3.0       # a tile counts as veil evidence if its floor is under this x the lower-quartile tile floor (assumption)
RIDGE = 4.0           # pull of the surface's non-constant terms toward a flat veil (assumption)
VEIL_KEEP = 0.15      # share of the measured veil floor left in, so the darkest scene tones keep a toe (assumption)
WB_SIG_ALONG = 0.20   # prior spread of the frame light along the locus, log10 exposure (assumption)
WB_SIG_ACROSS = 0.08  # prior spread across the locus (green-magenta: leaks, cross-process), log10 exposure (assumption)
WB_LONG_PX = 320      # the light is measured on the frame averaged down to this size, so grain does not spread the greys (assumption)
NEAR_R = 0.04        # a pixel this close to the grey peak (log10) counts as grey (assumption)
NEAR_LO, NEAR_SPAN = 0.05, 0.15  # share of grey pixels for no correction / for full correction (assumption)
WB_MAX = 0.50         # largest frame light correction, log10 (assumption)
CHROMA_R_UM = 90.0    # chroma denoise radius on the film (assumption; ~12 px at 4900 px across 36 mm)
CHROMA_FLOOR = 0.03   # offset (share of median luminance) added before the chroma logs (assumption)
CHROMA_K = 2.5        # eps = (k * chroma noise)^2 (assumption)
CHROMA_GRAIN_K = 3.0  # chroma log offset >= this x shadow grain sigma, so no clip is needed (assumption)


# ---------------------------------------------------------------------------------------------------------------- veil
def _basis(h, w, order=3):
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    x = x / max(w - 1, 1) * 2 - 1
    y = y / max(h - 1, 1) * 2 - 1
    cols = []
    for i in range(order + 1):
        for j in range(order + 1 - i):
            cols.append(np.polynomial.legendre.legval(x, [0] * i + [1]) * np.polynomial.legendre.legval(y, [0] * j + [1]))
    return np.stack(cols, -1)


def _expectile_fit(z, B, tau=TAU, iters=40, ridge=RIDGE, wt=None):
    """Low-order surface under the points z (lower expectile): asymmetric least squares, non-constant terms ridged."""
    w = np.full(z.shape, 0.5)
    c = np.zeros(B.shape[1])
    P = np.eye(B.shape[1]) * ridge * len(z) * tau * 0.05
    P[0, 0] = 1e-9
    for _ in range(iters):
        Bw = B * (w if wt is None else w * wt)[:, None]
        c = np.linalg.lstsq(Bw.T @ B + P, Bw.T @ z, rcond=None)[0]
        r = z - B @ c
        w = np.where(r > 0, tau, 1 - tau)
    return c


def estimate_veil(H, tiles=TILES, pct=TILE_PCT, order=2):
    """V (h, w, 3) >= 0, smooth: the lower envelope of each channel of exposure H. -> V, info."""
    h, w = H.shape[:2]
    ty = max(3, int(round(tiles * h / max(h, w))))
    tx = max(3, int(round(tiles * w / max(h, w))))
    ys = np.linspace(0, h, ty + 1).astype(int)
    xs = np.linspace(0, w, tx + 1).astype(int)
    floors = np.zeros((ty, tx, 3))
    for i in range(ty):
        for j in range(tx):
            t = H[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1, 3)
            floors[i, j] = np.percentile(t, pct, axis=0)
    cap = cv2.erode(floors.astype(np.float32), np.ones((CAP_ERODE, CAP_ERODE), np.uint8), borderType=cv2.BORDER_REPLICATE)
    Bt = _basis(ty, tx, order).reshape(-1, (order + 1) * (order + 2) // 2)
    # a tile whose darkest pixels are still bright (sky, a white wall) shows the scene, not the veil: little say
    Yf = (floors @ TC.LUM).ravel()
    wt = np.where(Yf < DARK_TILE * np.percentile(Yf, 25), 1.0, 0.05)
    coef = [_expectile_fit(floors[..., c].ravel(), Bt, wt=wt) for c in range(3)]
    Vt = np.minimum(np.maximum(Bt @ np.array(coef).T, 0).reshape(ty, tx, 3), cap)
    info = dict(coef=coef, order=order, cap=cap)
    V = veil_field(info, (h, w))
    # tint of the black point, tile by tile. A tint that sits at the black of a whole dark tile (1/TILES of the frame)
    # is added light (leak, flare); a coloured object has its colour above its own black and is left alone. Tiles
    # whose darkest pixels are still bright (sky, a white wall) hold no black: they get no say, their value is
    # filled in from the dark tiles around them (normalised convolution).
    q = np.percentile(Yf, 25)
    trust = np.clip((DARK_TILE * q - Yf) / max((DARK_TILE - 1.5) * q, 1e-6), 0, 1).reshape(ty, tx)
    E = (floors - floors.min(-1, keepdims=True)).astype(np.float32)
    s = FLOOR_SPREAD
    num = cv2.GaussianBlur(E * trust[..., None], (0, 0), s, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(trust.astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REPLICATE)[..., None]
    fall = (E * trust[..., None]).reshape(-1, 3).sum(0) / max(trust.sum(), 1e-6)
    ex = np.where(den > 0.05, num / np.maximum(den, 1e-6), fall).astype(np.float32)
    return V, dict(cap=cap, ex=ex, trust_mean=round(float(trust.mean()), 3), ex_med=np.round(np.median(ex.reshape(-1, 3), 0), 4).tolist(), floor_med=np.round(np.median(floors.reshape(-1, 3), 0), 4).tolist(),
                   veil_med=np.round(np.median(Vt.reshape(-1, 3), 0), 4).tolist(),
                   veil_range=np.round(Vt.reshape(-1, 3).max(0) - Vt.reshape(-1, 3).min(0), 4).tolist(), coef=coef, order=order)


def _region_grid(shape, region):
    """Full-frame normalised coordinates (-1..1) of a (h, w) array that is rows y0..y1, cols x0..x1 of a frame of
    size (Hf, Wf): region = (y0, y1, x0, x1, Hf, Wf); None = the array is the whole frame."""
    h, w = shape[:2]
    if region is None:
        y0, x0, Hf, Wf = 0, 0, h, w
    else:
        y0, _, x0, _, Hf, Wf = region
    y = (y0 + np.arange(h, dtype=np.float64)) / max(Hf - 1, 1) * 2 - 1
    x = (x0 + np.arange(w, dtype=np.float64)) / max(Wf - 1, 1) * 2 - 1
    return y, x


FIELD_BUILD_PX = 1024    # smooth fields of a full-size frame or a crop are built at this long side, then sampled
FIELD_DIRECT_PX = 1600   # a whole frame up to this size (the preview) is built at its own size


def _resize_blur_matrix(n_out, n_in, sigma):
    """(n_out, n_in) float64: one axis of cv2.resize (INTER_LINEAR, n_in -> n_out) followed by cv2.GaussianBlur (float
    kernel of size round(8 sigma + 1) | 1, reflect-101 border), as OpenCV does them, applied to the unit vectors."""
    U = cv2.resize(np.eye(n_in, dtype=np.float32), (n_in, n_out), interpolation=cv2.INTER_LINEAR)   # (n_out, n_in)
    g = cv2.getGaussianKernel(int(np.rint(sigma * 8 + 1)) | 1, sigma, cv2.CV_32F)
    return cv2.sepFilter2D(U, cv2.CV_32F, np.ones((1, 1), np.float32), g, borderType=cv2.BORDER_REFLECT_101).astype(np.float64)


def _smooth_field(tiles_img, shape, region=None):
    """A tile grid (ty, tx, 3) as a smooth full-frame field (linear up, Gaussian of half a tile), sampled on the array's
    pixels. Whole frame up to FIELD_DIRECT_PX: built at its size. Larger frames and regions: built on the whole frame
    at <= FIELD_BUILD_PX, then sampled at the array's own pixels, so a crop sees exactly the field the export does (and
    the export needs no full-size blur of a few hundred px)."""
    h, w = shape[:2]
    if region is None and max(h, w) <= FIELD_DIRECT_PX:
        # = cv2.GaussianBlur(cv2.resize(tiles, (w, h), INTER_LINEAR), (0, 0), sigma): both steps are linear and
        # separable, so the field is Ay T Ax^T with two small matrices (ms instead of ~0.5 s per field at 1400 px)
        T = np.asarray(tiles_img, np.float32)
        sig = 0.5 * max(h, w) / max(T.shape[:2])
        Ay, AxT = _resize_blur_matrix(h, T.shape[0], sig), _resize_blur_matrix(w, T.shape[1], sig).T
        T3 = T.reshape(T.shape[0], T.shape[1], -1).astype(np.float64)
        f = np.stack([Ay @ T3[..., c] @ AxT for c in range(T3.shape[-1])], -1).astype(np.float32)
        return f.reshape((h, w) + T.shape[2:])
    y0, _, x0, _, Hf, Wf = region if region is not None else (0, h, 0, w, h, w)
    k = min(1.0, FIELD_BUILD_PX / max(Hf, Wf))
    hs, ws = max(1, int(round(Hf * k))), max(1, int(round(Wf * k)))
    f = _smooth_field(tiles_img, (hs, ws))
    mx = ((x0 + np.arange(w, dtype=np.float32) + 0.5) * (ws / Wf) - 0.5).astype(np.float32)
    my = ((y0 + np.arange(h, dtype=np.float32) + 0.5) * (hs / Hf) - 0.5).astype(np.float32)
    MX, MY = np.meshgrid(mx, my)
    return cv2.remap(f, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def veil_field(info, shape, region=None):
    """The fitted veil at any resolution (same surface); region: see _region_grid (a crop of the frame)."""
    y, x = _region_grid(shape, region)
    o = info["order"]
    Px = np.stack([np.polynomial.legendre.legval(x, [0] * i + [1]) for i in range(o + 1)], -1)   # (w, o+1)
    Py = np.stack([np.polynomial.legendre.legval(y, [0] * j + [1]) for j in range(o + 1)], -1)   # (h, o+1)
    ij = [(i, j) for i in range(o + 1) for j in range(o + 1 - i)]   # the fit's terms P_i(x) P_j(y), in its order

    def surface(c):  # sum_k c_k P_i(x) P_j(y) = Py C Px^T: separable, no full-size array per term
        C = np.zeros((o + 1, o + 1))
        for (i, j), cc in zip(ij, c):
            C[j, i] = cc
        return np.maximum(Py @ C @ Px.T, 0.0)
    V = np.stack([surface(c) for c in info["coef"]], -1).astype(np.float32)
    return np.minimum(V, np.maximum(_smooth_field(info["cap"], shape, region), 0))


# ---------------------------------------------------------------------------------------------------------------- light
def estimate_light(S, axis, mid_lo=0.03, mid_hi=None):
    """Frame light k (3,) as log10 shifts (R-G, B-G): MAP over the frame's log-chromaticity histogram, prior along/across
    the illuminant locus. S: exposure with veil removed (small image). -> log10 gains (3,), info."""
    f = WB_LONG_PX / max(S.shape[:2])
    if f < 1:
        S = cv2.resize(S.astype(np.float32), (int(S.shape[1] * f), int(S.shape[0] * f)), interpolation=cv2.INTER_AREA)
    Y = S @ TC.LUM
    hi = np.percentile(Y, 98) if mid_hi is None else mid_hi
    m = (Y > max(mid_lo * hi, 1e-4)) & (Y < 0.9 * hi) & (S.min(-1) > 0)
    x = S[m]
    if len(x) < 300:
        return np.zeros(3), dict(conf=0.0, n=int(len(x)))
    u = np.log10(x[:, 0] / x[:, 1])
    v = np.log10(x[:, 2] / x[:, 1])
    R = 0.5
    hgm, a, b = np.histogram2d(u, v, 100, ((-R, R), (-R, R)))
    hgm = cv2.GaussianBlur(hgm.astype(np.float32), (0, 0), 2.0)
    c = (a[:-1] + a[1:]) / 2
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    orth = np.array([-ax[1], ax[0]])
    U, Vv = np.meshgrid(c, c, indexing="ij")
    pa = U * ax[0] + Vv * ax[1]
    po = U * orth[0] + Vv * orth[1]
    prior = np.exp(-0.5 * ((pa / WB_SIG_ALONG) ** 2 + (po / WB_SIG_ACROSS) ** 2))
    post = hgm / max(hgm.max(), 1e-9) * prior
    i, j = np.unravel_index(int(post.argmax()), post.shape)
    pk = np.array([c[i], c[j]])
    near = float((np.hypot(u - pk[0], v - pk[1]) < NEAR_R).mean())
    conf = float(np.clip((near - NEAR_LO) / NEAR_SPAN, 0, 1))
    sh = conf * pk
    n = np.hypot(*sh)
    if n > WB_MAX:
        sh *= WB_MAX / n
    return np.array([sh[0], 0.0, sh[1]]), dict(conf=round(conf, 3), near=round(near, 3), peak=np.round(pk, 4).tolist(),
                                              along=round(float(sh @ ax), 4), across=round(float(sh @ orth), 4))


# ---------------------------------------------------------------------------------------------------------------- neutral ridge
RIDGE_BINS = 10       # luminance bins (quantiles) along which the grey ridge is tracked (assumption)
RIDGE_SIG0 = 0.15     # prior spread of a bin's grey from the roll's grey, log10 (assumption)
RIDGE_SIGT = 0.06     # allowed change of the grey from one bin to the next, log10 (assumption)
RIDGE_NULL = 0.02     # mass below which "no grey in this bin" wins (assumption)
RIDGE_PEAKS = 4       # candidate peaks per bin (assumption)
RIDGE_TOE = 3         # darkest bins: the film's toe, where a cross-processed stock's curves cross; the grey may move
RIDGE_SIG0_TOE = 0.35 #   further from the frame's grey there and change faster between bins (assumption)
RIDGE_SIGT_TOE = 0.20
TOE_Q = (1.0, 15.0)   # luminance percentiles over which shadow chroma fades in: below the first only TOE_KEEP of the
TOE_KEEP = 0.35       #   colour is kept (the toe has little dye signal, the 3-colour separation amplifies its errors) (assumption)
BLACK_MASS = 0.30     # weight of "the darkest band's median colour is black" as a grey candidate (assumption)
CAST_MAD = 0.60       # bands agreeing within this (log10) on their main colour = a whole-frame cast (leak, fog) (assumption)


def _peaks(h, k):
    m = cv2.dilate(h, np.ones((5, 5), np.uint8))
    ii, jj = np.nonzero((h >= m) & (h > 0))
    o = np.argsort(-h[ii, jj])[:k]
    return ii[o], jj[o]


def neutral_ridge(S):
    """Per-frame grey ridge: in each luminance band, where the frame's greys sit in log chromaticity (R/G, B/G).
    Candidate peaks per band; the path through the bands is chosen by dynamic programming (mass, closeness to the
    roll's grey, smoothness across bands), so a big coloured object (sky, a red wall) is not taken for grey.
    -> info with band centres and the grey offset per band (applied by apply_ridge)."""
    f = WB_LONG_PX / max(S.shape[:2])
    if f < 1:
        S = cv2.resize(S.astype(np.float32), (int(S.shape[1] * f), int(S.shape[0] * f)), interpolation=cv2.INTER_AREA)
    x = S.reshape(-1, 3)
    x = x[x.min(-1) > 1e-4]
    if len(x) < 300:   # nothing with all three layers exposed (blank, light or fully saturated frame): no grey to find
        return dict(L=[-6.0, 0.0], grey=[[0.0, 0.0], [0.0, 0.0]], conf=[0.0, 0.0], cast=[0.0, 0.0], cast_w=0.0, n=int(len(x)))
    L = np.log10(x @ TC.LUM)
    u = np.log10(x[:, 0] / x[:, 1])
    v = np.log10(x[:, 2] / x[:, 1])
    qs = np.percentile(L, np.linspace(1, 99.5, RIDGE_BINS + 1))
    R_, nb = 0.9, 90
    c = np.linspace(-R_, R_, nb + 1)
    c = (c[:-1] + c[1:]) / 2
    cand, cost0, Lc, mass, dom = [], [], [], [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (L >= lo) & (L <= hi)
        h, _, _ = np.histogram2d(u[m], v[m], nb, ((-R_, R_), (-R_, R_)))
        h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1.2)
        h /= max(h.sum(), 1e-9)
        ii, jj = _peaks(h, RIDGE_PEAKS)
        # mass of a peak: share of the band within one search radius of it
        pts = [(c[i], c[j]) for i, j in zip(ii, jj)]
        ms = [float(((u[m] - a) ** 2 + (v[m] - b) ** 2 < NEAR_R ** 2).mean()) for a, b in pts]
        if len(cand) < RIDGE_TOE and m.sum() > 50:
            # toe: the frame's blacks. Their median colour is the veil's tint, not the scene's (blacks are neutral)
            pts.append((float(np.median(u[m])), float(np.median(v[m])))); ms.append(BLACK_MASS)
        dom.append(pts[int(np.argmax(ms))] if ms else (0.0, 0.0))
        cand.append(pts); mass.append(ms); Lc.append(0.5 * (lo + hi))
    # whole-frame cast: every band's main colour agrees (a leak or fog tints everything); then the frame's grey
    # is searched around it instead of around the roll's grey
    D = np.array(dom)
    cen = np.median(D, 0)
    mad = float(np.median(np.hypot(*(D - cen).T)))
    wc = float(np.clip(1 - mad / CAST_MAD, 0, 1) * np.clip((np.hypot(*cen) - 0.08) / 0.15, 0, 1))
    ref = wc * cen
    for b in range(len(cand)):
        cand[b] = cand[b] + [tuple(ref)]; mass[b] = np.array(mass[b] + [RIDGE_NULL])   # "no grey here": stay on ref
        P = np.array(cand[b]); cand[b] = P
        s0 = RIDGE_SIG0_TOE if b < RIDGE_TOE else RIDGE_SIG0
        cost0.append(-np.log(np.maximum(mass[b], 1e-4)) + ((P - ref) ** 2).sum(-1) / (2 * s0 ** 2))
    # Viterbi
    acc, back = [cost0[0]], []
    for b in range(1, len(cand)):
        st = RIDGE_SIGT_TOE if b <= RIDGE_TOE else RIDGE_SIGT
        d = ((cand[b][:, None, :] - cand[b - 1][None, :, :]) ** 2).sum(-1) / (2 * st ** 2)
        t = d + acc[-1][None, :]
        back.append(t.argmin(1)); acc.append(cost0[b] + t.min(1))
    k = int(acc[-1].argmin()); path = [k]
    for b in range(len(cand) - 2, -1, -1):
        k = int(back[b][k]); path.append(k)
    path = path[::-1]
    g = np.array([cand[b][k] for b, k in enumerate(path)], float)
    for b, k in enumerate(path):                                      # mean shift: sub-bin position of the chosen grey
        if k == len(cand[b]) - 1:
            continue
        m = (L >= qs[b]) & (L <= qs[b + 1])
        for _ in range(3):
            near = (u[m] - g[b, 0]) ** 2 + (v[m] - g[b, 1]) ** 2 < NEAR_R ** 2
            if near.sum() < 20:
                break
            g[b] = [u[m][near].mean(), v[m][near].mean()]
    w = np.array([min(1.0, max(0.0, (mass[b][k] - RIDGE_NULL) / (NEAR_SPAN - RIDGE_NULL))) for b, k in enumerate(path)])
    gs = ref + (g - ref) * w[:, None]                                # weak bands lean toward the reference grey
    # smooth along L (3-tap) so the correction has no steps
    gs = np.vstack([gs[:1], gs, gs[-1:]])
    gs = 0.25 * gs[:-2] + 0.5 * gs[1:-1] + 0.25 * gs[2:]
    return dict(L=np.round(Lc, 4).tolist(), grey=np.round(gs, 4).tolist(), conf=np.round(w, 3).tolist(),
                toe=[round(float(np.percentile(L, TOE_Q[0])), 4), round(float(np.percentile(L, TOE_Q[1])), 4)],
                cast=np.round(ref, 4).tolist(), cast_w=round(wc, 3))


def apply_ridge(S, info, strength=1.0):
    """Remove the band's grey offset from every pixel by its luminance; luminance kept, no spatial filter (no bleed)."""
    # S may be signed (grain around black after the veil is taken off): never clip here, a clip at 0 lifts each
    # channel's mean by its own grain and turns black into the colour of the grainiest layers
    S = S.astype(np.float32)
    Ys = S @ TC.LUM
    Y = np.maximum(Ys, 1e-6)
    L = np.log10(Y)
    g = np.asarray(info["grey"])
    du = np.interp(L, info["L"], g[:, 0]).astype(np.float32) * strength
    dv = np.interp(L, info["L"], g[:, 1]).astype(np.float32) * strength
    r, b = 10 ** -du, 10 ** -dv
    out = np.stack([S[..., 0] * r, S[..., 1], S[..., 2] * b], -1)
    # luminance kept by a neutral offset (linear, so unbiased on signed values)
    out = out + (Ys - out @ TC.LUM)[..., None]
    Y = Ys
    if "toe" in info:
        t0, t1 = info["toe"]
        k = np.clip((L - t0) / max(t1 - t0, 1e-3), 0, 1)
        k = (TOE_KEEP + (1 - TOE_KEEP) * k * k * (3 - 2 * k)).astype(np.float32)[..., None]
        out = Y[..., None] + k * (out - Y[..., None])
    return out


# ---------------------------------------------------------------------------------------------------------------- chroma
def _box(a, r):
    return cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def _self_guided(p, r, eps):
    m = _box(p, r)
    v = np.maximum(_box(p * p, r) - m * m, 0)
    a = v / (v + eps)
    b = m - a * m
    return _box(a, r) * p + _box(b, r)


def chroma_levels(S):
    """The frame's luminance levels the colour filter works from (10th and 50th percentile), measured once on the
    preview and passed to every later call, so a crop is filtered as the same pixels are in the export."""
    Ys = S @ TC.LUM
    return dict(y10=float(np.percentile(Ys, 10)), y50=float(np.percentile(np.maximum(Ys, 1e-5), 50)))


def _chroma_planes(S, e):
    lg = np.log10(np.maximum(S + e, 0.05 * e))
    return lg, (lg[..., 0] - lg[..., 1]).astype(np.float32), (lg[..., 2] - lg[..., 1]).astype(np.float32)


def chroma_noise(S, px_per_um, r_um=CHROMA_R_UM, levels=None):
    """The colour filter's noise levels measured on S: the log offset e (>= 3 x shadow grain) and the chroma noise of
    each plane. Measured once at full size (rstudio: a fixed central window) and passed to every later call, so a crop
    is filtered with the same strength as the export. -> dict(e, n=[n_u, n_v])."""
    r = max(1, int(round(r_um * px_per_um)))
    Ys = S @ TC.LUM
    Y = np.maximum(Ys, 1e-5)
    lv = chroma_levels(S) if levels is None else levels
    # offset above the shadow grain: S + e stays positive without a clip (a clip at 0 biases each channel by its own
    # grain -> coloured blacks), and log(S + e) is near linear there, so averaging it is unbiased
    dk = Ys < lv["y10"]
    if dk.sum() < 100:                                   # a window with no deep shadow: its darkest tenth
        dk = Ys <= np.percentile(Ys, 10)
    sig = max(1.4826 * float(np.median(np.abs((S[..., c] - cv2.GaussianBlur(S[..., c], (0, 0), 1.0))[dk]))) for c in range(3))
    e = max(CHROMA_FLOOR * lv["y50"], CHROMA_GRAIN_K * sig, 1e-6)   # 1e-6: a black frame still has a log
    _, cu, cv = _chroma_planes(S, np.float32(e))
    # noise of each chroma plane: median absolute deviation from an r px blur, in the flat, well exposed half
    sel = Y > lv["y50"]
    if sel.sum() < 100:                                  # flat frame (blank, black): every pixel counts
        sel = np.ones_like(sel)
    gy = cv2.GaussianBlur(np.log10(Y).astype(np.float32), (0, 0), 1.0)
    grad = np.hypot(cv2.Sobel(gy, cv2.CV_32F, 1, 0), cv2.Sobel(gy, cv2.CV_32F, 0, 1))
    sel = sel & (grad <= np.percentile(grad[sel], 50))  # residual there is grain, not detail
    n = [1.4826 * float(np.median(np.abs((p - cv2.GaussianBlur(p, (0, 0), float(r)))[sel]))) for p in (cu, cv)]
    return dict(e=float(e), n=n)


def chroma_denoise(S, px_per_um, r_um=CHROMA_R_UM, k=CHROMA_K, levels=None, noise=None):
    """Edge-preserving colour noise removal on log chromaticity; luminance untouched. levels: chroma_levels of the
    whole frame; noise: chroma_noise of the whole frame (defaults: measured on S). -> S', info."""
    r = max(1, int(round(r_um * px_per_um)))
    Ys = S @ TC.LUM
    Y = np.maximum(Ys, 1e-5)
    lv = chroma_levels(S) if levels is None else levels
    nm = chroma_noise(S, px_per_um, r_um, lv) if noise is None else noise
    e = np.float32(nm["e"])
    nz = nm["n"]
    lg, cu, cv = _chroma_planes(S, e)
    # darker pixels carry more chroma noise (fewer photons, thinner film): eps grows as 1/Y
    out = [_self_guided(p, r, np.float32(max((k * n) ** 2, 1e-8))) for p, n in zip((cu, cv), nz)]   # floor: a flat frame has no noise
    w = np.clip(np.log10(Y / lv["y50"]) + 1.0, 0, 1)[..., None]  # in deep shadow lean on a wider filter
    if r > 0:
        r2 = 2 * r
        out2 = [_self_guided(p.astype(np.float32), r2, np.float32(max((1.5 * k * n) ** 2, 1e-8))) for p, n in zip((cu, cv), nz)]
        out = [w[..., 0] * a + (1 - w[..., 0]) * b for a, b in zip(out, out2)]
    # rebuild with the same luminance: solve log G so that Y is kept
    R = 10 ** out[0]
    B = 10 ** out[1]
    # (G+e)(L_r R + L_g + L_b B) - e = Y  ->  G
    Ge = (Ys + e) / (TC.LUM[0] * R + TC.LUM[1] + TC.LUM[2] * B)
    S2 = np.maximum(np.stack([Ge * R - e, Ge - e, Ge * B - e], -1), 0).astype(np.float32)   # the one clip, after
    return S2, dict(radius_px=r, noise=[round(x, 4) for x in nz], floor=round(float(e), 5))


# ---------------------------------------------------------------------------------------------------------------- contrast
BLACK_PCT = 1.0        # frame range: percentiles BLACK_PCT .. 100-BLACK_PCT of scene log luminance (the V4 research engine uses 0.2 on density, which compresses the deep shadows; scene log does not) (assumption)
DETAIL_UM = (60.0, 180.0, 720.0)   # texture / clarity band edges on the film, um (the V4 research engine's 2/6/24 px at 800 px short side)
DETAIL_GAIN = (1.18, 1.25)         # texture, clarity gains on L* (the V4 research engine tex g_tx, g_cl clean values) (assumption)


RANGE_FLOOR = 0.005    # luminance floor of the range measurement, share of the median (below it is grain) (assumption)
RANGE_MIN = 1.2        # smallest log10 range stretched to full (keeps a truly flat frame from being forced) (assumption)


def _soft(x, hi=0.94, lo=0.02):
    """Soft shoulder and toe (tanh knees), as in the V4 research engine."""
    y = np.asarray(x, np.float32).copy()
    m = y > hi
    y[m] = hi + (1 - hi) * np.tanh((y[m] - hi) / (1 - hi))
    m = y < lo
    y[m] = lo + lo * np.tanh((y[m] - lo) / lo)
    return np.clip(y, 0, 1)


def _lstar(Y):
    return np.where(Y > 0.008856, 1.16 * np.cbrt(Y) - 0.16, 9.033 * Y)


def _lstar_inv(L):
    return np.where(L > 0.08, ((L + 0.16) / 1.16) ** 3, L / 9.033)


def contrast_range(S, black_pct=None):
    """The frame's scene log-luminance range on the inner crop -> (lo, hi, floor): percentiles black_pct .. 100-black_pct
    of log10 max(Y, floor), floor = RANGE_FLOOR x median luminance (below it is grain)."""
    black_pct = BLACK_PCT if black_pct is None else black_pct
    Yr = (S @ TC.LUM).astype(np.float32)
    h, w = Yr.shape
    fl = max(RANGE_FLOOR * float(np.median(Yr)), 1e-6)   # 1e-6: a frame that is half black still has a log
    lY = np.log10(np.maximum(Yr, fl))[h // 10:h - h // 10, w // 10:w - w // 10]
    return float(np.percentile(lY, black_pct)), float(np.percentile(lY, 100 - black_pct)), fl


def print_contrast(p3, px_per_um, S=None, black_pct=None, gains=DETAIL_GAIN, rng=None):
    """Contrast on luminance only: the frame's range (or rng, measured on the preview) onto L*, then texture and clarity
    bands of L* boosted with edge-preserving (self-guided) bases, so no halos. Every pixel's RGB is scaled by one
    factor: chromaticity (the colour) is unchanged. -> p3', info."""
    black_pct = BLACK_PCT if black_pct is None else black_pct
    Y = np.maximum(p3 @ TC.LUM, 0).astype(np.float32)
    h, w = Y.shape
    my, mx = h // 10, w // 10
    # the frame's own range, as the V4 research engine stretches each plate's density p0.2..p99.8: log luminance (density) is
    # mapped linearly onto lightness, so a flat (fogged, leaked) frame gets its contrast back and a full one is kept
    # S (scene linear, before the render) given: the range is read on scene log exposure, as the negative's density is
    Yr = Y if S is None else (S @ TC.LUM).astype(np.float32)
    fl = max(RANGE_FLOOR * float(np.median(Yr)) if rng is None else float(rng[2]), 1e-6)
    lY = np.log10(np.maximum(Yr, fl)).astype(np.float32)
    if rng is None:
        inner = lY[my:h - my, mx:w - mx]
        lo = float(np.percentile(inner, black_pct))
        hi = float(np.percentile(inner, 100 - black_pct))
    else:
        lo, hi = float(rng[0]), float(rng[1])
    t = (lY - lo) / max(hi - lo, RANGE_MIN)
    L1 = _soft(t).astype(np.float32)
    r2, r6, r24 = (max(1, int(round(u * px_per_um))) for u in DETAIL_UM)
    g2 = _self_guided(L1, r2, np.float32(0.004))
    g6 = _self_guided(L1, r6, np.float32(0.010))
    g24 = _self_guided(L1, r24, np.float32(0.025))
    gate = np.clip((g24 - 0.015) / 0.035, 0, 1)          # pitch black stays black (no lifted noise)
    L2 = L1 + gate * ((gains[1] - 1) * (g6 - g24) + (gains[0] - 1) * (g2 - g6))
    L2 = np.clip(L2, 0, 1)
    Y2 = _lstar_inv(L2).astype(np.float32)
    k = np.where(Y > 1e-6, Y2 / np.maximum(Y, 1e-6), 0)[..., None]
    out = p3 * k
    mx_ = out.max(-1, keepdims=True)                      # a boosted bright pixel keeps its hue: scale down, no clip
    out = out / np.maximum(mx_, 1)
    return np.clip(out, 0, 1).astype(np.float32), dict(range_log=[round(lo, 3), round(hi, 3)], radii_px=[r2, r6, r24])


# ---------------------------------------------------------------------------------------------------------------- output
def saturate(p3, s):
    """Saturation in linear light about the pixel's own luminance (hue kept); s=1 leaves it."""
    if abs(s - 1) < 1e-3:
        return p3
    Y = (p3 @ TC.LUM)[..., None]
    y = Y + np.float32(s) * (p3 - Y)
    mx = y.max(-1, keepdims=True)
    mn = y.min(-1, keepdims=True)
    a = np.minimum(np.where(mx > 1, (1 - Y) / np.maximum(mx - Y, 1e-6), 1), np.where(mn < 0, Y / np.maximum(Y - mn, 1e-6), 1))
    return np.clip(Y + a * (y - Y), 0, 1).astype(np.float32)


def _veil_mode(V, mode, excess_med):
    """grey: only the veil all three layers share (fog, flare of white light). local: plus the part of its colour that
    changes across the frame (a leak at one edge); the frame-wide tint is left to the grey ridge."""
    g = V.min(-1, keepdims=True)
    if mode == "grey":
        return np.repeat(g, 3, -1)
    if mode == "local":
        return g + np.maximum(V - g - np.asarray(excess_med, np.float32), 0)
    if mode == "chroma":
        # the darkest point of every region is black: its colour is all veil (leak, flare, mask rest), removed in
        # full; only its grey part is kept at `keep`. Scaled so that S - (1-keep)*V does exactly that.
        return g + (V - g) / np.float32(1 - VEIL_KEEP)
    return V


def veil_total(info, shape, mode, keep, region=None):
    """The amount to subtract from H: (1-keep) x veil, by mode. floor: grey part of the smooth veil kept at `keep`,
    tint of the local black points removed in full. region: the array is a crop of the frame (see _region_grid)."""
    V = veil_field(info, shape, region)
    if mode == "floor":
        return np.float32(1 - keep) * V.min(-1, keepdims=True) + np.maximum(_smooth_field(info["ex"], shape, region), 0)
    return np.float32(1 - keep) * _veil_mode(V, mode, info["excess_med"])


class FrameModel:
    """Measure once on the preview, apply at any size."""

    def __init__(self, H_small, axis, veil=True, light=True, ridge=True, keep=VEIL_KEEP, veil_mode="floor"):
        self.info = {}
        S = H_small.astype(np.float32)
        self.veil_mode = veil_mode
        if veil:
            V, vi = estimate_veil(S)
            vi["excess_med"] = np.median((V - V.min(-1, keepdims=True)).reshape(-1, 3), 0)
            self.veil = vi
            S = S - veil_total(vi, S.shape, veil_mode, keep)
            self.info["veil"] = {k: (np.round(v, 4).tolist() if k == "excess_med" else v) for k, v in vi.items() if k not in ("coef", "cap", "ex")}
        else:
            self.veil = None
        self.keep = keep
        if light:
            g, li = estimate_light(np.maximum(S, 0), axis)
        else:
            g, li = np.zeros(3), dict(conf=0.0)
        self.gain = (10.0 ** -g).astype(np.float32)
        self.info["light"] = dict(li, log_gain=np.round(-g, 4).tolist())
        S = np.maximum(S * self.gain, 0)
        self.ridge = neutral_ridge(S) if ridge else None
        if self.ridge is not None:
            self.info["ridge"] = self.ridge
            S = apply_ridge(S, self.ridge)
        self.tm = TC.meter(S, adaptive=True)
        self.info["meter"] = {k: round(float(v), 4) for k, v in self.tm.items()}

    def scene(self, H, region=None):
        """H: the whole frame at any size, or a crop of it with region = (y0, y1, x0, x1, H_frame, W_frame)."""
        S = H.astype(np.float32)
        if self.veil is not None:
            S = S - veil_total(self.veil, H.shape, self.veil_mode, self.keep, region)
        S = S * self.gain   # signed: clipped once, after the chroma filter
        return apply_ridge(S, self.ridge) if self.ridge is not None else S
