"""ReversalForge three-channel ("trichrome") inversion (user idea 2026-12-17): the negative read as three separate records, each
turned positive on its own straight line, instead of bending each layer onto a curve and printing it on a paper.

  D  scan density above the measured film base, per camera channel (blank film = 0)
  1  E = grey line^-1 (M D)       M: share `sep` of the dyes' cross-talk removed (inverse of the film's own density matrix through the
                                  camera); grey line: the camera densities of a grey at every exposure, each layer
                                  D_c = gamma_c log10(1 + a_c H) with its own speed a_c and contrast gamma_c, fitted on the roll (fit_grey). A
                                  grey gives E_r = E_g = E_b at every brightness: no cast that changes with tone (no crossover)
  2  H = 10^(E / gamma) - 1       scene exposure: the straight line of the film's curve with a toe, and exactly 0 at the film base, so the
                                  black point is measured, not guessed
  3  x = (ev H - b) / (1 - b)     exposure and black of the frame
  4  y = x^p / (x^p + s)          one S-curve about 18 % grey, mostly per channel (as film and paper)

Output: linear RGB read as Display P3. `assumption` marks numbers chosen by eye."""
import numpy as np
import cv2
from scipy.optimize import least_squares

SEP = 0.5          # assumption
GREY_SHARE = 0.8   # assumption
FRAME_SHARE = 0.6  # assumption
FRAME_CAP = 0.04   # assumption
MID = 0.18
CONTRAST = 1.05    # log slope at mid grey (assumption)
BLACK_PCT = 0.5    # percent of the frame allowed to reach black (assumption)
BLACK_MAX = 0.04   # most linear light the black point may take (assumption)
PER_CHANNEL = 0.6  # share of the S-curve acting per channel; the rest acts on luminance and keeps hue (assumption)
SHADOW_GREY = 0.015 # colour fades to grey below about this much light, as in a paper's black (assumption)
LUM = np.array([0.2290, 0.6917, 0.0793], np.float32)  # Display P3


def sheet_line(inv, film):
    """What the film's data sheet predicts for a grey scale seen by this camera: (neutral line n, green gamma), on the straight part."""
    le = film.log_exposure; e = np.linspace(-0.8, 0.8, 33); d = np.stack([np.interp(e, le, film.density_curves[:, c]) for c in range(3)], -1)
    D = inv.forward(d); n = np.array([np.polyfit(D[:, 1], D[:, c], 1)[0] for c in range(3)]); return n, float(np.polyfit(e, D[:, 1], 1)[0])


BANDS = np.array([.02, .045, .07, .1, .13, .17, .21, .26, .32, .39, .47, .56, .66, .78, .92, 1.08, 1.26, 1.46, 1.7])  # green density bands
SUN_BANDS = 3      # densest well-filled bands that give the sunlit-white ratio (assumption)
SUN_DEFAULT = (0.73, 1.0, 1.30)  # R, G, B ratio when a roll has no dense end: median of Rolls 551, 0384, 0390 (measured, 2026-12-18)


VOTE_CAP = 3.0     # a frame's vote weighs its pixels in the band, at most this many times the median frame's (assumption)


def _hist(v):
    return np.histogram(v, 120, (-0.4, 0.6))[0].astype(float)


def _peak(h):
    h = np.convolve(h, np.ones(9) / 9, "same"); e = np.linspace(-0.4, 0.6, 121); return float(e[h.argmax()] + (e[1] - e[0]) / 2)


def grey_points(frames, min_px=300, step=3):
    """The roll's commonest colour per band of green density: the peak of the roll's pooled histogram of R - G and B - G, each frame
    adding its pixels in the band but weighing at most VOTE_CAP times the median frame (a frame full of sky or grass cannot outvote
    the roll; Kwon et al. US 5,959,720 estimate grey per exposure level over a length of film).
    frames: list of (h, w, 3) scan densities. -> G (k,), RB (k, 2), frames voting (k,)"""
    G, RB, V = [], [], []
    xs = [D[::step, ::step].reshape(-1, 3) for D in frames]; xs = [x[np.isfinite(x).all(-1)] for x in xs]
    for lo, hi in zip(BANDS, BANDS[1:]):
        ys = [y for y in (x[(x[:, 1] >= lo) & (x[:, 1] < hi)] for x in xs) if len(y) > min_px]
        if not ys:
            continue
        n = np.array([len(y) for y in ys], float); w = np.minimum(n, VOTE_CAP * np.median(n)) / n
        hr = sum(wi * _hist(y[:, 0] - y[:, 1]) for wi, y in zip(w, ys)); hb = sum(wi * _hist(y[:, 2] - y[:, 1]) for wi, y in zip(w, ys))
        g = float(sum(wi * y[:, 1].sum() for wi, y in zip(w, ys)) / sum(wi * len(y) for wi, y in zip(w, ys))); G.append(g); RB.append([_peak(hr) + g, _peak(hb) + g]); V.append(len(ys))
    return np.array(G), np.array(RB).reshape(-1, 2), np.array(V)


def sun_ratio(G, RB, votes, frames):
    """Sunlit white's density ratio (R, 1, B) from the roll's densest bands that enough frames fill: highlights of daylight
    scenes lie on it (Roll 551: 0.72, 1.32 against 0.717, 1.325 read by hand on frame 869's whites). None if the roll is thin."""
    ok = (votes >= max(3, 0.25 * frames)) & (G > 0.3)
    if ok.sum() < 2:
        return None
    i = np.flatnonzero(ok)[-SUN_BANDS:]; r = np.median(RB[i] / G[i, None], 0); return [float(r[0]), 1.0, float(r[1])]


def fit_line(G, RB, gamma, n_sun, share=GREY_SHARE):
    """Grey line through the band points: `share` of each point's distance from the n_sun line counts (part of it is true blue
    skylight), plus anchors on n_sun past the densest point. -> gamma, speed per layer, rms."""
    n2 = np.asarray(n_sun, float)[[0, 2]]; R = n2 * G[:, None] + share * (RB - n2 * G[:, None])
    top = max(0.5, float(G.max()) if len(G) else 0.5); gs = np.linspace(top, top + 0.6, 5); G = np.concatenate([G, gs]); R = np.concatenate([R, n2 * gs[:, None]])
    H = 10 ** (G / gamma) - 1; out = [[gamma, 1.0]] * 3
    for i, c in enumerate((0, 2)):
        r = least_squares(lambda p: np.exp(p[0]) * np.log10(1 + np.exp(p[1]) * H) - R[:, i], [np.log(gamma * n2[i]), 0.0], loss="soft_l1", f_scale=0.02); out[c] = [float(np.exp(v)) for v in r.x]
    return dict(gamma=[o[0] for o in out], speed=[o[1] for o in out], rms=float(np.sqrt(np.mean([(out[c][0] * np.log10(1 + out[c][1] * H) - R[:, i]) ** 2 for i, c in enumerate((0, 2))]))))


def fit_grey(pool, gamma, n_sun, share=GREY_SHARE):
    """The roll's grey line from pooled pixels (one vote): kept for the approved Roll 551 runner."""
    G, RB, _ = grey_points([pool[:, None, :]], 500, 1); return fit_line(G[G < 0.6], RB[G < 0.6], gamma, n_sun, share)


def matrix(inv, sep=SEP):
    Mi = np.linalg.inv(inv._jac(np.full(3, 0.4))[1]); return ((1 - sep) * np.eye(3) + sep * Mi / np.diag(Mi)[:, None]).astype(np.float32)


def separate(D, M, grey):
    """Scan densities -> E: per layer, the green density of the grey with the same separated density."""
    g = np.linspace(0, 4, 2000); H = 10 ** (g / grey["gamma"][1]) - 1; N = np.stack([grey["gamma"][c] * np.log10(1 + grey["speed"][c] * H) for c in range(3)], -1) @ M.T.astype(float)
    E = np.asarray(D, np.float32) @ M.T; out = np.empty_like(E)
    for c in range(3):
        n = np.maximum.accumulate(N[:, c]); x = E[..., c]; out[..., c] = np.where(x < 0, x * (g[8] / max(n[8], 1e-6)), np.interp(x, n, g))
    return out


def frame_grey(E, share=FRAME_SHARE, cap=FRAME_CAP):
    """Take out a frame's own small cast (thin frames, open shade): the commonest near-grey colour of the frame, `share` of it, at most
    `cap` density, only when the frame shows a clear grey (over 20 % of its pixels, in full from 35 %), fading to nothing at black.
    -> corrected E, shift (R, 0, B), share of the frame near that grey."""
    e = E[::4, ::4].reshape(-1, 3); e = e[(e[:, 1] > 0.04) & (e[:, 1] < 1.2)]; d = np.stack([e[:, 0] - e[:, 1], e[:, 2] - e[:, 1]], -1); R = 0.16
    h, a, b = np.histogram2d(d[:, 0], d[:, 1], 64, ((-R, R), (-R, R))); h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 2.5); c = (a[:-1] + a[1:]) / 2
    w = h * np.exp(-0.5 * (c[:, None] ** 2 + c[None] ** 2) / 0.08 ** 2); i, j = np.unravel_index(int(w.argmax()), w.shape); near = float((np.hypot(d[:, 0] - c[i], d[:, 1] - c[j]) < 0.03).mean()) if len(d) else 0.0
    q = share * float(np.clip((near - 0.2) / 0.15, 0, 1)); f = np.array([np.clip(q * c[i], -cap, cap), 0.0, np.clip(q * c[j], -cap, cap)], np.float32)
    return shift(E, f), f, near


def shift(E, f):
    """A frame's cast f (R, 0, B) taken out, fading to nothing at black."""
    g = np.maximum(E[..., 1:2], 0); return E - np.asarray(f, np.float32) * (g / (g + 0.06))


def expose(E, gamma):
    return 10.0 ** (np.minimum(E, 4.0) / np.float32(gamma)) - 1.0


def meter(H, contrast=CONTRAST):
    h, w = H.shape[:2]; L = cv2.GaussianBlur(np.maximum(H, 0) @ LUM, (0, 0), 1.5); c = L[h // 20:-h // 20, w // 20:-w // 20]
    lc = np.log10(np.maximum(c, 1e-3)); md = 10 ** (0.5 * float(np.median(lc)) + 0.5 * float(lc.mean())); hi = float(np.percentile(c, 99.3))
    # the brightest textured tone is held between 1.5 and 2.2 (0.76 to 0.84 of white after the curve) (assumption)
    ev = float(np.clip(MID / md, 1.5 / hi, 2.2 / hi)); return dict(ev=ev, black=min(float(np.percentile(c, BLACK_PCT)) * ev, BLACK_MAX), contrast=contrast)


def tone(x, contrast):
    p = contrast / (1 - MID); s = (1 / MID - 1) * MID ** p; xp = np.maximum(x, 0) ** p; return xp / (xp + s)


def render(H, t):
    x = np.maximum((H * np.float32(t["ev"]) - t["black"]) / (1 - t["black"]), 0); Y = np.maximum(x @ LUM, 1e-6)[..., None]; Yt = tone(Y, t["contrast"])
    lum = x * (Yt / Y); mx = lum.max(-1, keepdims=True); a = np.where(mx > 1, (1 - Yt) / np.maximum(mx - Yt, 1e-6), 1.0); lum = Yt + a * (lum - Yt)
    y = PER_CHANNEL * tone(x, t["contrast"]) + (1 - PER_CHANNEL) * lum; Y = (y @ LUM)[..., None]
    return np.clip(Y + Y / (Y + SHADOW_GREY * 0.5) * (y - Y), 0, 1).astype(np.float32)
