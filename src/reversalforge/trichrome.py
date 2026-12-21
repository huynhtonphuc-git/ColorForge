"""ReversalForge v2 three-channel ("trichrome") inversion.

Preserves the physics-first three-channel structure of v1 while replacing its
largest heuristic guesses with derived, adaptive estimates:

  1  Light & film ID     Phosphor White-LED scan light + likelihood film ID (film_id.py)
  2  Joint roll model    Separates roll-constant film grey curve from per-frame illuminant
                         shifts projected onto the physical daylight/Planckian locus
  3  Nonlinear invert    3D LUT damped Gauss-Newton inversion D_cam -> d_cmy with
                         exact analytic Jacobian, density-dependent noise regularization,
                         and optional bounded DIR interimage compensation
  4  Smart frame grey    Decomposed along the physical illuminant locus vs magenta-green
                         orthogonal axis, gated by neutral clarity and frame SNR
  5  Quality & leak      Detects thin/near-blank frames and spatial light leaks; attenuates
                         risky amplification and reports honest confidence
  6  Scene-aware meter   Preserves approved daylight rendering (Roll 551/869) while
                         restoring depth in low-contrast mist (0384:817-820) and night frames

Backward compatible with all v1 function signatures used by tests/reversalforge_tests/.
Output: linear RGB read as Display P3. Provenance noted per parameter.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator

# v1 defaults retained for compatibility & ablation
SEP = 0.5            # assumption (v1 fallback linear separation)
GREY_SHARE = 0.8     # assumption (v1 fallback)
FRAME_SHARE = 0.6    # assumption (v1 fallback)
FRAME_CAP = 0.04     # assumption (v1 fallback)
MID = 0.18
CONTRAST = 1.05      # log slope at mid grey (assumption)
BLACK_PCT = 0.5      # percent of the frame allowed to reach black (assumption)
BLACK_MAX = 0.04     # most linear light the black point may take on normal frames (assumption)
PER_CHANNEL = 0.6    # share of the S-curve acting per channel (assumption)
SHADOW_GREY = 0.015  # colour fades to grey below about this light (assumption)
LUM = np.array([0.2290, 0.6917, 0.0793], np.float32)  # Display P3

# v2 physical / adaptive defaults
DEFAULT_ILLUM_AXIS = np.array([-0.55, 0.835], dtype=np.float64)  # typical daylight locus in (R-G, B-G) (computed fallback)
CAP_ILLUM = 0.095    # max per-frame shift along physical daylight/Planckian locus (density; assumption)
CAP_ORTHO = 0.032    # max per-frame shift perpendicular to illuminant locus (magenta-green; assumption)
DIR_STRENGTH = 0.55  # DIR interimage inverse blend (Hunt/Giorgianni typical C-41 range; validated by synth_bench)
SEP_STRENGTH = 0.80  # nonlinear separation blend after SNR gate (balances sat=1.00 vs unknown-film robustness)
NL_REG = 0.008       # baseline Tikhonov regularization for 3D inverse LUT (derived/validated in bench)
SEP_NOISE_G = 0.04   # density scale where noise-gated separation smoothly engages (derived from grain*||M||)

BANDS = np.array([.02, .045, .07, .1, .13, .17, .21, .26, .32, .39, .47, .56, .66, .78, .92, 1.08, 1.26, 1.46, 1.7])
SUN_BANDS = 3
SUN_DEFAULT = (0.73, 1.0, 1.30)  # median of Rolls 551, 0384, 0390 (measured, 2026-12-18)
VOTE_CAP = 3.0


def sheet_line(inv, film):
    """What the film's data sheet predicts for a grey scale seen by this camera: (neutral line n, green gamma)."""
    le = film.log_exposure
    e = np.linspace(-0.8, 0.8, 33)
    d = np.stack([np.interp(e, le, film.density_curves[:, c]) for c in range(3)], -1)
    D = inv.forward(d)
    n = np.array([np.polyfit(D[:, 1], D[:, c], 1)[0] for c in range(3)])
    return n, float(np.polyfit(e, D[:, 1], 1)[0])


def _hist(v):
    return np.histogram(v, 120, (-0.4, 0.6))[0].astype(float)


def _peak(h):
    h = np.convolve(h, np.ones(9) / 9, "same")
    e = np.linspace(-0.4, 0.6, 121)
    return float(e[h.argmax()] + (e[1] - e[0]) / 2)


def grey_points(frames, min_px=300, step=3):
    """Roll's commonest colour per green-density band (frame-vote capped, Kwon US 5,959,720)."""
    G, RB, V = [], [], []
    xs = [D[::step, ::step].reshape(-1, 3) for D in frames]
    xs = [x[np.isfinite(x).all(-1)] for x in xs]
    for lo, hi in zip(BANDS, BANDS[1:]):
        ys = [y for y in (x[(x[:, 1] >= lo) & (x[:, 1] < hi)] for x in xs) if len(y) > min_px]
        if not ys:
            continue
        n = np.array([len(y) for y in ys], float)
        w = np.minimum(n, VOTE_CAP * np.median(n)) / n
        hr = sum(wi * _hist(y[:, 0] - y[:, 1]) for wi, y in zip(w, ys))
        hb = sum(wi * _hist(y[:, 2] - y[:, 1]) for wi, y in zip(w, ys))
        g = float(sum(wi * y[:, 1].sum() for wi, y in zip(w, ys)) / sum(wi * len(y) for wi, y in zip(w, ys)))
        G.append(g)
        RB.append([_peak(hr) + g, _peak(hb) + g])
        V.append(len(ys))
    return np.array(G), np.array(RB).reshape(-1, 2), np.array(V)


def frame_band_peaks(frames, min_px=150, step=3):
    """Per-frame commonest (R-G, B-G) per green-density band for the joint roll estimator."""
    out = []
    for fi, D in enumerate(frames):
        x = D[::step, ::step].reshape(-1, 3)
        x = x[np.isfinite(x).all(-1)]
        pts = []
        for lo, hi in zip(BANDS, BANDS[1:]):
            y = x[(x[:, 1] >= lo) & (x[:, 1] < hi)]
            if len(y) < min_px:
                continue
            g = float(np.median(y[:, 1]))
            rg = _peak(_hist(y[:, 0] - y[:, 1]))
            bg = _peak(_hist(y[:, 2] - y[:, 1]))
            pts.append((g, rg + g, bg + g, float(len(y))))
        if pts:
            arr = np.asarray(pts, float)
            out.append(dict(fi=fi, G=arr[:, 0], RB=arr[:, 1:3], N=arr[:, 3]))
    return out


def reanchor_base(D, base_T_frame, base_T_roll):
    """Re-anchor a frame's scan density from its noisy per-frame rebate base_T
    to the roll's robust median base_T_roll (fixes adjacent-frame drift like
    0390/DSC00755 base_G=0.1667 vs DSC00756 base_G=0.1126 = +0.17 density error!)."""
    bf = np.maximum(np.asarray(base_T_frame, np.float32), 1e-6)
    br = np.maximum(np.asarray(base_T_roll, np.float32), 1e-6)
    return np.asarray(D, np.float32) + np.log10(br / bf)


def estimate_roll_dmin(frames_reanchored, pct_px: float = 1.0, pct_frames: float = 20.0) -> np.ndarray:
    """Estimate a roll's true plastic-base + C-41 fog D_min offset across re-anchored frames.

    On unmeasured rolls (`base_measured=False`), `scan.py`'s rebate estimate can sit
    ~0.10 too dark overall and carry a +0.04 blue mask/fog offset (e.g. Roll 0390
    Reflx Lab 100 / Vision3 50D in C-41: p20 of frame p01s = [-0.1007, -0.1023, -0.0619]).
    Subtracting this roll-constant vector BEFORE fitting the grey curve keeps thin
    shadows anchored honestly to true film D_min.

    Conservatively clamped to [-0.25, +0.05] per channel so an all-bright snow roll
    never over-subtracts real scene density.
    """
    if not frames_reanchored or len(frames_reanchored) < 3:
        return np.zeros(3, dtype=np.float32)
    p01s = []
    for D in frames_reanchored:
        a = np.asarray(D, np.float32)
        H, W = a.shape[:2]
        my, mx = max(1, H // 12), max(1, W // 12)
        inner = a[my:H - my, mx:W - mx] if (H > 24 and W > 24) else a
        v = inner[np.isfinite(inner).all(-1)]
        if v.shape[0] > 300:
            p01s.append(np.percentile(v, pct_px, axis=0))
    if len(p01s) < 3:
        return np.zeros(3, dtype=np.float32)
    d_min = np.percentile(np.asarray(p01s, np.float64), pct_frames, axis=0)
    return np.clip(d_min, -0.25, 0.05).astype(np.float32)


def anchor_black_floor(D, base_measured=False, floor_pct=1.0, max_ch_shift=0.06, max_lift=0.06,
                       roll_dmin_applied=False):
    """Anchor a frame's black floor gently at >= 0 density when no blank-film base
    frame was measured.

    When `roll_dmin_applied=True`, the roll-wide plastic-base + fog D_min vector has
    already been subtracted, so per-frame channel-offset realignment is skipped to
    preserve consistent roll colour balance (allowing only a tiny neutral green-floor
    safety lift <= 0.04 if a single frame dips below 0).
    """
    a = np.asarray(D, np.float32)
    H, W = a.shape[:2]
    my, mx = max(1, H // 20), max(1, W // 20)
    inner = a[my:H - my, mx:W - mx] if (H > 40 and W > 40) else a
    fin = np.isfinite(inner).all(-1)
    vals = inner[fin]
    if vals.shape[0] < 100:
        return a, np.zeros(3, np.float32)
    d01 = np.percentile(vals, floor_pct, axis=0).astype(np.float32)
    shift_out = np.zeros(3, np.float32)
    # 1. Gently lift negative green density floor (capped at 0.04 after roll D_min, else max_lift)
    eff_cap = 0.04 if roll_dmin_applied else max_lift
    if d01[1] < 0.0:
        shift_out += np.float32(min(-float(d01[1]), eff_cap))
    # 2. Only realign per-frame channel offsets when roll-wide D_min was NOT already applied
    if not base_measured and not roll_dmin_applied:
        d01_eff = d01 + shift_out
        if d01_eff[1] < 0.10:
            w = float(np.clip((0.10 - d01_eff[1]) / 0.08, 0.0, 1.0))
            delta = np.clip(d01_eff - d01_eff[1], -max_ch_shift, max_ch_shift)
            shift_out -= np.float32(w) * delta
    return (a + shift_out).astype(np.float32), shift_out


def sun_ratio(G, RB, votes, frames):
    """Sunlit white's density ratio (R, 1, B) from the roll's densest well-filled bands.
    v3: also includes dense highlight bands (G > 0.65) with >= max(2, 6% of roll) frames
    so cross-processed rolls like 0390 use true dense highlights (G=0.83-1.15, B/G~1.295)
    rather than stopping at G=0.71 (1.214)."""
    votes = np.asarray(votes, float)
    G = np.asarray(G, float)
    RB = np.asarray(RB, float).reshape(-1, 2)
    ok_std = (votes >= max(3, 0.25 * frames)) & (G > 0.3)
    ok_hi = (votes >= max(2, 0.06 * frames)) & (G > 0.65)
    ok = ok_std | ok_hi
    if ok.sum() < 2:
        return None
    i = np.flatnonzero(ok)[-SUN_BANDS:]
    r = np.median(RB[i] / G[i, None], 0)
    return [float(r[0]), 1.0, float(r[1])]


def fit_line(G, RB, gamma, n_sun, share=GREY_SHARE):
    """Grey line through band points (v1 compatible)."""
    n2 = np.asarray(n_sun, float)[[0, 2]]
    R = n2 * G[:, None] + share * (RB - n2 * G[:, None])
    top = max(0.5, float(G.max()) if len(G) else 0.5)
    gs = np.linspace(top, top + 0.6, 5)
    G = np.concatenate([G, gs])
    R = np.concatenate([R, n2 * gs[:, None]])
    H = 10 ** (G / gamma) - 1
    out = [[gamma, 1.0]] * 3
    for i, c in enumerate((0, 2)):
        r = least_squares(
            lambda p: np.exp(p[0]) * np.log10(1 + np.exp(p[1]) * H) - R[:, i],
            [np.log(max(gamma * n2[i], 0.05)), 0.0],
            loss="soft_l1",
            f_scale=0.02,
        )
        out[c] = [float(np.exp(v)) for v in r.x]
    rms = float(np.sqrt(np.mean([(out[c][0] * np.log10(1 + out[c][1] * H) - R[:, i]) ** 2 for i, c in enumerate((0, 2))])))
    return dict(gamma=[o[0] for o in out], speed=[o[1] for o in out], rms=rms)


def fit_joint_roll(frames_or_bands, gamma, n_sun, illum_axis=None, n_iter=3, sun_anchor_weight=0.75):
    """Joint alternating MAP estimator separating:
      - Roll-constant film grey curve: D_c(H) = gamma_c * log10(1 + a_c * H)
      - Per-frame illuminant shift delta_f (2D in (R-G, B-G)), regularized along the
        physical daylight/Planckian locus (`illum_axis`), zero-mean gauge across roll.

    Accepts either a list of (H, W, 3) scan-density frames OR precomputed
    `frame_band_peaks` output. Returns dict(gamma, speed, rms, confidence, frame_shifts,
    illum_spread, coverage_bands).
    """
    if not frames_or_bands:
        return dict(gamma=[gamma] * 3, speed=[1.0] * 3, rms=0.0, confidence=0.0, frame_shifts={}, illum_spread=0.0, coverage_bands=0)

    if isinstance(frames_or_bands[0], dict) and "RB" in frames_or_bands[0]:
        f_pts = frames_or_bands
    else:
        f_pts = frame_band_peaks(frames_or_bands)

    if len(f_pts) < 2:
        # Not enough frames for joint separation; fall back cleanly to fit_line
        if f_pts:
            G = f_pts[0]["G"]; RB = f_pts[0]["RB"]
            res = fit_line(G, RB, gamma, n_sun)
            res.update(confidence=0.25, frame_shifts={}, illum_spread=0.0, coverage_bands=int(len(G)))
            return res
        return dict(gamma=[gamma] * 3, speed=[1.0] * 3, rms=0.0, confidence=0.0, frame_shifts={}, illum_spread=0.0, coverage_bands=0)

    axis = DEFAULT_ILLUM_AXIS if illum_axis is None else np.asarray(illum_axis, float)
    axis = axis / max(np.linalg.norm(axis), 1e-8)
    ortho = np.array([-axis[1], axis[0]])
    n2 = np.asarray(n_sun, float)[[0, 2]]

    # Collect frame-weighted arrays
    deltas = {p["fi"]: np.zeros(2, float) for p in f_pts}
    # Prior variance weights: strong freedom along daylight/Planckian locus, tight orthogonal prior
    shrink_axis = 0.72    # keeps real daylight/shade shift on the frame, not the film curve
    shrink_ortho = 0.25   # suppresses attributing roll magenta-green film errors to individual frames

    # Initialize curve from n_sun
    out = [[gamma * n2[0], 1.0], [gamma, 1.0], [gamma * n2[1], 1.0]]
    all_G = np.concatenate([p["G"] for p in f_pts])
    top = max(0.5, float(np.percentile(all_G, 95)))
    gs_anc = np.linspace(top, top + 0.6, 5)

    for _ in range(n_iter):
        Gs, RBs, Ws = [], [], []
        for p in f_pts:
            df = deltas[p["fi"]]
            # Subtract per-frame illuminant shift (only affects mid/low bands proportionally above black)
            fade = p["G"] / (p["G"] + 0.04)
            RB_corr = p["RB"] - df[None, :] * fade[:, None]
            Gs.append(p["G"])
            RBs.append(RB_corr)
            # Frame-capped pixel weights so one giant frame cannot dominate
            w_f = np.sqrt(np.minimum(p["N"], 4000.0))
            Ws.append(w_f / max(w_f.sum(), 1e-6))
        G_cat = np.concatenate(Gs)
        RB_cat = np.concatenate(RBs)
        W_cat = np.concatenate(Ws)
        W_cat = W_cat / max(W_cat.mean(), 1e-6)

        # Mildly pull dense end toward n_sun anchors (weighted by sun_anchor_weight)
        G_fit = np.concatenate([G_cat, gs_anc])
        RB_fit = np.concatenate([RB_cat, n2 * gs_anc[:, None]])
        W_fit = np.concatenate([W_cat, np.full(len(gs_anc), sun_anchor_weight * max(len(G_cat) / 25.0, 0.5))])
        H_fit = np.maximum(10.0 ** (G_fit / gamma) - 1.0, 0.0)

        for i, c in enumerate((0, 2)):
            def resid(params):
                gc = np.exp(params[0])
                sc = np.exp(params[1])
                pred = gc * np.log10(1.0 + sc * H_fit)
                return np.sqrt(W_fit) * (pred - RB_fit[:, i])
            r = least_squares(
                resid,
                [np.log(max(out[c][0], 0.05)), np.log(max(out[c][1], 0.05))],
                bounds=([np.log(0.10), np.log(0.15)], [np.log(1.8), np.log(6.0)]),
                loss="soft_l1",
                f_scale=0.025,
            )
            out[c] = [float(np.exp(r.x[0])), float(np.exp(r.x[1]))]

        # Step 2: update per-frame shifts delta_f along physical illuminant locus
        raw_d = []
        raw_k = []
        for p in f_pts:
            Hp = np.maximum(10.0 ** (p["G"] / gamma) - 1.0, 0.0)
            pred = np.stack([out[c][0] * np.log10(1.0 + out[c][1] * Hp) for c in (0, 2)], axis=-1)
            res = p["RB"] - pred
            # Robust median shift for this frame across its density bands
            d_med = np.median(res, axis=0)
            # Project onto daylight locus (axis) vs film-error axis (ortho)
            a_comp = float(d_med @ axis) * shrink_axis
            o_comp = float(d_med @ ortho) * shrink_ortho
            d_proj = np.clip(a_comp, -0.18, 0.18) * axis + np.clip(o_comp, -0.05, 0.05) * ortho
            raw_d.append(d_proj)
            raw_k.append(p["fi"])

        # Enforce zero-median gauge so the film curve holds the roll center (identifiability!)
        raw_arr = np.asarray(raw_d, float)
        gauge = np.median(raw_arr, axis=0)
        for fi, d_val in zip(raw_k, raw_arr):
            deltas[fi] = d_val - gauge

    # Final residuals & honest uncertainty
    H_data = np.maximum(10.0 ** (G_cat / gamma) - 1.0, 0.0)
    err_list = []
    for i, c in enumerate((0, 2)):
        pred = out[c][0] * np.log10(1.0 + out[c][1] * H_data)
        err_list.append(pred - RB_cat[:, i])
    rms = float(np.sqrt(np.mean(np.square(err_list))))
    # Also compute band coverage and illuminant spread
    covered = len(np.unique(np.digitize(all_G, BANDS)))
    d_vals = np.asarray(list(deltas.values()), float)
    illum_spread = float(np.std(d_vals @ axis)) if len(d_vals) > 1 else 0.0
    # Confidence: high when low RMS, good band coverage (>= 7), and multiple frames
    q_rms = float(np.exp(-0.5 * (rms / 0.045) ** 2))
    q_cov = float(np.clip((covered - 2) / 8.0, 0.1, 1.0))
    q_n = float(np.clip(len(f_pts) / 10.0, 0.2, 1.0))
    conf = round(q_rms * (0.4 + 0.6 * q_cov) * (0.5 + 0.5 * q_n), 3)

    # v3: Non-parametric regularized monotonic PCHIP cross-process grey curve.
    # Captures kinked response curves (e.g. ECN-2 Vision3 50D cross-processed in C-41:
    # Roll 0390 B(G) slope 1.07 below G=0.43 -> 1.40 above G=0.50) where a 2-param
    # gamma*log10(1 + a*H) model produces highlight/shadow colour crossover!
    spline_dict = None
    kink_rms = 0.0
    try:
        bins = np.digitize(G_cat, BANDS)
        sg, sr, sb = [0.0], [0.0], [0.0]
        for bi in np.unique(bins):
            m = bins == bi
            if m.sum() >= 2:
                gm = float(np.median(G_cat[m]))
                if gm > sg[-1] + 0.015:
                    wm = W_cat[m]
                    rm = float(np.average(RB_cat[m, 0], weights=wm))
                    bm = float(np.average(RB_cat[m, 1], weights=wm))
                    # Ensure strict monotonicity (physical film response never reverses)
                    rm = max(rm, sr[-1] + 0.004)
                    bm = max(bm, sb[-1] + 0.004)
                    sg.append(gm); sr.append(rm); sb.append(bm)
        if len(sg) >= 5:
            sg_a = np.asarray(sg, float)
            sr_a = np.asarray(sr, float)
            sb_a = np.asarray(sb, float)
            # Smooth interior knots gently (1-2-1) while keeping 0 pinned at 0
            if len(sg_a) >= 5:
                sr_sm = sr_a.copy(); sb_sm = sb_a.copy()
                for idx in range(1, len(sg_a) - 1):
                    sr_sm[idx] = 0.25 * sr_a[idx - 1] + 0.50 * sr_a[idx] + 0.25 * sr_a[idx + 1]
                    sb_sm[idx] = 0.25 * sb_a[idx - 1] + 0.50 * sb_a[idx] + 0.25 * sb_a[idx + 1]
                sr_a = np.maximum.accumulate(sr_sm)
                sb_a = np.maximum.accumulate(sb_sm)
                sr_a[1:] = np.maximum(sr_a[1:], sr_a[:-1] + 0.003)
                sb_a[1:] = np.maximum(sb_a[1:], sb_a[:-1] + 0.003)
            # Compare spline vs 2-param fit over measured bands to quantify curve kink
            H_kn = np.maximum(10.0 ** (sg_a[1:] / gamma) - 1.0, 0.0)
            pr_kn = out[0][0] * np.log10(1.0 + out[0][1] * H_kn)
            pb_kn = out[2][0] * np.log10(1.0 + out[2][1] * H_kn)
            kink_rms = float(np.sqrt(0.5 * (np.mean((sr_a[1:] - pr_kn) ** 2) + np.mean((sb_a[1:] - pb_kn) ** 2))))
            if kink_rms > 0.012:
                # Add high-density linear continuation anchored smoothly at top slope
                g_top = sg_a[-1]
                sl_r = float(np.clip((sr_a[-1] - sr_a[-3]) / max(sg_a[-1] - sg_a[-3], 1e-4), 0.35, 1.25))
                sl_b = float(np.clip((sb_a[-1] - sb_a[-3]) / max(sg_a[-1] - sg_a[-3], 1e-4), 0.70, 1.75))
                g_ext = np.array([g_top + 0.4, g_top + 1.0, g_top + 2.5])
                sg_full = np.concatenate([sg_a, g_ext])
                sr_full = np.concatenate([sr_a, sr_a[-1] + sl_r * (g_ext - g_top)])
                sb_full = np.concatenate([sb_a, sb_a[-1] + sl_b * (g_ext - g_top)])
                spline_dict = dict(
                    G=np.round(sg_full, 5).tolist(),
                    R=np.round(sr_full, 5).tolist(),
                    B=np.round(sb_full, 5).tolist(),
                    kink_rms=round(kink_rms, 4),
                    high_slope=[round(sl_r, 3), 1.0, round(sl_b, 3)],
                )
    except Exception:
        spline_dict = None

    return dict(
        gamma=[o[0] for o in out],
        speed=[o[1] for o in out],
        rms=rms,
        confidence=conf,
        frame_shifts={int(k): np.round(v, 4).tolist() for k, v in deltas.items()},
        illum_spread=round(illum_spread, 4),
        coverage_bands=int(covered),
        kink_rms=round(kink_rms, 4),
        spline=spline_dict,
    )


def eval_grey_curve(g: np.ndarray, grey: dict) -> np.ndarray:
    """Evaluate the roll's neutral scan-density curve D_grey(g) (len(g), 3).
    Uses the monotonic PCHIP cross-process spline when present (e.g. Roll 0390),
    else the parametric curve gamma_c * log10(1 + a_c * H)."""
    g = np.asarray(g, dtype=np.float64)
    sp = grey.get("spline")
    if sp is not None and len(sp.get("G", [])) >= 4:
        sg = np.asarray(sp["G"], float)
        sr = np.asarray(sp["R"], float)
        sb = np.asarray(sp["B"], float)
        pr = PchipInterpolator(sg, sr, extrapolate=True)(g)
        pb = PchipInterpolator(sg, sb, extrapolate=True)(g)
        pr = np.maximum(pr, 0.0)
        pb = np.maximum(pb, 0.0)
        return np.stack([pr, g, pb], axis=-1)
    H = np.maximum(10.0 ** (g / grey["gamma"][1]) - 1.0, 0.0)
    return np.stack([grey["gamma"][c] * np.log10(1.0 + grey["speed"][c] * H) for c in range(3)], axis=-1)


def fit_grey(pool, gamma, n_sun, share=GREY_SHARE):
    """Roll's grey line from pooled pixels (v1 compatible)."""
    G, RB, _ = grey_points([pool[:, None, :]], 500, 1)
    return fit_line(G[G < 0.6], RB[G < 0.6], gamma, n_sun, share)


def matrix(inv, sep=SEP):
    """Linear separation matrix at d=0.4 (v1 compatible)."""
    Mi = np.linalg.inv(inv._jac(np.full(3, 0.4))[1])
    return ((1 - sep) * np.eye(3) + sep * Mi / np.diag(Mi)[:, None]).astype(np.float32)


def separate(D, M, grey):
    """Linear separation -> E: per layer, the green density of the grey with the same separated density."""
    g = np.linspace(0, 4, 2000)
    N = eval_grey_curve(g, grey) @ M.T.astype(float)
    E = np.asarray(D, np.float32) @ M.T
    out = np.empty_like(E)
    for c in range(3):
        n = np.maximum.accumulate(N[:, c])
        x = E[..., c]
        out[..., c] = np.where(x < 0, x * (g[8] / max(n[8], 1e-6)), np.interp(x, n, g))
    return out


def separate_nonlinear(D, inv, lut, grey, sep_strength=1.0, noise_sigma=0.012):
    """Full nonlinear density-dependent spectral separation D_cam -> E with noise-aware gating.

    1. Maps every pixel through the 3D inverse LUT (exact damped Gauss-Newton + optional
       DIR interimage compensation).
    2. Maps the roll's exact grey line (parametric OR monotonic cross-process PCHIP spline)
       through the SAME LUT to construct N_d(g), guaranteeing that a neutral pixel yields
       E_r = E_g = E_b at EVERY exposure (zero crossover even for ECN-2 in C-41!).
    3. Derives a smooth density-dependent gate w_sep(g) from `noise_sigma` and the Jacobian
       amplification norm ||J^-1|| so thin noisy shadows fade smoothly toward neutral
       instead of blowing up into electric neon chroma noise.
    """
    D32 = np.asarray(D, np.float32)
    g = np.linspace(0.0, 4.0, 1200)
    D_grey = eval_grey_curve(g, grey).astype(np.float32)

    # Separated neutral reference curves in LUT space
    N_nl = inv.apply_lut(D_grey, lut)
    # Apply nonlinear LUT to image
    d_img = inv.apply_lut(D32, lut)

    E_nl = np.empty_like(d_img)
    for c in range(3):
        n = np.maximum.accumulate(N_nl[:, c].astype(np.float64))
        # Ensure strict slope near 0 for negative extrapolation
        slope0 = g[8] / max(n[8], 1e-6)
        x = d_img[..., c]
        E_nl[..., c] = np.where(x < 0, x * slope0, np.interp(x, n, g))

    # Noise-derived blend weight: derive g_noise = k * ||J0^-1|| * noise_sigma
    # v4 redesign: tightened to 1.1x (floor 0.015) so separation only fades right at
    # the grain floor (g < 0.03), preserving full colour on thin frames (e.g. 0390/00765).
    J0 = lut["J0"]
    J0_inv = np.linalg.inv(J0 + 1e-4 * np.eye(3))
    amp_norm = float(np.linalg.norm(J0_inv, ord=2))
    g_noise = max(float(noise_sigma) * amp_norm * 1.1, 0.015)
    g_pos = np.maximum(D32[..., 1:2], 0.0)
    w_snr = (g_pos * g_pos) / (g_pos * g_pos + g_noise * g_noise)
    w = np.float32(np.clip(sep_strength, 0.0, 1.0)) * w_snr

    # Neutral fallback (preserves grey line with zero cross-talk amplification!)
    N_lin = D_grey
    E_neu = np.empty_like(D32)
    for c in range(3):
        n = np.maximum.accumulate(N_lin[:, c].astype(np.float64))
        slope0 = g[8] / max(n[8], 1e-6)
        x = D32[..., c]
        E_neu[..., c] = np.where(x < 0, x * slope0, np.interp(x, n, g))

    return (w * E_nl + (1.0 - w) * E_neu).astype(np.float32)


def assess_frame_quality(D_or_E) -> dict:
    """Assess frame exposure headroom, thinness, and spatial light-leak severity.

    Returns dict(
      median_g, p05_g, p95_g, headroom, leak_score, quality in [0,1],
      is_thin, has_leak, recoverable
    )
    """
    a = np.asarray(D_or_E, np.float32)
    H, W = a.shape[:2]
    g = a[..., 1]
    fin = np.isfinite(a).all(-1)
    gv = g[fin]
    if gv.size < 100:
        return dict(median_g=0.0, p05_g=0.0, p95_g=0.0, headroom=0.0, leak_score=0.0,
                    quality=0.0, is_thin=True, has_leak=False, recoverable=False)
    p05, p50, p95 = [float(v) for v in np.percentile(gv, [5, 50, 95])]
    headroom = p95 - p05

    # Spatial light-leak detector: strong low-frequency chroma asymmetry across the frame
    small = cv2.resize(np.nan_to_num(a, 0.0), (120, max(1, int(120 * H / max(W, 1)))), interpolation=cv2.INTER_AREA)
    ch_rg = cv2.GaussianBlur(small[..., 0] - small[..., 1], (0, 0), 8.0)
    ch_bg = cv2.GaussianBlur(small[..., 2] - small[..., 1], (0, 0), 8.0)
    # Compare outer thirds vs center or overall low-freq chroma gradient spread
    leak_rg = float(np.percentile(ch_rg, 95) - np.percentile(ch_rg, 5))
    leak_bg = float(np.percentile(ch_bg, 95) - np.percentile(ch_bg, 5))
    leak_score = round(max(leak_rg, leak_bg), 3)

    is_thin = (p50 < 0.14) or (headroom < 0.28)
    # Light leaks manifest as strong spatial chroma gradients on THIN/UNDEREXPOSED frames.
    # Requiring p50 < 0.18 avoids false positives from bold coloured banners/signs on healthy
    # daylight frames (e.g. Roll 551/DSC00869 red/yellow festival canopy).
    has_leak = (leak_score > 0.30) and (p50 < 0.18)
    # Quality score smoothly rises from thin/leaked to healthy density range
    q_exp = float(np.clip((p50 - 0.04) / 0.22, 0.0, 1.0))
    q_hr = float(np.clip((headroom - 0.12) / 0.40, 0.0, 1.0))
    q_leak = float(np.exp(-2.5 * max(leak_score - 0.18, 0.0))) if has_leak else 1.0
    quality = round(float(np.clip(q_exp * (0.4 + 0.6 * q_hr) * q_leak, 0.0, 1.0)), 3)
    # Distinguish truly blank/unrecoverable frames (p95 < 0.21 or headroom < 0.12, e.g. 00767)
    # from recoverable thin frames (e.g. 00765, 00766, 00778).
    recoverable = bool(headroom >= 0.12 and p95 >= 0.21 and p50 >= 0.05)

    return dict(
        median_g=round(p50, 4),
        p05_g=round(p05, 4),
        p95_g=round(p95, 4),
        headroom=round(headroom, 4),
        leak_score=leak_score,
        quality=quality,
        is_thin=bool(is_thin),
        has_leak=bool(has_leak),
        recoverable=recoverable,
    )


def frame_grey(E, share=FRAME_SHARE, cap=FRAME_CAP):
    """v1-compatible frame cast removal (kept for existing unit tests)."""
    e = E[::4, ::4].reshape(-1, 3)
    e = e[(e[:, 1] > 0.04) & (e[:, 1] < 1.2)]
    d = np.stack([e[:, 0] - e[:, 1], e[:, 2] - e[:, 1]], -1)
    R = 0.16
    h, a, b = np.histogram2d(d[:, 0], d[:, 1], 64, ((-R, R), (-R, R)))
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 2.5)
    c = (a[:-1] + a[1:]) / 2
    w = h * np.exp(-0.5 * (c[:, None] ** 2 + c[None] ** 2) / 0.08 ** 2)
    i, j = np.unravel_index(int(w.argmax()), w.shape)
    near = float((np.hypot(d[:, 0] - c[i], d[:, 1] - c[j]) < 0.03).mean()) if len(d) else 0.0
    q = share * float(np.clip((near - 0.2) / 0.15, 0, 1))
    f = np.array([np.clip(q * c[i], -cap, cap), 0.0, np.clip(q * c[j], -cap, cap)], np.float32)
    return shift(E, f), f, near


def frame_grey_smart(E, illum_axis=None, quality_info=None, share_illum=0.80, share_ortho=0.45,
                     cap_illum=CAP_ILLUM, cap_ortho=CAP_ORTHO,
                     near_lo=0.18, near_span=0.18, thin_gate_floor=0.35, knee=0.06):
    """Physics-aware frame cast removal decomposed along the physical illuminant locus:
      - Along daylight/Planckian locus (`axis`): allows stronger correction for open blue shade
        or warm tungsten frames when a clear neutral peak exists.
      - Perpendicular to locus (`ortho`, magenta-green): tight shrinkage and cap so strong
        subjects or film errors are never over-corrected into fake casts.
      - Automatically gated by frame SNR / quality (near-blank frames are shrunk gently).
    Returns (E_corr, shift_rgb, near, meta_dict).
    """
    e = E[::4, ::4].reshape(-1, 3)
    e = e[np.isfinite(e).all(-1)]
    e = e[(e[:, 1] > 0.04) & (e[:, 1] < 1.25)]
    if len(e) < 100:
        return E, np.zeros(3, np.float32), 0.0, dict(conf=0.0, along_illum=0.0, along_ortho=0.0)

    d = np.stack([e[:, 0] - e[:, 1], e[:, 2] - e[:, 1]], -1)
    R = 0.22
    h, a, b = np.histogram2d(d[:, 0], d[:, 1], 72, ((-R, R), (-R, R)))
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 2.5)
    c = (a[:-1] + a[1:]) / 2
    w = h * np.exp(-0.5 * (c[:, None] ** 2 + c[None] ** 2) / 0.11 ** 2)
    i, j = np.unravel_index(int(w.argmax()), w.shape)
    peak = np.array([c[i], c[j]], dtype=np.float64)
    near = float((np.hypot(d[:, 0] - peak[0], d[:, 1] - peak[1]) < 0.032).mean())

    axis = DEFAULT_ILLUM_AXIS if illum_axis is None else np.asarray(illum_axis, float)
    axis = axis / max(np.linalg.norm(axis), 1e-8)
    ortho = np.array([-axis[1], axis[0]])

    gate = float(np.clip((near - near_lo) / max(float(near_span), 1e-6), 0.0, 1.0))
    if quality_info is not None:
        # On thin frames with weak headroom or leaks, don't chase wild peaks
        if quality_info.get("has_leak"):
            gate *= 0.25
        elif quality_info.get("is_thin"):
            gate *= max(float(thin_gate_floor), float(quality_info.get("quality", 0.5)))

    comp_a = float(np.clip(gate * share_illum * float(peak @ axis), -cap_illum, cap_illum))
    comp_o = float(np.clip(gate * share_ortho * float(peak @ ortho), -cap_ortho, cap_ortho))
    f2 = comp_a * axis + comp_o * ortho
    f = np.array([f2[0], 0.0, f2[1]], dtype=np.float32)
    meta = dict(conf=round(gate, 3), along_illum=round(comp_a, 4), along_ortho=round(comp_o, 4))
    return shift(E, f, knee=knee), f, near, meta


def shift(E, f, knee: float = 0.06):
    """A frame's cast f (R, 0, B) taken out, fading to nothing at black."""
    g = np.maximum(E[..., 1:2], 0)
    return E - np.asarray(f, np.float32) * (g / (g + np.float32(knee)))


def expose(E, gamma):
    return 10.0 ** (np.minimum(E, 4.0) / np.float32(gamma)) - 1.0


def meter(H, contrast=CONTRAST, adaptive=False):
    """Frame metering.
    adaptive=False: exact v1 formula (backward compatible).
    adaptive=True : scene-aware metering that leaves balanced daylight frames (like Roll 551/869)
                    essentially untouched while restoring contrast/depth on low-contrast mist
                    (Roll 0384:817-820) and protecting deep shadows/neon on night frames.
    """
    h, w = H.shape[:2]
    L = cv2.GaussianBlur(np.maximum(H, 0) @ LUM, (0, 0), 1.5)
    c = L[h // 20:-h // 20, w // 20:-w // 20] if h > 40 and w > 40 else L
    lc = np.log10(np.maximum(c, 1e-3))
    md = 10 ** (0.5 * float(np.median(lc)) + 0.5 * float(lc.mean()))
    hi = max(float(np.percentile(c, 99.3)), 1e-4)
    p05 = float(np.percentile(c, 5.0))
    p95 = float(np.percentile(c, 95.0))
    bp = float(np.percentile(c, BLACK_PCT))

    ev = float(np.clip(MID / max(md, 1e-4), 1.5 / hi, 2.2 / hi))
    black = min(bp * ev, BLACK_MAX)
    c_out = float(contrast)

    if adaptive:
        dr_log = float(np.log10(max(p95, 1e-4) / max(p05, 1e-4)))
        # Low-contrast misty/hazy high-key scenes (e.g. Roll 0384:817-820):
        # dr_log < 0.75 AND no deep shadow (black already near BLACK_MAX)
        mist_strength = float(np.clip((0.78 - dr_log) / 0.35, 0.0, 1.0)) * float(np.clip((bp * ev - 0.025) / 0.08, 0.0, 1.0))
        if mist_strength > 0.0:
            # Gently anchor black point closer to the true toe of the mist (at most 0.14 linear)
            black_mist = min(bp * ev * 0.72, 0.14)
            black = (1.0 - mist_strength) * black + mist_strength * max(black, black_mist)
            c_out = contrast + 0.14 * mist_strength

        # Night / very dark scenes: only a very gentle guard on extremely dark empty frames
        # (verified visually on Roll 0384/DSC00824 autumn lanterns — aggressive ev pull-down
        # made it too dark/murky, so keep highlights/lanterns natural!).
        dark_frac = float((c < 0.05 * hi).mean())
        if dark_frac > 0.85 and float(np.median(lc)) < -1.4:
            night_k = float(np.clip((dark_frac - 0.85) / 0.15, 0.0, 1.0))
            ev *= (1.0 - 0.12 * night_k)
            black = min(bp * ev, 0.015)

    return dict(ev=ev, black=black, contrast=c_out)


def tone(x, contrast):
    p = contrast / (1 - MID)
    s = (1 / MID - 1) * MID ** p
    xp = np.maximum(x, 0) ** p
    return xp / (xp + s)


def render(H, t):
    x = np.maximum((H * np.float32(t["ev"]) - t["black"]) / (1 - t["black"]), 0)
    Y = np.maximum(x @ LUM, 1e-6)[..., None]
    Yt = tone(Y, t["contrast"])
    lum = x * (Yt / Y)
    mx = lum.max(-1, keepdims=True)
    a = np.where(mx > 1, (1 - Yt) / np.maximum(mx - Yt, 1e-6), 1.0)
    lum = Yt + a * (lum - Yt)
    y = PER_CHANNEL * tone(x, t["contrast"]) + (1 - PER_CHANNEL) * lum
    Y = (y @ LUM)[..., None]
    return np.clip(Y + Y / (Y + SHADOW_GREY * 0.5) * (y - Y), 0, 1).astype(np.float32)
