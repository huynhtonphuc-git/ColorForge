"""NegaForge runner: the DISPE engine's own stage functions, orchestrated so that no full (H, W, 81) spectral array is ever held.

Why: the engine as delivered builds the negative's 81-band density and transmittance for the whole picture at once,
about 8 GB each at 12.5 MP in float64. Every spectral step is per pixel, so it is done here in horizontal strips with
the engine's own functions; results are the same numbers. The one spatial step after the spectrum, enlarger lens
glare, needs the whole picture, so the print stage is reproduced here line for line from
`dispe_engine.pipeline.apply_stage7_darkroom_ra4_print`, with only the two spectral products done per strip.

Contract: on the reference set (research/analysis/negaforge/baseline) every output must equal the delivered engine's.
Engine constants come from the engine module; the one NegaForge addition is the fitted print calibration (load_print_calibration).
"""
import numpy as np
import colour

import dispe_engine.pipeline as P
from dispe_engine.spectral_data import get_db, get_recommended_print_stock, get_locked_paper_light_source, get_film_latitude_spec
from dispe_engine.raw_loader import detect_sensor_tier, denoise_linear_raw_sensor, condition_sensor_bitdepth_and_dr
from dispe_engine.upsampling import lift_raw_to_film_exposure

STRIP = 48  # rows per strip: 48 x 4080 x 81 x 8 bytes = 127 MB per spectral array


def _strips(n):
    for y in range(0, n, STRIP):
        yield slice(y, min(y + STRIP, n))


STRIP_PX = 1 << 19  # pixels per strip for the per-pixel steps at full size (engine lift and sensitometry, DIR lookups): same numbers as
# whole-picture calls; whole-picture float64 temporaries peaked at 16 GB at 37 MP and spilled to disk


def _row_strips(h, w):
    rows = max(1, STRIP_PX // max(int(w), 1)); return [slice(y, min(y + rows, h)) for y in range(0, h, rows)]


def _pmap(fn, items):
    """fn over items: the first alone (it fills the engine's caches), the rest on threads; results in order."""
    items = list(items); out = [fn(items[0])] if items else []
    if len(items) > 1:
        from concurrent.futures import ThreadPoolExecutor
        import os
        with ThreadPoolExecutor(max(1, min(6, (os.cpu_count() or 2) // 2))) as ex:
            out += list(ex.map(fn, items[1:]))
    return out


def _by_strips(fn, h, w):
    sls = _row_strips(h, w); return sls, _pmap(fn, sls)


def _join(sls, parts):
    out = np.empty((sls[-1].stop,) + parts[0].shape[1:], parts[0].dtype)
    for sl, a in zip(sls, parts):
        out[sl] = a
    return out


DIR_MODEL = "iie"  # "iie": exposure-domain DIR fitted to measured interimage effects (NegaForge); "engine": DISPE stage 4
IIE_TARGET = (1.25, 1.32, 1.15)  # gamma ratio separation / white light, cyan (R), magenta (G), yellow (B) records
# Literature: Agfa US 4,830,954, measured example films 1B (Y 15 %, M 35 %, C 30 %) and 2B (Y 15 %, M 30 %, C 20 %), IIE per T. H. James,
# The Theory of the Photographic Process, 4th ed. (1977) pp. 574, 614; consensus (log mean of the two films). Not stock-specific (assumption).
IIE_UNMEASURED = ("kodak_vision3",)  # ECN-2 cine negatives: no published interimage measurement; the still-film data is not extrapolated,
# they keep the engine's stage 4 (its saturation lands on the sheet-weighted consensus: chroma 46.9 vs 47.0; measured-IIE model 60.1)
_DIR = {}


def dir_matrix(film):
    """Inhibition matrix M[donor, receiver] in log exposure per unit density. Pattern from the engine's base matrix (adjacent layers
    couple more strongly; self terms = engine diagonal x eta 0.85, they set the edge effect); one scale per receiver fitted so the
    film's own sheet curves give the target interimage gamma ratios. Cached per film."""
    if ("M", film.stock) not in _DIR:
        from scipy.optimize import least_squares
        base = np.asarray(P.NegativeConfig().dir_matrix_base, float).T * 0.85  # engine rows are receivers; here rows are donors
        def M_of(a):
            M = base.copy(); off = ~np.eye(3, dtype=bool); M[off] = (base * np.asarray(a)[None, :])[off]; return M
        r = least_squares(lambda a: np.asarray(iie_ratios(film, M_of(a))) - IIE_TARGET, np.ones(3), bounds=(0.0, 20.0))
        _DIR[("M", film.stock)] = M_of(r.x); _DIR[("fit", film.stock)] = dict(scale=r.x.tolist(), iie=iie_ratios(film, M_of(r.x)))
    return _DIR[("M", film.stock)]


def _pre_dir_curves(film, M):
    """Curves before inhibition, solved so a neutral exposure ends exactly on the sheet curves: a neutral exposure x gives final
    densities D(x); the layer saw effective exposure x - D(x) . M[:, c], so f0_c(x - D(x) . M[:, c]) = D_c(x)."""
    x = np.asarray(film.log_exposure, float); D = np.asarray(film.density_curves, float); D = D - D.min(0)
    y = x[:, None] - D @ M
    return [(np.maximum.accumulate(y[:, c]), D[:, c]) for c in range(3)]


def _develop_dir(h, f0, M, blur=None, iters=6, dtype=np.float64):
    """Fixed point D = f0(h - blur(D) . M). The map contracts (factor about 0.3), so plain iteration converges: 6 steps are within
    0.0006 D of the converged result (tested on Portra 400 and Vision3 500T), ten times below the sheet-reading error."""
    h = np.asarray(h, dtype); M = np.asarray(M, dtype); D = np.empty_like(h)
    for c in range(3):
        D[..., c] = np.interp(h[..., c], *f0[c])
    for _ in range(iters):
        E = h - (blur(D) if blur else D) @ M  # effective log exposure of each layer, all three at once
        for c in range(3):
            D[..., c] = np.interp(E[..., c], *f0[c])
    return D.astype(np.float64)


def iie_ratios(film, M):
    """Interimage effect of the model on this film: mid-scale gamma of each record under a separation exposure / under white light."""
    f0 = _pre_dir_curves(film, M); h = np.linspace(-1.0, 1.0, 41); W = _develop_dir(np.stack([h] * 3, -1), f0, M, iters=20); out = []
    for c in range(3):
        H = np.full((len(h), 3), -6.0); H[:, c] = h; S = _develop_dir(H, f0, M, iters=20); out.append(float(np.polyfit(h, S[:, c], 1)[0] / np.polyfit(h, W[:, c], 1)[0]))
    return out


class _LUT:
    """f0 resampled on a uniform log-exposure grid (4096 steps over the curve's range, ends held), for fast linear lookup."""
    def __init__(self, xy):
        x, y = xy; self.x0 = float(x[0]); self.dx = float(x[-1] - x[0]) / 4095.0; self.y = np.interp(np.linspace(x[0], x[-1], 4096), x, y).astype(np.float32)
    def __call__(self, e):
        t = np.clip((e - self.x0) / self.dx, 0.0, 4094.999); i = t.astype(np.int32); f = t - i; return self.y[i] * (1 - f) + self.y[i + 1] * f


def _develop_dir_fast(h, f0, M, sig, iters=6):
    """Image path of _develop_dir: float32, OpenCV Gaussian (same sigma, reflected edges), uniform-grid lookup. The per-pixel steps
    run on row strips in threads (same numbers: each strip reads its own rows of the blurred field)."""
    import cv2
    L = [_LUT(f) for f in f0]; h = np.asarray(h, np.float32); M = np.asarray(M, np.float32); D = np.empty_like(h)
    k = int(2 * round(4 * sig) + 1) if sig > 0.3 else 0; sls = _row_strips(*h.shape[:2])

    def look(sl, Db):
        E = h[sl] if Db is None else h[sl] - Db[sl] @ M; d = D[sl]  # effective log exposure of each layer, all three at once
        for c in range(3):
            d[..., c] = L[c](E[..., c])
    _pmap(lambda sl: look(sl, None), sls)
    for _ in range(iters):
        Db = cv2.GaussianBlur(D, (k, k), sig, borderType=cv2.BORDER_REFLECT) if k else D
        _pmap(lambda sl: look(sl, Db), sls)
    return D.astype(np.float64)


def apply_dir_iie(h_log, D_0, D_sub, film, pixel_pitch_um, cfg):
    """Exposure-domain DIR: each layer's developed density releases inhibitor that diffuses (radius cfg.dir_diffusion_radius_um, the
    engine's) and lowers the effective log exposure of every layer by D . M. Neutral exposures reproduce the sheet curves exactly."""
    M = dir_matrix(film) * (float(cfg.eta_dir) / 0.85)  # NegaForge's "Dye separation": eta_dir 0.85 (engine default) = the measured interimage effect
    f0 = _pre_dir_curves(film, M); sig = cfg.dir_diffusion_radius_um / pixel_pitch_um
    D = _develop_dir_fast(h_log, f0, M, sig)
    if D_sub is None:
        return D, None
    ratio = D / np.maximum(D_0, 1e-8); return D, D_sub * ratio[:, :, None, :]


ISO_GRAIN = True  # NegaForge grain (2026-12-05): two-scale dye-cloud grain calibrated to each film's 48 um diffuse RMS per Status M layer
# (data_rebuilt/granularity.json, provenance per film) in place of the engine's stage 5, which gives every film the same grain (~5 RMS green)
NEG_CLOUD_UM = 4.5  # negative dye-cloud scale, `assumption` (as ChromeForge's E-6; literature 1-15 um); clumps and layer correlation: grain_field.py
_GRAN = {}


def film_granularity(film_stock):
    """(rms_net1 R/G/B in density, shape grid, shape per layer) for this film, or None when absent."""
    import json
    from pathlib import Path
    if not _GRAN:
        f = Path(get_db().data_dir) / "granularity.json"
        _GRAN.update(json.loads(f.read_text()) if f.exists() else {"films": {}, "net_density_grid": []})
    e = _GRAN["films"].get(film_stock)
    if e is None:
        return None
    return (np.array([e["rms_net1"][c] for c in "RGB"]) / 1000.0, np.asarray(_GRAN["net_density_grid"], float),
            np.array([e["shape"][c] for c in "RGB"], float))


def status_m_jacobian(film, D_cmy):
    """d(Status M R,G,B)/d(dye density C,M,Y) at D_cmy (3,)."""
    db = get_db(); f = lambda d: -np.log10(np.maximum(_T_neg(np.asarray(d, float)[None, None, :], film)[0, 0] @ db.status_M, 1e-12))
    m0, h = f(D_cmy), 1e-4
    return np.stack([(f(D_cmy + h * np.eye(3)[k]) - m0) / h for k in range(3)], 1)


def iso_grain(D_cmy, D_sub, film, pixel_pitch_um, cfg):
    """Two-scale dye-cloud grain on the negative's dye densities, calibrated so a flat neutral patch at net density 1.0 reads each
    film's sheet RMS per Status M layer through the 48 um aperture (granularity.py meter); sigma follows the sheet's sigma(D_net) shape
    per layer. Falls back to the engine's stage 5 for a film without granularity data."""
    import grain_field
    g = film_granularity(cfg.film_stock)
    if g is None:
        return P.apply_stage5_stochastic_grain(D_cmy, D_sub, film, pixel_pitch_um, cfg)
    target, grid, shape = g
    # neutral reference: dye densities whose Status M net density is 1.0 on every layer (solve 3x3, two Newton steps)
    db = get_db(); dmin = -np.log10(np.maximum(_T_neg(np.zeros((1, 1, 3)), film)[0, 0] @ db.status_M, 1e-12))
    d = np.ones(3)
    for _ in range(3):
        m = -np.log10(np.maximum(_T_neg(d[None, None, :], film)[0, 0] @ db.status_M, 1e-12)) - dmin
        d = np.maximum(d + np.linalg.solve(status_m_jacobian(film, d), 1.0 - m), 0.05)
    J = status_m_jacobian(film, d)
    gain, rho = grain_field.two_scale_calibration(NEG_CLOUD_UM, pixel_pitch_um)
    Rho = np.full((3, 3), rho); np.fill_diagonal(Rho, 1.0)
    s = target / np.diag(J)
    for _ in range(20):  # per-dye sigma so that diag(J S Rho S J^T) = target^2
        C = J @ (np.outer(s, s) * Rho) @ J.T; s = s * target / np.sqrt(np.diag(C))
    rng = np.random.default_rng(cfg.grain_seed); out = np.empty_like(D_cmy)
    for k, n in enumerate(grain_field.two_scale(D_cmy.shape[:2], 3, NEG_CLOUD_UM, pixel_pitch_um, rng)):  # noise drawn in order (same seed, same fields)
        def run(sl, k=k, n=n):  # per pixel, row strips on threads
            Dk = D_cmy[sl, :, k]
            sig = (s[k] * gain) * np.interp(Dk * J[k, k], grid, shape[k])  # local net density of the layer ~ its dye density x d(StatusM)/d(dye)
            out[sl, :, k] = np.maximum(Dk + sig * n[sl], 0.0)
        _pmap(run, _row_strips(*D_cmy.shape[:2]))
    return out


FAST_BLUR = False  # app: OpenCV's separable Gaussian for the engine's blurs (same sigma, reflected edges; float differences only). Off for the baseline check


FFT_SIGMA_PX = 100.0  # from this sigma up, the same truncated kernel and reflected edges are applied by FFT (float64): OpenCV's direct
# convolution costs O(sigma) per pixel, FFT about flat; crossover near sigma 110 (enlarger glare at 37 MP, sigma 573 px: 330 s; by FFT 7 s; equal to OpenCV within 2e-6 relative)


def _fft_blur(a, sigma_px, r):
    """Separable Gaussian of a 2D array a: kernel cv2.getGaussianKernel(2r+1, sigma), edges reflected as cv2.BORDER_REFLECT. Each pass
    runs on column (row) blocks in threads; every 1D transform is the same, so blocks give the same numbers as one call."""
    import cv2, scipy.fft as sf
    g = cv2.getGaussianKernel(2 * r + 1, sigma_px, cv2.CV_64F).ravel(); out = np.asarray(a, np.float64)
    for ax in (0, 1):
        n = out.shape[ax]; L = sf.next_fast_len(n + 2 * r, real=True)  # circular: the kept samples 2r..2r+n-1 see no wrap when L >= n + 2r
        G = sf.rfft(g, L); G = G[:, None] if ax == 0 else G[None, :]; res = np.empty(out.shape, np.float64)

        def run(j, ax=ax, n=n, L=L, G=G, src=out, res=res):
            p = np.pad(src[:, j] if ax == 0 else src[j, :], [(r, r) if i == ax else (0, 0) for i in range(2)], mode="symmetric")
            y = sf.irfft(sf.rfft(p, L, axis=ax) * G, L, axis=ax)
            if ax == 0:
                res[:, j] = y[2 * r:2 * r + n]
            else:
                res[j, :] = y[:, 2 * r:2 * r + n]
        m = out.shape[1 - ax]; _pmap(run, [slice(k, min(k + 256, m)) for k in range(0, m, 256)]); out = res
    return out


def _cv_blur(img, sigma_px):
    import cv2
    if sigma_px <= 0.05:
        return img
    k = int(2 * np.ceil(4 * sigma_px) + 1); r = k // 2
    if sigma_px >= FFT_SIGMA_PX and r < min(img.shape[:2]):
        if img.ndim == 2:
            return _fft_blur(img, sigma_px, r).astype(img.dtype)
        return np.stack([_fft_blur(img[..., c], sigma_px, r) for c in range(img.shape[2])], -1).astype(img.dtype)
    a = np.ascontiguousarray(img, np.float32)
    if a.ndim == 3 and a.shape[2] > 4:
        return np.stack([cv2.GaussianBlur(a[..., c], (k, k), sigma_px, borderType=cv2.BORDER_REFLECT) for c in range(a.shape[2])], -1).astype(img.dtype)
    return cv2.GaussianBlur(a, (k, k), sigma_px, borderType=cv2.BORDER_REFLECT).astype(img.dtype)


def develop_negative(raw_rgb, cfg, spectra=True):
    """Stages 1-6, as `develop_c41_negative`, without whole-picture spectra. Returns the 3-channel results and the
    dye amounts the print stage needs. spectra=False skips stage 6 (light-table view and Status M): the print needs only the dye amounts."""
    if FAST_BLUR and P._gaussian_blur_2d is not _cv_blur:
        P._gaussian_blur_2d = _cv_blur
    H_img, W_img, _ = raw_rgb.shape
    pixel_pitch_um = (cfg.film_format_mm * 1000.0) / float(max(H_img, W_img))
    tier = detect_sensor_tier(cfg.camera_name) if cfg.sensor_tier == "auto" else cfg.sensor_tier
    rgb = raw_rgb; dn = {"enabled": False}; cd = {"enabled": False, "sensor_tier": tier}
    if cfg.enable_raw_denoise:
        rgb, dn = denoise_linear_raw_sensor(rgb, sensor_tier=tier, chroma_strength=cfg.chroma_denoise_strength, luma_strength=cfg.luma_denoise_strength); dn["enabled"] = True
    if cfg.enable_sensor_conditioning:
        rgb, cd = condition_sensor_bitdepth_and_dr(rgb, sensor_tier=tier); cd["enabled"] = True
    lift_kw = dict(camera_name=cfg.camera_name, custom_pca_coeffs=cfg.custom_pca_coeffs, scene_cct=cfg.scene_cct, scene_tint=cfg.scene_tint, wratten_filter=cfg.wratten_filter,
                   film_stock=cfg.film_stock, beta_adaptation=cfg.beta_adaptation, exposure_ev=cfg.exposure_ev, wb_mode=cfg.wb_mode, bridge_mode=cfg.bridge_mode)
    sls, res = _by_strips(lambda sl: lift_raw_to_film_exposure(raw_rgb=rgb[sl], **lift_kw), H_img, W_img)
    H_0 = _join(sls, [r[0] for r in res]); lift = res[0][1]; del res
    film = get_db().load_profile(cfg.film_stock)
    H_s = P.apply_stage2_scatter_and_halation(H_0, pixel_pitch_um, cfg); del H_0
    # sub-layer densities feed only the engine's stage 5 grain (NegaForge's grain reads the layer totals): kept only when it runs
    need_sub = cfg.enable_grain and not (ISO_GRAIN and film_granularity(cfg.film_stock) is not None)
    sls, res = _by_strips(lambda sl, H_s=H_s: (lambda r: (r[0], r[1] if need_sub else None, r[2]))(P.apply_stage3_sublayer_sensitometry(H_s[sl], film, latitude_mode=cfg.latitude_mode)), H_img, W_img)
    del H_s; D_0, h_log = _join(sls, [r[0] for r in res]), _join(sls, [r[2] for r in res]); D_sub = _join(sls, [r[1] for r in res]) if need_sub else None; del res
    if DIR_MODEL == "iie" and cfg.enable_dir_couplers and not cfg.film_stock.startswith(IIE_UNMEASURED):
        D_DIR, D_sub_DIR = apply_dir_iie(h_log, D_0, D_sub, film, pixel_pitch_um, cfg)
    else:  # without sub-layers the engine's stage 4 gets a one-layer view of the totals (its sub-layer output is then unused)
        D_DIR, D_sub_DIR = P.apply_stage4_dir_couplers(D_0, D_sub if need_sub else D_0[:, :, None, :], pixel_pitch_um, cfg)
    if ISO_GRAIN and cfg.enable_grain:
        D_cmy = iso_grain(D_DIR, D_sub_DIR, film, pixel_pitch_um, cfg)
    else:
        D_cmy = P.apply_stage5_stochastic_grain(D_DIR, D_sub_DIR, film, pixel_pitch_um, cfg)
    if not spectra:
        return dict(D_neg_cmy=D_cmy, pixel_pitch_um=pixel_pitch_um, film_stock=cfg.film_stock)
    status_M = np.empty_like(D_cmy); light = np.empty_like(D_cmy); xyz_light = np.empty_like(D_cmy); s6 = None
    for sl in _strips(H_img):
        s6 = P.compute_stage6_negative_spectra_and_densitometry(D_cmy[sl], film)
        status_M[sl] = s6["D_status_M"]; light[sl] = s6["srgb_neg_lighttable"]; xyz_light[sl] = s6["XYZ_neg_lighttable"]
    lat = get_film_latitude_spec(cfg.film_stock)
    return dict(pixel_pitch_um=pixel_pitch_um, sensor_tier=tier, active_bridge_mode=str(lift.get("active_bridge_mode", cfg.bridge_mode)), denoise_diagnostics=dn, sensor_conditioning_diagnostics=cd,
                latitude_mode=cfg.latitude_mode, film_native_latitude_stops=float(lat["total_stops"]), film_latitude_window_ev=(float(lat["ev_toe"]), float(lat["ev_shoulder"])), recommended_print_stock=str(lat["recommended_print_stock"]),
                D_neg_cmy=D_cmy, D_status_M=status_M, D_min_status_M=s6["D_min_status_M"], srgb_neg_lighttable=light, XYZ_neg_lighttable=xyz_light, h_log_exposure=h_log, film_stock=cfg.film_stock, lift_diagnostics=lift)


def _T_neg(D_cmy_strip, film):
    """Same expression as the engine's Stage 6: T = 10^-clip(D_min + D_cmy . eps, 0, 6)."""
    D = np.einsum("...k,lk->...l", D_cmy_strip, film.channel_density) + film.base_density[None, None, :]
    return np.power(10.0, -np.clip(D, 0.0, 6.0))


CALIBRATION_MODE = "gamma_paper"  # one per-channel contrast per paper (shared by all films; film character comes from the films' sheet data only); "gamma" = per film x paper (homogenised films, research only), "off" disables


def load_print_calibration(film_stock, paper_id):
    """NegaForge's fitted print calibration for this film and paper (consensus of spektrafilm and spectral_film_lut, log mean),
    from <data>/calibration/<mode>/<film>__<paper>.json; None when absent or disabled."""
    import json
    from pathlib import Path
    if CALIBRATION_MODE == "off":
        return None
    f = Path(get_db().data_dir) / "calibration" / CALIBRATION_MODE / f"{film_stock}__{paper_id}.json"
    return json.loads(f.read_text()) if f.exists() else None


FILM_CHROMA = True  # per-film chroma gain in paper log exposure (after the paper calibration): gamma_paper is shared by all films and the engine's print calibration boosts some films by name, which squeezed the films' colour spread; this puts each film's chroma back to the consensus (2026-11-15)
_FILM_CHROMA = {}


def film_chroma_gain(film_stock):
    """Gain on the chromatic part (zero-sum about the grey aim) of the paper log exposure for this film, fitted so its mean
    ColorChecker chroma over the RA-4 papers equals the consensus target (research/analysis/negaforge/fit_film_chroma.py). 1 when absent or off."""
    import json
    from pathlib import Path
    if not FILM_CHROMA:
        return 1.0
    if not _FILM_CHROMA:
        f = Path(get_db().data_dir) / "calibration" / "film_chroma.json"
        _FILM_CHROMA.update(json.loads(f.read_text())["gain"] if f.exists() else {"_none": 1.0})
    return float(_FILM_CHROMA.get(film_stock, 1.0))


VIEWING_ADAPTATION = True  # after the print is finished: the eye adapts to its viewing light's white (Bradford to D50) for display; cine prints are lit by the measured Kinoton 75P (user decisions 2026-11-09)
CINE_AIM = "lad"  # "lad": cine prints timed to Kodak LAD; "engine": the engine's L* 50 aim (used when fitting against references timed that way)
CINE_LAD_STATUS_A = {"kodak_2383": (1.09, 1.06, 1.03), "kodak_2393": (1.09, 1.06, 1.03)}  # Kodak LAD aim (H-61 LAD; 2383/2393 sheets), Status A incl. base
_AIM = {}


def lad_timing(film_stock, paper_id):
    """Per film timing offset (log H, R G B) that brings a normally exposed grey of this film to the LAD on this cine print film,
    as a lab times each negative to LAD (fitted by research/analysis/negaforge/cine_lad_timing.py). Zero when absent."""
    import json
    from pathlib import Path
    if CINE_AIM != "lad":
        return np.zeros(3)
    f = Path(get_db().data_dir) / "calibration" / "lad_timing" / f"{film_stock}__{paper_id}.json"
    return np.asarray(json.loads(f.read_text())["dh"], float) if f.exists() else np.zeros(3)


def paper_aim(paper):
    """Paper log exposure (R, G, B) that a normally exposed grey negative is timed to. Cine print films: Kodak's Laboratory Aim
    Density, Status A 1.09/1.06/1.03 (user decision 2026-11-09). Photo papers: the engine's own aim (neutral L* 50 under D50)."""
    if paper.stock not in CINE_LAD_STATUS_A or CINE_AIM != "lad":
        return P._get_paper_neutral_aim_log_exposure(paper)
    if paper.stock not in _AIM:
        import scipy.optimize
        P._get_paper_neutral_aim_log_exposure(paper)  # keeps the engine's slope cache filled
        db = get_db(); target = np.array(CINE_LAD_STATUS_A[paper.stock])
        def res(h):
            d = np.array([np.interp(h[k], paper.log_exposure, paper.density_curves[:, k]) for k in range(3)])
            T = np.power(10.0, -(paper.base_density + paper.channel_density @ d)); return -np.log10(np.maximum(T @ db.status_A, 1e-8)) - target
        _AIM[paper.stock] = scipy.optimize.least_squares(res, P._get_paper_neutral_aim_log_exposure(paper), bounds=(-1.4, 1.4)).x
    return _AIM[paper.stock]


def print_negative(neg, film_stock, print_cfg, calib=None):
    """Stage 7 as `apply_stage7_darkroom_ra4_print`, with the negative's spectrum rebuilt per strip from its dye amounts."""
    db = get_db(); film = db.load_profile(film_stock); D_cmy = neg["D_neg_cmy"]; Hh, Ww, _ = D_cmy.shape
    total_ev = float(print_cfg.exposure_slide_ev) + float(print_cfg.print_exposure_ev)
    f_Y = float(print_cfg.yellow_slide_cc) + float(print_cfg.ymc_filters[0]); f_M = float(print_cfg.magenta_slide_cc) + float(print_cfg.ymc_filters[1]); f_C = float(print_cfg.cyan_slide_cc) + float(print_cfg.ymc_filters[2])
    d_mid = np.array([np.interp(0.0, film.log_exposure, film.density_curves[:, ch]) for ch in range(3)])
    T_mid = np.power(10.0, -(film.base_density + film.channel_density @ d_mid))
    if print_cfg.output_mode in {"noritsu_hs1800", "frontier_sp3000", "prolab_flat"}:  # the scanner path is per pixel: the engine's own function per strip
        keys = ("H_paper", "h_paper_log", "D_print_cmy", "D_status_A", "XYZ_print", "srgb_print_linear", "srgb_print_display"); out = {k: np.empty_like(D_cmy) for k in keys}; r = None
        for sl in _strips(Hh):
            r = P._evaluate_lab_scanner_pipeline(T_neg_spectral=_T_neg(D_cmy[sl], film), T_mid_neg_spec=T_mid, film_prof=film, print_cfg=print_cfg, total_ev=total_ev, f_Y=f_Y, f_M=f_M, f_C=f_C)
            for k in keys:
                out[k][sl] = r[k]
        out.update(D_min_status_A=r["D_min_status_A"], active_darkroom_sliders=r["active_darkroom_sliders"]); return out
    st = print_setup(film_stock, print_cfg)
    H_paper = print_glare(print_exposure(D_cmy, st, print_cfg), print_cfg)
    return print_from_exposure(H_paper, st, print_cfg, calib=calib)


def print_setup(film_stock, print_cfg):
    """Everything the optical print needs that does not depend on the picture: paper, locked light, enlarger spectral weights."""
    db = get_db(); film = db.load_profile(film_stock)
    total_ev = float(print_cfg.exposure_slide_ev) + float(print_cfg.print_exposure_ev)
    f_Y = float(print_cfg.yellow_slide_cc) + float(print_cfg.ymc_filters[0]); f_M = float(print_cfg.magenta_slide_cc) + float(print_cfg.ymc_filters[1]); f_C = float(print_cfg.cyan_slide_cc) + float(print_cfg.ymc_filters[2])
    d_mid = np.array([np.interp(0.0, film.log_exposure, film.density_curves[:, ch]) for ch in range(3)])
    T_mid = np.power(10.0, -(film.base_density + film.channel_density @ d_mid))
    recommended = get_recommended_print_stock(film_stock)
    paper_id = recommended if print_cfg.print_stock in {"recommended", "auto", ""} else print_cfg.print_stock
    paper = db.load_profile(paper_id); locked = get_locked_paper_light_source(paper_id)
    if print_cfg.output_mode == "laser_ra4":
        light = "laser_rgb_465_532_638"
    elif print_cfg.output_mode == "optical_ra4" and not print_cfg.lock_optimal_light_source:
        light = "optical_halogen_3200K"
    elif print_cfg.output_mode == "optical_ra4" and paper_id not in {"kodak_2383", "kodak_2393"}:
        light = "optical_halogen_3200K"
    else:
        light = locked["light_source_id"]
    if light == "laser_rgb_465_532_638":
        S_raw = P._build_narrowband_laser_passbands(db.wavelengths); I_enl = np.ones_like(db.wavelengths)
    elif light == "cine_bell_howell_rgb":
        S_raw = P._build_cine_bell_howell_passbands(db.wavelengths); I_enl = np.ones_like(db.wavelengths)
    else:
        S_raw = np.power(10.0, np.nan_to_num(paper.log_sensitivity, nan=-12.0)); I_enl = db.get_standard_illuminant(print_cfg.enlarger_illuminant)
    ref = np.sum(S_raw * ((I_enl * T_mid) if print_cfg.auto_neutral_timing else I_enl)[:, None], axis=0); S_paper = S_raw / np.maximum(ref[None, :], 1e-12)
    if light in {"laser_rgb_465_532_638", "cine_bell_howell_rgb"}:
        W_enl = S_paper * (2.0 ** total_ev)
        gains = np.power(10.0, -np.array([f_C, f_M, f_Y], dtype=np.float64) * 0.008)
        if print_cfg.preserve_exposure_on_color_tweak:
            gains = gains / max(float(np.dot([0.2126, 0.7152, 0.0722], gains)), 1e-8)
    else:
        A = -np.log10(np.clip(db.dichroic_filters, 1e-4, 1.0)); I_f = I_enl * np.power(10.0, -(f_C * A[:, 0] + f_M * A[:, 1] + f_Y * A[:, 2]) / 100.0)
        if print_cfg.preserve_exposure_on_color_tweak and (abs(f_Y) > 1e-6 or abs(f_M) > 1e-6 or abs(f_C) > 1e-6):
            mid = np.sum(S_paper * (I_f * T_mid)[:, None], axis=0); I_f = I_f / max(float(np.dot([0.2126, 0.7152, 0.0722], mid)), 1e-8)
        W_enl = S_paper * I_f[:, None] * (2.0 ** total_ev); gains = None
    return dict(film_stock=film_stock, film=film, paper=paper, paper_id=paper_id, recommended=recommended, locked=locked, light=light, S_raw=S_raw, W_enl=W_enl, gains=gains, total_ev=total_ev, f_Y=f_Y, f_M=f_M, f_C=f_C)


def print_exposure(D_cmy, st, print_cfg):
    """Paper exposure (linear, R G B) of each pixel from the negative's dye amounts. Per pixel. D_cmy: (H, W, 3)."""
    H_paper = np.empty_like(D_cmy)
    for sl in _strips(D_cmy.shape[0]):
        H_paper[sl] = np.einsum("...l,lk->...k", _T_neg(D_cmy[sl], st["film"]), st["W_enl"])
    if st["gains"] is not None:
        H_paper = H_paper * st["gains"][None, None, :]
    if print_cfg.use_printer_points:
        H_paper = H_paper * np.power(10.0, 0.025 * (np.array(print_cfg.printer_points_rgb) - 25.0))[None, None, :]
    return H_paper


def print_glare(H_paper, print_cfg):
    """Enlarger lens and paper glare: the print stage's one spatial step (whole picture)."""
    if print_cfg.glare_amount > 0.0:
        Hh, Ww = H_paper.shape[:2]; g = float(np.clip(print_cfg.glare_amount, 0.0, 0.25))
        H_paper = (1.0 - g) * H_paper + g * P._gaussian_blur_2d(H_paper, max(Hh, Ww) * print_cfg.glare_radius_fraction)
    return H_paper


def print_from_exposure(H_paper, st, print_cfg, calib=None, grade=None):
    """Paper exposure -> timing, calibration, grade (NegaForge's grading tools act here, in paper log exposure about the grey aim and
    before the paper curve, so a grade is always printed through the real paper) -> paper dyes -> viewed colour. Per pixel."""
    db = get_db(); film, paper, paper_id, light, film_stock = st["film"], st["paper"], st["paper_id"], st["light"], st["film_stock"]
    if print_cfg.preflash_exposure > 0.0:
        H_paper = H_paper + float(print_cfg.preflash_exposure)
    h = np.log10(np.maximum(H_paper, 1e-10)) * float(print_cfg.print_gamma)
    if print_cfg.wide_latitude_print_calibration:
        h = P._apply_wide_latitude_print_calibration(h_paper_log=h, film_prof=film, paper_prof=paper, light_source_id=light, S_paper_raw=st["S_raw"])
    c0 = paper_aim(paper) + lad_timing(film_stock, paper_id)
    if print_cfg.auto_neutral_timing:
        h = h + c0[None, None, :]
    if calib is None:
        calib = load_print_calibration(film_stock, paper_id)
    if calib is not None:  # NegaForge calibration for this paper: per-channel contrast (optionally mixing, offset) in paper log exposure about the grey aim
        A = np.asarray(calib["A"], float); b = np.asarray(calib["b"], float)
        h = (h - c0) @ A.T + c0 + b
    k = film_chroma_gain(film_stock)
    if k != 1.0:  # neutral axis untouched: only the difference of each channel from the three-channel mean is scaled
        d = h - c0; m = d.mean(-1, keepdims=True); h = c0 + m + k * (d - m)
    if grade is not None:
        h = grade(h, c0)
    D_print = np.zeros_like(h)
    for ch in range(3):
        D_print[..., ch] = np.interp(h[..., ch].ravel(), paper.log_exposure, paper.density_curves[:, ch]).reshape(h.shape[:2])
    I_v = db.get_standard_illuminant(paper.viewing_illuminant); W_xyz = (I_v[:, None] * db.cie_xyz_cmfs) / np.sum(I_v * db.cie_xyz_cmfs[:, 1])
    XYZ = np.empty_like(D_print); status_A = np.empty_like(D_print)
    for sl in _strips(D_print.shape[0]):
        T = np.power(10.0, -np.clip(np.einsum("...k,lk->...l", D_print[sl], paper.channel_density) + paper.base_density[None, None, :], 0.0, 6.0))
        status_A[sl] = -np.log10(np.maximum(np.einsum("...l,lk->...k", T, db.status_A), 1e-8)); XYZ[sl] = np.einsum("...l,lk->...k", T, W_xyz)
    d50 = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]
    if VIEWING_ADAPTATION and paper.viewing_illuminant != "D50":  # after the print is finished: the eye adapts to its viewing light's white (Bradford)
        Wv = (I_v @ db.cie_xyz_cmfs) / np.sum(I_v * db.cie_xyz_cmfs[:, 1]); XYZ = colour.adaptation.chromatic_adaptation_VonKries(XYZ, Wv, colour.xy_to_XYZ(d50), "Bradford")
    lin = colour.XYZ_to_RGB(XYZ, colourspace=colour.RGB_COLOURSPACES["sRGB"], illuminant=d50, chromatic_adaptation_transform="Bradford", apply_cctf_encoding=False)
    return dict(H_paper=H_paper, h_paper_log=h, D_print_cmy=D_print, D_status_A=status_A, D_min_status_A=-np.log10(np.maximum(np.power(10.0, -paper.base_density) @ db.status_A, 1e-8)), XYZ_print=XYZ,
                srgb_print_linear=np.clip(lin, 0.0, 1.0), srgb_print_display=colour.cctf_encoding(np.clip(lin, 0.0, 1.0), function="sRGB"), resolved_print_stock=paper_id, recommended_print_stock=st["recommended"],
                locked_light_source_id=light, locked_light_source_name=st["locked"]["light_source_name"],
                active_darkroom_sliders=dict(output_mode=print_cfg.output_mode, print_stock=paper_id, locked_light_source=light, exposure_slide_ev=st["total_ev"], yellow_slide_cc=st["f_Y"], magenta_slide_cc=st["f_M"], cyan_slide_cc=st["f_C"]))


def use_measured_camera_curves():
    """Make the engine use a camera's measured spectral sensitivity instead of its 2-component PCA approximation, for cameras that
    have measured curves (the PCA misses colour ratios by 2-11 % on the ColorChecker for the database's cameras). The engine's code
    is unchanged: its database answers with the measured curves. Call once at start-up, before any rendering (the engine caches its
    spectral tables by camera name, so the two kinds must not be mixed in one process)."""
    import dispe_engine.spectral_data as SD
    if getattr(SD.SpectralDatabase.get_camera_sensitivity, "_measured", False):
        return
    orig = SD.SpectralDatabase.get_camera_sensitivity
    def measured(self, camera_name="Nikon_D700", use_pca_reconstruction=True, custom_pca_coeffs=None):
        if custom_pca_coeffs is None and camera_name in self.cam_db["cameras"]:
            C, coeffs = orig(self, camera_name, use_pca_reconstruction=False, custom_pca_coeffs=None)
            return C / np.maximum(C.max(0, keepdims=True), 1e-12), coeffs
        return orig(self, camera_name, use_pca_reconstruction, custom_pca_coeffs)
    measured._measured = True; SD.SpectralDatabase.get_camera_sensitivity = measured
