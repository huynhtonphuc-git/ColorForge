"""ChromeForge studio engine (slide film emulation): the five engines behind the GUI, with per-stage caching so sliders stay interactive.

  1 Input Adapt  file -> CF-Scene + capture report + routing plan (ingest.py, route.py)              slow, cached per file
  2 Physics      scene -> film layer log exposure: spectral exposure, emulsion optics + first-developer PDE (interimage, adjacency),
                 Bayesian grey offsets, physical grain (ChromeForge v2)                               ~10 s, cached per settings
  3 Color        log H -> dyes -> viewing condition (3D LUT on the GPU; projector and scanner on the CPU), constant-hue Oklab gamut mapping in P3
  4 Calibrate    exposure, white balance, tint and colour wheels as log-exposure offsets; contrast, saturation, vibrance on the display  fast
  5 Output       full resolution; Ultra HDR JPEG, JPEG, JPEG XL or linear DNG

Exposure and white balance are gains on the light reaching the film, so in log H they are simple offsets and need no physics re-run.
The cached interimage and acutance were computed at the slider-free exposure: an approximation for large slider moves (assumption).
Preview and export use the same path, so what you see is what you export.
Real Film Texture (switch, off by default): slide-camera metering, the film's dye bleed and grain cloud, the film scanner view, and the image
reduced to the film's own resolution (user decision 2026-11-30, the one exception to output = input resolution). Graded cards keep their
fitted physics; on them the switch only reduces the resolution. Films: Kodachrome 25, 64 and 200, and E-6 slide films, from the makers' sheets.
"""
import gc, hashlib, json, os, threading, time
from collections import OrderedDict
from pathlib import Path

import colour
import cv2
import numpy as np

import acutance
import acutance2
import dye_clouds
import film
import first_developer_pde as pde
import grain
import ingest
import looks
import interimage
import output
import physical_grain
import restore
import route
import scanner_optics
import spectral_exposure
import viewing_optics
import wheels
from cf_dng import srgb_preview

ROOT = Path(__file__).resolve().parents[2]
PREVIEW_SIDE = 1600
PHYSICS_DEFAULTS = dict(film="k14", lens=True, camera_sharp=False, grain=0.5, micro=1.0, clarity=0.0, deblur=True, interimage=0.6, denoise="auto", real_film_texture=False)
FILM_TAG = dict(velvia50legacy="velvia50_legacy", velvia50digital="velvia50_digital", provialegacy="provia_legacy", proviadigital="provia_digital", k14legacy="kodachrome_legacy", k14digital="kodachrome_digital", k14="kodachrome64", k25="kodachrome25", k200="kodachrome200", velvia50="velvia50", velvia100f="velvia100f", provia="provia100f", astia="astia100f", e100="ektachromee100", e100g="ektachromee100g", e100vs="ektachromee100vs", epn="ektachromeepn", e100d="ektachrome100d")
FILM_STOCK = dict(velvia50legacy="velvia_50_sheet", velvia50digital="velvia_50_sheet", provialegacy="provia_100f_sheet", proviadigital="provia_100f_sheet", k14legacy="kodachrome_64", k14digital="kodachrome_64", k14="kodachrome_64", k25="kodachrome_25", k200="kodachrome_200", velvia50="velvia_50_sheet", velvia100f="velvia_100f", provia="provia_100f_sheet", astia="astia_100f", e100="ektachrome_e100", e100g="ektachrome_e100g", e100vs="ektachrome_e100vs", epn="ektachrome_epn", e100d="ektachrome_100d_sheet")
FILM_LOOK = dict(k14legacy="kodachrome_legacy", k14digital="kodachrome_digital", velvia50legacy="velvia50_legacy", velvia50digital="velvia50_digital", provialegacy="provia_legacy", proviadigital="provia_digital")  # graded cards: a film's physics plus a fitted look (looks.py)
FILM_BASE = dict(k14legacy="k14", k14digital="k14", velvia50legacy="velvia50", velvia50digital="velvia50", provialegacy="provia", proviadigital="provia")  # the film under each graded card
LOOK_TEXTURE = dict(k14=dict(micro=0.6, grain=1.0), velvia50=dict(micro=0.6, grain=0.5), provia=dict(micro=0.6, grain=0.5))  # graded cards' starting texture, per base film. Weak fit, so `assumption`
FILM_ACUTANCE = dict(k14legacy=acutance2.KODACHROME_64, k14digital=acutance2.KODACHROME_64, k14=acutance2.KODACHROME_64, k25=acutance2.KODACHROME_25, k200=acutance2.KODACHROME_200)
_PROFILES = ROOT / "data" / "stocks" / "film_physics.json"
FILM_PROFILE = json.loads(_PROFILES.read_text()) if _PROFILES.exists() else {}  # each E-6 card's own defaults, built by film_profiles.py
_BAYES = ROOT / "data" / "chromeforge" / "bayesian_profiles.json"
BAYES_PROFILE = json.loads(_BAYES.read_text()) if _BAYES.exists() else {}  # ChromeForge v2 Proposal D: Bayesian interimage couplings and grey offsets


def pde_profile(film_id):
    """A physics card's profile with its Bayesian couplings (C, p) and grey offset merged in; None for Kodachrome."""
    prof = FILM_PROFILE.get(film_id)
    if prof is None:
        return None
    prof = dict(prof); b = BAYES_PROFILE.get(film_id, {})
    if "C" in b:
        prof["interimage_fit"] = dict(C=b["C"], p=b["p"], provenance=b.get("provenance"))
    if "neutral_offset" in b:
        prof["neutral_offset"] = b["neutral_offset"]
    return prof


def film_defaults(film_id):
    """A card's own starting slider values."""
    base = FILM_BASE.get(film_id, film_id); prof = FILM_PROFILE.get(base); tex = LOOK_TEXTURE[base] if film_id in FILM_LOOK else dict(micro=1.0, grain=0.5)
    ii = (prof.get("interimage_previous", prof["interimage"]) if film_id in FILM_LOOK else prof["interimage"]) if prof else 0.6  # graded cards keep the value their look was fitted with
    if film_id not in FILM_LOOK and "C" in BAYES_PROFILE.get(film_id, {}):
        ii = 1.0  # the slider is the absolute coupling strength; 1.0 = the Bayesian fit as measured
    return dict(interimage=ii, **tex)


def film_acutance(film_id):
    """Each film's edge model, from its own printed MTF. Kodachrome cards keep theirs."""
    if film_id not in FILM_ACUTANCE:
        a = FILM_PROFILE[FILM_BASE.get(film_id, film_id)]["acutance"]; FILM_ACUTANCE[film_id] = dict(acutance2.KODACHROME_64, A=a["A"], K_um=tuple(a["K_um"]), provenance="fitted to the sheet's MTF; other acutance values as Kodachrome 64 = assumption")
    return FILM_ACUTANCE[film_id]
    fit = (json.loads(_MTF_FITS.read_text()) if _MTF_FITS.exists() else {}).get(FILM_STOCK[film_id]); base = acutance2.KODACHROME_64
    FILM_ACUTANCE[film_id] = dict(base, A=fit["A"], K_um=tuple(k * fit["K_scale"] for k in base["K_um"]), provenance=fit["provenance"]) if fit else base
    return FILM_ACUTANCE[film_id]
ADJUST_DEFAULTS = dict(hl_hue=0.0, hl_amt=0.0, mid_hue=0.0, mid_amt=0.0, sh_hue=0.0, sh_amt=0.0, exposure=0.0, temp=0.0, tint=0.0, contrast=0.0, low=0.0, mid=0.0, high=0.0, saturation=0.0, vibrance=0.0, view="lightbox")
VIEWS = {"lightbox": "lightbox", "scan": "projection", "projected": "screen"}  # GUI name -> film.VIEWING key
CPU_VIEWS = ("projector", "scanner")  # ChromeForge v2: 35 mm projector (viewing_optics) and Real Film Texture's film scanner (scanner_optics)
HDR_TOP = 1e4  # gamut top for HDR tables: only negative channels are mapped
ZONES = ((-3.5, 1.6), (-0.5, 1.2), (1.2, 1.0))  # centre and width in stops from 18 % display grey: shadows, mids, highlights
P3_Y = np.array([0.2290, 0.6917, 0.0793], np.float32)
WHEEL_ZONES = dict(highlights=(0.6, 0.35), midtones=(0.0, 0.35), shadows=(-0.9, 0.4))  # colour wheels: centre, width in log10 H about the film's grey (`assumption`, by eye)
WHEEL_SCALE = 0.12  # log10 H at amount 100, as NegaForge's (`assumption`)
MAX_CACHE_BYTES = 6e9
GRAIN_GAIN = 2.0  # user choice: the Film grain slider gives twice its former strength everywhere. Slider 75 on Kodachrome 64 is about 1.5x its sheet RMS, what a half frame gives (24 mm against 36 mm)
PHYSICS_MEMORY = 3  # renders kept per photo, so going back to a film or setting is instant
GREY_AFTER_INTERIMAGE = True  # the card's grey-balance offset is applied after interimage, not before: before, interimage read the offset
# as colour and amplified it into a cast (real ColorChecker, Sony A7 II: E100G greys b* +5.6..+8.0, Velvia 50 a* +7.4; research/analysis/v06/cf_chart_samples.py)
LUT_CACHE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ColorForge" / "lut_cache"


def tone_zones(p3, low=0.0, mid=0.0, high=0.0):
    """Zone contrast, sliders -100..100. Luminance in stops is stretched around each zone's centre with a Gaussian window, and RGB is
    scaled by the luminance ratio so hue and saturation ratios stay. Creative control applied after the film; 0 = untouched."""
    if not (low or mid or high):
        return p3
    Y = np.maximum(p3 @ P3_Y, 1e-5); L = np.log2(Y / 0.18); d = np.zeros_like(L)
    for s, (c, w) in zip((low, mid, high), ZONES):
        if s:
            d += (s / 100 * 0.5) * np.exp(-0.5 * ((L - c) / w) ** 2) * (L - c)
    return p3 * (2.0 ** d)[..., None]


def global_contrast(p3, amount=0.0):
    """Slider -100..100: luminance stops stretched around 18 % display grey by up to +-50 %; RGB scaled, so colour ratios stay."""
    if not amount:
        return p3
    Y = np.maximum(p3 @ P3_Y, 1e-5)
    return p3 * ((Y / 0.18) ** (amount / 100 * 0.5))[..., None]


def saturate(p3, saturation=0.0, vibrance=0.0):
    """Sliders -100..100, luminance kept. Saturation scales all colours equally (-100 = grey, +100 = double). Vibrance scales muted colours
    most and leaves already saturated ones nearly alone. Creative controls after the film; 0 = untouched."""
    if not (saturation or vibrance):
        return p3
    Y = (p3 @ P3_Y)[..., None]; k = np.float32(1 + saturation / 100)
    if vibrance:
        hi = p3.max(-1, keepdims=True); sat = np.clip((hi - p3.min(-1, keepdims=True)) / np.maximum(hi, 1e-5), 0, 1)
        k = k * (1 + (vibrance / 100) * (1 - sat) ** 2)
    return Y + k * (p3 - Y)


def adjust_offsets(adj):
    """Exposure (EV) and white balance sliders as per-layer log10 exposure offsets."""
    return np.log10(film.manual_white(adj.get("temp", 0.0), adj.get("tint", 0.0))) + np.float32(adj.get("exposure", 0.0) * np.log10(2))


class Session:
    def __init__(self, path):
        self.path = Path(path); self.scene = self.rep = None; self.plan = None; self.small = None; self.auto_ev = 0.0; self.exp_rep = None
        self.physics = None; self.logH = None; self.upx = None; self.res = None; self.pde_info = None; self.small_logH = None; self.seconds = {}; self.deblurred = None; self.input_s = 0.0; self.memory = OrderedDict()

    def bytes(self):
        return sum(a.nbytes for a in (self.scene, self.logH, self.small, self.small_logH, self.deblurred) if a is not None) + sum(m["logH"].nbytes + m["small_logH"].nbytes for m in self.memory.values())


class Studio:
    def __init__(self, status=lambda **k: None):
        self.status = status; self.lock = threading.RLock(); self.sessions = OrderedDict(); self.current = None; self.gpu = None; self.dn = None; self.device = "starting"; self.film_data = {}; self.film = None
        t = time.time(); self.use("k14"); self.icc = output.icc_profile("p3", "ColorForge Display P3")
        self.to_p3 = np.linalg.inv(output.rgb_to_xyz(output.SPACES["p3"])) @ np.linalg.inv(output.XYZ_TO_BT2020)
        try:
            if os.environ.get("COLORFORGE_COMPUTE", "").lower() == "cpu":
                raise RuntimeError("COLORFORGE_COMPUTE=cpu")
            import gpu
            gpu.device(); self.gpu = gpu; self.device = gpu.device().cf_name
        except Exception as e:
            self.device = f"CPU ({str(e)[:50]})"
        self.setup_s = round(time.time() - t, 1)

    @staticmethod
    def _key(film_id):
        """Graded cards share a stock but have their own colour tables."""
        return film_id if film_id in FILM_LOOK else FILM_STOCK[film_id]

    def use(self, film_id):
        """Make a film's stock and tables current. Each stock is loaded once and stays loaded."""
        sid = FILM_STOCK[film_id]; key = self._key(film_id)
        if key not in self.film_data:
            self.status(message=f"Loading {sid.replace('_', ' ')}"); st = film.Stock(ROOT / "data" / "stocks" / f"{sid}.cfstock.json"); M, _ = film.fit_exposure_matrix(st, film.daylight(5500))
            self.film_data[key] = dict(stock=st, M=M, off=float(np.log10(10 / st.iso)), v_k=grain.unit_visual_density(st, film.CMF[:, 1], self._lamp(st)), lut_hdr=self._baked(sid, st, "hdr", look=FILM_LOOK.get(film_id)), luts=dict(lightbox=self._baked(sid, st, VIEWS["lightbox"], look=FILM_LOOK.get(film_id))))
        self.film = film_id

    stock = property(lambda self: self.film_data[self._key(self.film)]["stock"])
    M = property(lambda self: self.film_data[self._key(self.film)]["M"])
    off = property(lambda self: self.film_data[self._key(self.film)]["off"])
    v_k = property(lambda self: self.film_data[self._key(self.film)]["v_k"])
    lut_hdr = property(lambda self: self.film_data[self._key(self.film)]["lut_hdr"])
    luts = property(lambda self: self.film_data[self._key(self.film)]["luts"])

    @staticmethod
    def _lamp(st):
        """The viewing light the film's own sheet normalises its dyes to: 3200 K on Kodachrome's E-55, 5000 K on Kodak's E-6 sheets (taken as the same for Fuji: assumption)."""
        return colour.sd_blackbody(3200, film.SHAPE).values if st.process == "K-14" else film.daylight(5000)

    lamp = property(lambda self: self._lamp(self.stock))

    def _baked(self, sid, st, viewing, look=None):
        """A film's colour table, from disk when this stock and this code already made one."""
        h = hashlib.sha1((ROOT / "data" / "stocks" / f"{sid}.cfstock.json").read_bytes() + Path(film.__file__).read_bytes() + viewing.encode() + st.process.encode() + Path(looks.__file__).read_bytes() + (((looks.OUT / f"{look}.json").read_bytes()) if look else b"")).hexdigest()[:16]; p = LUT_CACHE / f"{sid}_{look or 'film'}_{viewing}_0.000_{h}.npz"
        try:
            with np.load(p) as z:
                return dict(grid=(float(z["grid"][0]), float(z["grid"][1]), int(z["grid"][2])), bt709=z["bt709"], bt2020=z["bt2020"])
        except (OSError, KeyError, ValueError):
            lut = film.bake_lut(st, self._lamp(st), viewing=film.VIEWING[viewing], look=looks.load(look) if look else None); LUT_CACHE.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, grid=np.array(lut["grid"], float), bt709=lut["bt709"], bt2020=lut["bt2020"]); tmp.replace(p)
            return lut

    def lut(self, view):
        key = view
        if key not in self.luts:
            self.luts[key] = self._baked(FILM_STOCK[self.film], self.stock, VIEWS[view], look=FILM_LOOK.get(self.film))
        return self.luts[key]

    def _hdr_scale(self, view):
        g = np.full((1, 1, 3), self.off, np.float32); Y = lambda l: float(film.apply_lut_cpu(g, l, "bt2020")[0, 0] @ [0.2627, 0.6780, 0.0593])
        return Y(self.lut(view)) / Y(self.lut_hdr)

    def _denoiser(self):
        """The raw denoise model, loaded on first need. Whether it runs is the shared rule in route.auto_denoiser."""
        if self.dn is None:
            from denoise import RawDenoiser
            self.dn = RawDenoiser("AUTO"); self.dn_backend = self.dn.backend
        return self.dn

    @staticmethod
    def input_key(p):
        """Only the denoiser and lens correction need the file read again."""
        return f"{p['denoise']}-{p.get('lens', True)}"

    def purge(self):
        """Free the pixel data of every open photo. The models and film LUTs stay loaded, so the next photo still opens quickly."""
        self.sessions.clear(); self.current = None; gc.collect()

    # ---- engine 1
    def open(self, path, physics=None):
        path = str(Path(path).resolve()); phys = dict(PHYSICS_DEFAULTS, **(physics or {})); self.use(phys["film"])
        s = self.sessions.get(path)
        if s is None or s.physics is None or self.input_key(s.physics) != self.input_key(phys):
            s = Session(path); t = time.time(); self.status(engine="input", message="Reading the file, denoising raw data")
            s.scene, s.rep = ingest.load_scene(path, lens=phys.get("lens", True), model=self._denoiser if phys["denoise"] == "auto" else None)
            s.plan = route.plan(s.rep); s.auto_ev, s.exp_rep = film.auto_exposure(s.scene, self.stock); s.ev_stock = (FILM_STOCK[phys["film"]], "auto")
            H, W = s.scene.shape[:2]; k = min(1.0, PREVIEW_SIDE / max(H, W))
            s.small = cv2.resize(s.scene, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA); s.input_s = time.time() - t; s.seconds["input"] = round(s.input_s, 1)
        self.sessions[path] = s; self.sessions.move_to_end(path); self.current = s
        if s.physics != phys:
            self.run_physics(s, phys)
        while sum(x.bytes() for x in self.sessions.values()) > MAX_CACHE_BYTES and len(self.sessions) > 1:
            self.sessions.popitem(last=False)
        return s

    def restored_scene(self, s, p, upx):
        """End of engine 1: removal of the measured phone blur. The film sees the result. Cached, so switching is quick."""
        t = time.time(); sc = s.scene; deblur = bool(p["deblur"] and s.rep.get("phone_profile") == "REDMI_TURBO4PRO")
        if deblur:
            if s.deblurred is None:
                self.status(engine="input", message="Removing lens and sensor blur"); s.deblurred = restore.remove_phone_blur(s.scene, upx, acutance2.REDMI_TURBO4PRO)
            sc = s.deblurred
        s.seconds["input"] = round(s.input_s + time.time() - t, 1)
        return sc

    # ---- engine 2
    def texture_on(self, p=None):
        """Real Film Texture applies its full physics on the film cards; on graded cards it only reduces the resolution."""
        p = p or (self.current.physics if self.current else None) or {}
        return bool(p.get("real_film_texture")) and p.get("film") not in FILM_LOOK

    def spectral(self):
        d = self.film_data[self._key(self.film)]
        if "spectral" not in d:
            self.status(message="Spectral exposure table"); d["spectral"] = spectral_exposure.build_table(self.stock)
        return d["spectral"]

    def run_physics(self, s, p):
        self.use(p["film"]); key = json.dumps(p, sort_keys=True)
        if key in s.memory:  # this film and these settings were rendered a moment ago
            m = s.memory[key]; s.memory.move_to_end(key)
            s.logH, s.small_logH, s.auto_ev, s.exp_rep, s.ev_stock, s.upx, s.res, s.pde_info = (m[k] for k in ("logH", "small_logH", "auto_ev", "exp_rep", "ev_stock", "upx", "res", "pde_info"))
            s.physics = dict(p); s.seconds["physics"] = 0.0
            return
        graded = p["film"] in FILM_LOOK; tex = bool(p.get("real_film_texture")); full = tex and not graded; k14 = self.stock.process == "K-14"
        evk = (FILM_STOCK[p["film"]], "slide_meter" if full else "auto")
        if s.ev_stock != evk:  # each film has its own speed and range; Real Film Texture meters like a slide camera
            s.auto_ev, s.exp_rep = scanner_optics.slide_meter_exposure(s.scene, self.stock) if full else film.auto_exposure(s.scene, self.stock); s.ev_stock = evk
        sc = self.restored_scene(s, p, acutance.um_per_px(s.scene.shape)); t = time.time()
        prof = pde_profile(FILM_BASE.get(p["film"], p["film"])) if not graded else FILM_PROFILE.get(FILM_BASE[p["film"]])
        prm = pde.build_params(self.stock, None if k14 else prof, texture=tex, interimage_strength=p["interimage"], micro=p["micro"], camera_sharp=p.get("camera_sharp", False)) if not graded or tex else None
        s.res = None
        if tex:  # Real Film Texture: the image is brought down to what the slide itself resolves (user decision 2026-11-30)
            px, f10 = pde.film_resolution(self.stock, prm if not graded else pde.build_params(self.stock, None if k14 else pde_profile(FILM_BASE[p["film"]]), texture=True))
            H, W = sc.shape[:2]; k = px / max(H, W)
            if k < 1.0:
                self.status(engine="physics", message=f"Reducing to the film's resolution ({px} px)"); sc = cv2.resize(sc, (max(1, round(W * k)), max(1, round(H * k))), interpolation=cv2.INTER_AREA)
            s.res = dict(film_px_long=px, f10_cy_mm=round(f10, 1), input=[H, W], output=list(sc.shape[:2]), reduced=bool(k < 1.0), provenance="engine-profile (green MTF 10 % of the sheet's MTF fit, 36 mm frame)")
        upx = acutance.um_per_px(sc.shape); s.upx = upx; s.pde_info = None
        self.status(engine="physics", message="Interimage, film edge effect and grain")
        if graded:
            logH = self._legacy_physics(sc, p, upx)
        else:
            logH = spectral_exposure.scene_to_logH(sc, self.spectral(), self.stock, s.auto_ev)
            logH, s.pde_info = pde.apply(self.stock, logH, prm, upx)
            if prof and prof.get("neutral_offset") is not None:  # the card's grey balance, after the PDE: its neutral is equal exposure in all layers
                no = prof["neutral_offset"]; logH = logH + np.float32([no[0], 0.0, no[1]])
            logH = self._clarity(logH, p, upx)
            if p["grain"] > 0:  # slider 0.5 = the sheet's RMS
                cu = (prof or {}).get("grain", {}).get("cloud_um", 3.0 if k14 else 5.0)
                if tex:
                    cu = 3.6 if k14 else max(4.4, 1.25 * cu)
                logH = physical_grain.apply(self.stock, logH, upx, self.v_k, cloud_um=cu, strength=GRAIN_GAIN * p["grain"] / 0.5 * (1.10 if tex else 1.0), seed=0)
        s.logH = logH; s.physics = dict(p); H, W = logH.shape[:2]; kk = min(1.0, PREVIEW_SIDE / max(H, W))
        s.small_logH = cv2.resize(logH, (max(1, int(W * kk)), max(1, int(H * kk))), interpolation=cv2.INTER_AREA); s.seconds["physics"] = round(time.time() - t, 1)
        s.memory[key] = dict(logH=s.logH, small_logH=s.small_logH, auto_ev=s.auto_ev, exp_rep=s.exp_rep, ev_stock=s.ev_stock, upx=s.upx, res=s.res, pde_info=s.pde_info)
        while len(s.memory) > PHYSICS_MEMORY:
            s.memory.popitem(last=False)

    @staticmethod
    def _clarity(logH, p, upx):
        if p["clarity"]:  # creative: wide local contrast at 200 um, either way; 0 = pure film
            m = logH.mean(-1); logH = logH + (p["clarity"] * 0.5 * (m - cv2.GaussianBlur(m, (0, 0), 200 / upx)))[..., None]
        return logH

    def _legacy_physics(self, sc, p, upx):
        """Graded cards (fitted looks): the physics their looks were fitted with (3x3 exposure, interimage.py, acutance2, dye clouds)."""
        s = self.current; prof = FILM_PROFILE.get(FILM_BASE[p["film"]])
        logH = film.scene_to_logH(sc * np.float32(2 ** s.auto_ev), self.M, self.stock)
        no = prof.get("neutral_offset_previous", prof["neutral_offset"]) if prof else None; off = np.float32([no[0], 0.0, no[1]]) if prof else None
        if off is not None:  # graded cards were fitted with the old order: offset before interimage
            logH = logH + off
        if p["interimage"] > 0:
            logH, _ = interimage.apply(self.stock, logH, dict(interimage.KODACHROME_64, strength=p["interimage"]), upx)
        logH = self._clarity(logH, p, upx)
        logH, _ = acutance2.apply(self.stock, logH, dict(film_acutance(p["film"]), strength=p["micro"], **(dict(K_um=(0.0, 0.0, 0.0)) if p.get("camera_sharp") else {})), upx)
        if p["grain"] > 0 and prof:
            logH = dye_clouds.apply(self.stock, logH, upx, self.v_k, cloud_um=prof["grain"]["cloud_um"], strength=GRAIN_GAIN * p["grain"] / 0.5, seed=0)
        elif p["grain"] > 0:
            logH, _ = grain.apply(self.stock, logH, dict(grain.KODACHROME_64, rms=self.stock.rms, strength=GRAIN_GAIN * p["grain"]), upx, self.v_k, seed=0)
        return logH

    def view_name(self, adj):
        """The view used: Real Film Texture always shows the scanned slide; otherwise the GUI's view. Graded cards have no projector table
        with their look, so their projector view is the projected-screen table."""
        if self.texture_on():
            return "scanner"
        v = adj.get("view", "lightbox")
        return "projected" if (v == "projector" and self.film in FILM_LOOK) else v

    # ---- engines 3 + 4
    def develop(self, logH, adj, lut=None, upx=None, hdr=False):
        """Display-linear Display P3: calibrate sliders applied, out-of-gamut colours mapped at constant Oklab hue into [0, 1]
        (HDR: only negative channels). upx: the film pitch of logH in um, for the scanner's scatter (default: a whole frame)."""
        v = self.view_name(adj)
        if lut is None and v in CPU_VIEWS:
            return self._optics_develop(logH, adj, v, upx, hdr)
        lut = lut or self.lut(v); delta = adjust_offsets(adj); g = adj.get; top = HDR_TOP if hdr else 1.0
        if self.gpu is not None:
            with self.lock:
                return self.gpu.develop(logH, delta, lut["bt2020"], lut["grid"], self.to_p3, g("low", 0.0), g("mid", 0.0), g("high", 0.0), g("contrast", 0.0), g("saturation", 0.0), g("vibrance", 0.0), output.gamut_scale(), gamut="oklab", gamut_top=top)
        return self.develop_cpu(logH, adj, lut, top)

    def develop_cpu(self, logH, adj, lut=None, top=1.0):
        """CPU reference of the display chain, also the fallback when no GPU is available."""
        lut = lut or self.lut(adj.get("view", "lightbox")); g = adj.get
        rgb = film.apply_lut_cpu(np.asarray(logH + adjust_offsets(adj), np.float32), lut, "bt2020")
        p3 = global_contrast(tone_zones(output.from_bt2020(rgb, "p3"), g("low", 0.0), g("mid", 0.0), g("high", 0.0)), g("contrast", 0.0))
        return output.compress_gamut_constant_hue(saturate(p3, g("saturation", 0.0), g("vibrance", 0.0)), top)

    def _optics_develop(self, logH, adj, v, upx=None, hdr=False):
        """ChromeForge v2 views on the CPU: the film scanner (Real Film Texture) or the 35 mm projector, both through the real dyes, their
        light scatter and CAM16 appearance, then the calibrate sliders and constant-hue gamut mapping."""
        g = adj.get; lh = np.asarray(logH + adjust_offsets(adj), np.float32)
        if v == "scanner":
            p3 = scanner_optics.scan_scatter(scanner_optics.apply_lut(lh, scanner_optics.bake_scanner_lut(self.stock)), self.stock.process, upx or acutance.um_per_px(lh.shape))
        else:
            p3 = viewing_optics.apply_projector_optics(scanner_optics.apply_lut(lh, viewing_optics.bake_viewing_lut(self.stock)))
        p3 = global_contrast(tone_zones(p3, g("low", 0.0), g("mid", 0.0), g("high", 0.0)), g("contrast", 0.0))
        return output.compress_gamut_constant_hue(saturate(p3, g("saturation", 0.0), g("vibrance", 0.0)), HDR_TOP if hdr else 1.0)

    def _jpeg(self, p3, quality=90):
        return output.encode_jpeg(np.clip(p3, 0, 1), quality, self.icc)

    def _graded(self, adj, logH):
        """Colour wheels (Calibrate): each tonal zone pushed toward a hue, as layer log-exposure offsets before the film's dyes, so a grade is
        always rendered through the film's own curves and dyes. More exposure in a layer = less of its dye = more of that light, so a hue
        is added as +v. Zones on the frame's mean log exposure about the film's grey (after the exposure slider)."""
        return wheels.apply(logH, self.off - float(adj.get("exposure", 0.0)) * np.log10(2), adj, WHEEL_ZONES, WHEEL_SCALE)

    def view(self, adj):
        s = self.current; t = time.time(); b = self._jpeg(self.develop(self._graded(adj, s.small_logH), adj)); s.seconds["color"] = round(time.time() - t, 3)
        return b

    def _before(self, img, adj):
        x = srgb_preview(np.ascontiguousarray(img) * np.float32(2 ** s_ev(self.current, adj)) * film.manual_white(adj.get("temp", 0.0), adj.get("tint", 0.0)), 0.0, img.shape[1])
        return output.encode_jpeg(x.astype(np.float32) / 255, 90, None)

    def before(self, adj):
        return self._before(self.current.small, adj)

    def crop(self, adj, x0, y0, w, h, which="film"):
        """1:1 tile from full resolution, source rectangle in pixels. Grain and fine detail are only truly visible here."""
        s = self.current; H, W = s.logH.shape[:2]; w, h = max(1, min(int(w), W, 4096)), max(1, min(int(h), H, 4096))
        x0 = int(np.clip(x0, 0, W - w)); y0 = int(np.clip(y0, 0, H - h))
        if which == "before":
            r = s.scene.shape[0] / H  # > 1 when Real Film Texture reduced the resolution
            if r == 1:
                return self._before(s.scene[y0:y0 + h, x0:x0 + w], adj)
            src = s.scene[int(y0 * r):int((y0 + h) * r), int(x0 * r):int((x0 + w) * r)]
            return self._before(cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA), adj)
        tile = s.logH[y0:y0 + h, x0:x0 + w]; return self._jpeg(self.develop(self._graded(adj, tile), adj, upx=s.upx), 92)

    # ---- engine 5
    def export(self, adj, fmt, out_dir):
        s = self.current; t = time.time(); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        self.status(engine="output", message="Developing at full resolution")
        sdr = self.develop(self._graded(adj, s.logH), adj); stem = f"{s.path.stem}_{FILM_TAG[s.physics['film']]}"
        if fmt == "jpeg":
            p = out_dir / f"{stem}.jpg"; p.write_bytes(output.encode_jpeg(np.clip(sdr, 0, 1), 96, self.icc))
        elif fmt == "jxl":
            p = out_dir / f"{stem}.jxl"; output.write_jxl(np.clip(sdr, 0, 1), p)
        else:
            if self.view_name(adj) in CPU_VIEWS:  # scanner / projector: the same optics, unclipped
                hdr = self.develop(self._graded(adj, s.logH), adj, hdr=True)
            else:
                hdr = self.develop(self._graded(adj, s.logH), adj, self._baked(FILM_STOCK[self.film], self.stock, "hdr", look=FILM_LOOK.get(self.film)), hdr=True) * np.float32(self._hdr_scale(self.view_name(adj)))
            if fmt == "dng":
                p = out_dir / f"{stem}.dng"; output.write_linear_dng(hdr, p)
            else:
                p = out_dir / f"{stem}_hdr.jpg"; output.write_hdr_jpeg(np.clip(sdr, 0, 1), hdr, p)
        rec = dict(file=p.name, source=s.path.name, format=fmt, bytes=p.stat().st_size, shape=list(s.logH.shape), seconds=round(time.time() - t, 1), adjust=adj, physics=s.physics,
                   auto_ev=round(s.auto_ev, 2), exposure_mode=s.ev_stock[1], resolution=s.res, view=self.view_name(adj), plan=s.plan, when=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(out_dir / "history.jsonl", "a", encoding="utf-8") as fh:  # settings of every export, for reproducing it later
            fh.write(json.dumps(rec, default=str) + "\n")
        s.seconds["output"] = rec["seconds"]; rec["path"] = str(p)
        return rec


def s_ev(s, adj):
    return s.auto_ev + adj.get("exposure", 0.0)
