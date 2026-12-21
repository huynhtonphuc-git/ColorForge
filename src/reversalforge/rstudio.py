"""ReversalForge studio engine behind the app and the command line.

  1 Input     raw scan -> camera-native linear RGB (PMRID + luma texture kept), frame crop, orient (cached per file)
  2 Scan      roll calibration (light, base, flat) -> scan densities, dust repair
  3 Roll      roll analysis (adapt.py): film kind, likelihood film ID (film_id.py), white-LED scan light,
              daylight/Planckian locus, joint roll + illuminant grey-line fit
  4 Positive  colour negatives: Adaptive Tri-Chrome (adaptive_trichrome.py), every correction measured on the frame:
              3-colour separation (3D inverse LUT, SNR gated) -> veil floor -> frame light -> grey ridge -> colour
              noise -> meter and tone -> print contrast on luminance. B&W and slide: trichrome.py's frame grey + meter.
  5 Calibrate grading in log exposure about mid grey (NegaForge grade.py)
  6 Output    full resolution, Display P3, dust mask, record in history.jsonl
No AI in the colour or tone path."""
import functools, gc, json, threading, time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import colour

import bridge
from bridge import GR
import scan, invert, dust, frame, adapt, film_id
import adaptive_trichrome as ATC
import trichrome as TC
import output

PREVIEW_SIDE = 1400
NOISE_WIN = 1536   # side of the central full-size window the colour-filter noise is measured on (px; assumption)
DENOISE = dict(max=0.0, high=0.25, medium=0.5, low=0.85, off=1.0, auto=0.25)
SHARPEN = dict(off=0.0, low=0.3, auto=0.5, high=0.9)
SHARPEN_UM = frame.SHARPEN_UM
PHYSICS_DEFAULTS = dict(
    kind="auto", film="auto", denoise="high", sharpen="auto", chroma="auto",
    dust="auto", light_fix="auto", frame="auto", mirror=False, turns=0, angle=0.0, crop=None,
)
# frame: "auto" finds the picture box (sprocket holes or frame edges) and levels the scan's skew; "off" keeps the whole scan.
# Then the user's geometry, on top of either: mirror, quarter turns, a fine straighten angle (degrees, + = counter-clockwise)
# and crop = [x0, y0, x1, y1] as fractions of the turned and straightened picture. Applied before the frame is measured, so
# colour, contrast and the meter see only the picture kept.
ANGLE_MAX = 15.0      # straighten range, degrees either way
CROP_MIN_PX = 64      # smallest crop side, px
ADJUST_DEFAULTS = dict(print_ev=0.0, red=0.0, green=0.0, blue=0.0, view="positive", **GR.DEFAULTS)
KINDS = adapt.KINDS
FORMATS = [
    dict(id="jpeg", name="JPEG", detail="8-bit Display P3, universal"),
    dict(id="jxl", name="JPEG XL", detail="16-bit lossless Display P3"),
    dict(id="tiff", name="TIFF", detail="16-bit Display P3, for printing or archiving"),
]
RAW_EXT = (".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2", ".pef", ".srw")
_TABLES = OrderedDict()


class Session:
    def __init__(self, path):
        self.path = Path(path)
        self.rgb = None
        self.rep = {}
        self.cal = None
        self.Dcam = None
        self.mask = None
        self.dust_rep = None
        self.physics = None
        self.D = None
        self.small_D = None
        self.timing = {}
        self.seconds = {}
        self.input_key = None
        self.box = None
        self.orient = (False, 0)
        self.geo = None
        self.rgb0 = self.Dcam0 = self.mask0 = self.small0 = None
        self.denoise = {}
        self.film = None
        self.tri = None
        self.inversion = {}
        self.scene_small = None   # (frame model, preview scene, colour-filter info), made by Studio._measure


def _serial(fn):
    """The app calls the engine from the worker (open, physics, export) and from page requests (view, crop) at once;
    one frame is rebuilt in place, so its entry points run one at a time."""
    @functools.wraps(fn)
    def run(self, *a, **k):
        with self._lock:
            return fn(self, *a, **k)
    return run


class Studio:
    def __init__(self, status=lambda **k: None):
        self._lock = threading.RLock()
        self.status = status
        self.current = None
        self.sessions = OrderedDict()
        self.dn = None
        self.icc = output.icc_profile("p3", "ColorForge Display P3")

    def _denoiser(self):
        if self.dn is None:
            from denoise import RawDenoiser
            self.dn = RawDenoiser("AUTO")
        return self.dn

    @_serial
    def purge(self):
        self.sessions.clear()
        self.current = None
        gc.collect()

    @_serial
    def open(self, path, physics=None):
        path = str(Path(path).resolve())
        phys = dict(PHYSICS_DEFAULTS, **(physics or {}))
        s = self.sessions.get(path)
        key = (phys["denoise"], phys["dust"], phys["frame"], phys["light_fix"])
        keep = float(DENOISE.get(phys["denoise"], 0.25))
        if s is None or s.input_key != key:
            s = Session(path)
            t = time.time()
            self.status(engine="input", message="Reading the scan" + (", reducing sensor noise" if keep < 1 else ""))
            s.rgb, s.rep, noisy = scan.read_raw(path, self._denoiser() if keep < 1 else None, 1.0, also_noisy=True)
            self.status(engine="input", message="Measuring the light and the film base")
            s.cal = scan.frame_calibration(path, noisy, self.status, light_fix=phys["light_fix"])
            s.Dcam = scan.scan_density(s.rgb, s.cal)
            H, W = s.Dcam.shape[:2]
            sk = s.cal.get("skew", 0.0)
            level = lambda a: a
            if phys["frame"] == "auto" and 0.1 < abs(sk) < 5:
                M = cv2.getRotationMatrix2D((W / 2, H / 2), sk, 1.0)
                level = lambda a: cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                s.Dcam = level(s.Dcam)
                s.rgb = level(s.rgb)
            small_D = cv2.resize(s.Dcam, (800, max(1, int(800 * H / W))), interpolation=cv2.INTER_AREA)
            s.box = (
                (frame.film_box(small_D, (H, W)) if s.cal.get("base_measured") and phys["frame"] == "auto" else None)
                or frame.frame_box(cv2.resize(s.Dcam, (615, max(1, int(615 * H / W))), interpolation=cv2.INTER_AREA), (H, W))
                if phys["frame"] == "auto"
                else (0, H, 0, W)
            )
            if s.cal.get("base_measured") and phys["frame"] == "auto":
                y0, y1, x0, x1 = s.box
                c = frame.trim_edges(s.Dcam[y0:y1, x0:x1])
                s.box = (y0 + c[0], y1 - c[1], x0 + c[2], x1 - c[3])
            y0, y1, x0, x1 = s.box
            s.rgb = np.ascontiguousarray(s.rgb[y0:y1, x0:x1])
            s.Dcam = np.ascontiguousarray(s.Dcam[y0:y1, x0:x1])
            s.neutral = 0.0 if s.cal.get("base_measured") else self._neutral(s.Dcam)
            s.Dcam += np.float32(s.neutral)
            Dn = s.Dcam if keep >= 1 else np.ascontiguousarray(level(scan.scan_density(noisy, s.cal))[y0:y1, x0:x1]) + np.float32(s.neutral)
            del noisy
            if Dn is not s.Dcam and keep > 0:
                s.Dcam += np.float32(keep) * np.nan_to_num((Dn - s.Dcam).mean(-1, keepdims=True), nan=0.0, posinf=0.0, neginf=0.0)
            s.denoise = dict(pmrid_strength=1.0 if keep < 1 else 0.0, luma_texture_kept=keep, provenance="assumption")
            if phys["dust"] == "auto":
                self.status(engine="input", message="Finding dust and scratches")
                s.mask, s.dust_rep = dust.detect_fast(Dn, passes=("dust", "hair", "scratch"))
                if Dn is not s.Dcam:
                    m2, r2 = dust.detect_fast(s.Dcam, passes=("flat",), sigma_report=False)
                    s.mask |= m2
                    s.dust_rep["flat_specks"] = r2["flat_specks"]
                    s.dust_rep["pixels_pct"] = round(float(s.mask.mean() * 100), 4)
                s.Dcam = dust.repair(s.Dcam, s.mask)
            else:
                s.mask = np.zeros(s.Dcam.shape[:2], np.uint8)
                s.dust_rep = dict(specks=0, scratches=0, pixels_pct=0.0, method="off")

            s.input_key = key
            s.rgb0, s.Dcam0, s.mask0 = s.rgb, s.Dcam, s.mask   # the framed scan; the user's geometry is cut from it
            s.small0 = None
            s.geo = None
            s.seconds["input"] = round(time.time() - t, 1)
        phys["angle"] = float(np.clip(float(phys.get("angle") or 0.0), -ANGLE_MAX, ANGLE_MAX))
        phys["turns"] = int(phys["turns"]) % 4
        phys["mirror"] = bool(phys["mirror"])
        phys["crop"] = self._crop_box(phys.get("crop"))
        want = (phys["mirror"], phys["turns"], round(phys["angle"], 2), phys["crop"])
        if s.geo != want:
            s.rgb, s.Dcam, s.mask = (self._geometry(a, want, k == "mask") for k, a in (("rgb", s.rgb0), ("Dcam", s.Dcam0), ("mask", s.mask0)))
            s.geo = want
            s.orient = want[:2]
            s.physics = None
        self.sessions[path] = s
        self.sessions.move_to_end(path)
        self.current = s
        while len(self.sessions) > 2:
            self.sessions.popitem(last=False)
        if s.physics != phys:
            self.run_physics(s, phys)
        return s

    @staticmethod
    def _crop_box(c):
        """User crop as a tuple of fractions (x0, y0, x1, y1), or None for the whole picture."""
        if not c:
            return None
        x0, y0, x1, y1 = (float(np.clip(float(v), 0.0, 1.0)) for v in c)
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        if x0 <= 1e-4 and y0 <= 1e-4 and x1 >= 1 - 1e-4 and y1 >= 1 - 1e-4:
            return None
        return tuple(round(v, 5) for v in (x0, y0, x1, y1))

    @staticmethod
    def _geometry(a, geo, nearest=False):
        """Mirror, quarter turns, straighten (same canvas, edges repeated), then crop."""
        if a is None:
            return None
        mirror, turns, angle, crop = geo
        a = frame.orient(a, mirror, turns)
        if abs(angle) > 1e-3:
            h, w = a.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if crop:
            h, w = a.shape[:2]
            x0, x1 = int(round(crop[0] * w)), int(round(crop[2] * w))
            y0, y1 = int(round(crop[1] * h)), int(round(crop[3] * h))
            x1, y1 = min(w, max(x1, x0 + CROP_MIN_PX)), min(h, max(y1, y0 + CROP_MIN_PX))
            x0, y0 = max(0, x1 - max(x1 - x0, CROP_MIN_PX)), max(0, y1 - max(y1 - y0, CROP_MIN_PX))
            a = a[y0:y1, x0:x1]
        return np.ascontiguousarray(a)

    def frame_view(self, mirror=False, turns=0, angle=0.0, side=1400):
        """For cropping in the app: the framed scan, turned and straightened but not cropped, as a quick rough positive
        (each record's density stretched between its 1st and 99th percentile; for framing only, not the colour engine)."""
        s = self.current
        if s.small0 is None:
            H, W = s.Dcam0.shape[:2]
            k = min(1.0, side / max(H, W))
            s.small0 = cv2.resize(s.Dcam0, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA)
        D = self._geometry(s.small0, (bool(mirror), int(turns) % 4, float(np.clip(angle, -ANGLE_MAX, ANGLE_MAX)), None))
        h, w = D.shape[:2]
        c = D[h // 10:h - h // 10, w // 10:w - w // 10].reshape(-1, 3)
        c = c[np.isfinite(c).all(-1)]
        lo, hi = (np.percentile(c, 1, axis=0), np.percentile(c, 99, axis=0)) if c.size else (np.zeros(3), np.ones(3))
        x = np.clip((np.nan_to_num(D) - lo) / np.maximum(hi - lo, 1e-3), 0, 1)
        if (s.tri or {}).get("kind") == "slide":   # a slide's density falls with scene light; a negative's rises
            x = 1.0 - x
        return output.encode_jpeg((x ** 2.2).astype(np.float32), 88, None)

    @staticmethod
    def _neutral(Dcam):
        H, W = Dcam.shape[:2]
        c = Dcam[H // 10:-H // 10, W // 10:-W // 10].mean(-1)
        c = c[np.isfinite(c)]
        return float(max(0.0, -np.percentile(c, 0.1))) if c.size else 0.0

    def _table(self, s, film, light_model="white_led"):
        light = tuple(np.round(np.asarray(s.cal["light_centre"]) / s.cal["light_centre"][1], 3))
        key = (s.rep.get("model"), film, light, light_model)
        if key not in _TABLES:
            ssf, prov = invert.camera_ssf(s.rep.get("model"))
            I, lfit = invert.fit_light(ssf, s.cal["light_centre"], model=light_model)
            inv = invert.Inverter(film, ssf, I)
            lut = inv.build_inverse_lut(n=21, d_max=3.0, reg=TC.NL_REG, dir_strength=TC.DIR_STRENGTH)
            locus = invert.build_illuminant_locus(film)
            _TABLES[key] = dict(inv=inv, lut=lut, locus=locus, camera=prov, light=lfit)
            while len(_TABLES) > 6:
                _TABLES.popitem(last=False)
        return _TABLES[key]

    def run_physics(self, s, p):
        t = time.time()
        self.status(engine="physics", message="Reading the roll's grey line and film profile")
        roll = adapt.analyse(s.path, s.input_key[3] if s.input_key else "auto", self.status)
        kind = roll["kind"] if p.get("kind", "auto") == "auto" else p["kind"]
        auto_film = roll.get("film_id", {}).get("film_id", adapt.FILM_FOR[kind])
        # Auto-detect ECN-2 cross-processed cinema stock (e.g. Roll 0390: Vision3 50D in C-41)
        # (its dye matrix) without altering standard C-41 rolls
        prelim_line = adapt.grey_line(roll, 0.53)
        xpro = film_id.detect_cinema_xpro(roll["base_T"], prelim_line.get("kink_rms", 0.0), kind=kind)
        if p["film"] == "auto":
            s.film = xpro["recommended_film"] if xpro["is_cinema_xpro"] else auto_film
        else:
            s.film = p["film"]
        tb = self._table(s, s.film, light_model=roll.get("light_model", "white_led"))
        gamma = TC.sheet_line(tb["inv"], bridge.db().load_profile(s.film))[1]
        line = adapt.grey_line(roll, gamma)
        M = TC.matrix(tb["inv"]) if kind in ("colour_negative", "clear_negative") else np.eye(3, dtype=np.float32)

        D = s.Dcam
        if kind == "slide":
            clear = np.asarray(roll["measures"].get("slide_clear", [0.0] * 3), np.float32) if roll["kind"] == "slide" else np.zeros(3, np.float32)
            D = D - np.log10(np.maximum(np.asarray(s.cal["base_T"], np.float32), 1e-6)) - clear
        elif not s.cal.get("base_measured") and kind in ("colour_negative", "clear_negative"):
            # Re-anchor noisy per-frame rebate base_T to roll median, subtract true roll-wide
            # plastic-base/fog D_min, and skip per-frame channel realignment so roll WB stays pure.
            D = TC.reanchor_base(D, s.cal["base_T"], roll["base_T"])
            d_min = np.asarray(roll.get("d_min_roll", [0.0, 0.0, 0.0]), np.float32)
            D = D - d_min
            D, _ = TC.anchor_black_floor(D, base_measured=False, roll_dmin_applied=True)
        if p.get("chroma", "auto") == "auto" and kind == "slide":   # colour negatives: Adaptive Tri-Chrome's own colour noise filter
            self.status(engine="physics", message="Reducing colour noise (um-scale, density-aware)")
            D = frame.chroma_clean(D, density_aware=True)
        amt = float(SHARPEN.get(p.get("sharpen", "auto"), 0.5))
        if amt > 0:
            D = frame.sharpen_neutral(D, amt, sigma_um=SHARPEN_UM)

        s.D = D
        H, W = D.shape[:2]
        k = min(1.0, PREVIEW_SIDE / max(H, W))
        s.small_D = cv2.resize(D, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA)

        # Estimate scan density noise sigma for SNR-gated nonlinear separation
        Y_s = s.small_D.mean(-1)
        noise_sig = float(np.clip(1.4826 * np.median(np.abs(Y_s - cv2.GaussianBlur(Y_s, (0, 0), 1.5))), 0.005, 0.04))

        s.tri = dict(
            kind=kind, xpro=xpro, M=M, inv=tb["inv"], lut=tb["lut"], locus=tb["locus"],
            grey=line, gamma=gamma, noise_sigma=noise_sig,
        )
        s.inversion = dict(
            engine="adaptive_trichrome",
            cinema_xpro=xpro,
            camera=tb["camera"],
            light=tb["light"],
            kind=kind,
            kind_source="roll" if p.get("kind", "auto") == "auto" else "set by user",
            film=s.film,
            film_id=roll.get("film_id", {}),
            measures=roll["measures"],
            frames=len(roll["frames"]),
            sun=np.round(roll["sun"], 3).tolist(),
            sun_source=roll["sun_source"],
            grey_line=dict(
                gamma=np.round(line["gamma"], 4).tolist(),
                speed=np.round(line["speed"], 4).tolist(),
                rms=round(line["rms"], 4),
                confidence=line.get("confidence", 0.5),
                coverage_bands=line.get("coverage_bands", 0),
                illum_spread=line.get("illum_spread", 0.0),
            ),
            sep=dict(mode="nonlinear_3d_lut", strength=TC.SEP_STRENGTH, dir_strength=TC.DIR_STRENGTH, reg=TC.NL_REG, noise_sigma=round(noise_sig, 4)),
        )
        s.physics = dict(p)
        s.timing = {}
        s.seconds["physics"] = round(time.time() - t, 1)

    def _separate(self, tr, D, eff_sep=TC.SEP_STRENGTH):
        if tr["kind"] in ("colour_negative", "clear_negative"):
            return TC.separate_nonlinear(D, tr["inv"], tr["lut"], tr["grey"], sep_strength=eff_sep, noise_sigma=tr["noise_sigma"])
        return TC.separate(D, tr["M"], tr["grey"])

    def _trichrome(self, s, D, adj, region=None):
        tr = s.tri
        kind = tr["kind"]
        pts = np.array([adj.get(k, 0.0) for k in ("red", "green", "blue")], np.float32)
        gain = np.float32(2.0 ** -float(adj.get("print_ev", 0.0))) * (10.0 ** (-0.025 * pts)).astype(np.float32)
        self._measure(s)
        if kind in ("colour_negative", "clear_negative"):
            return self._adaptive(s, D, adj, gain, region)
        tm = s.timing["tri"]
        E = self._separate(tr, D, eff_sep=tm.get("eff_sep", TC.SEP_STRENGTH))
        if kind == "slide":
            H = 10.0 ** -np.minimum(E, 4.0) * gain
        else:
            H = TC.expose(self._mono(E, kind), tr["gamma"]) * gain
        H = self._grade(H, adj, tm["ev"] if kind != "slide" else 1.0)
        if kind == "slide":
            return np.clip(H, 0, 1).astype(np.float32)
        return TC.render(H, tm)

    def _measure(self, s):
        """The frame's measurements, made once on the preview. They do not depend on the print controls, so an export
        or a crop needs only these, not a preview render first."""
        if "tri" in s.timing:
            return
        tr = s.tri; kind = tr["kind"]
        q = TC.assess_frame_quality(s.small_D)
        if kind in ("colour_negative", "clear_negative"):  # Adaptive Tri-Chrome: the frame model
            chroma = s.physics.get("chroma", "auto") == "auto"
            eff = 0.0 if not q["recoverable"] else TC.SEP_STRENGTH
            H0 = TC.expose(self._separate(tr, s.small_D, eff), tr["gamma"])
            m = ATC.FrameModel(H0, tr["locus"]["axis"])
            S = m.scene(H0)
            del H0
            lv = ATC.chroma_levels(S)
            S, ci = ATC.chroma_denoise(S, frame.px_per_um(s.small_D.shape), levels=lv) if chroma else (np.maximum(S, 0), None)
            rng = ATC.contrast_range(S)
            s.frame_model = m
            s.scene_small = (m, S, ci)   # the preview's scene after the colour filter: no print control changes it, so each preview reuses it
            s.timing["tri"] = dict(m.info, quality=q, eff_sep=eff, contrast_range=[round(rng[0], 4), round(rng[1], 4), round(rng[2], 6)], rng=rng, levels=lv)
            return
        eff_sep = 0.0 if not q["recoverable"] else (0.30 if q["has_leak"] else TC.SEP_STRENGTH)
        E = self._separate(tr, s.small_D, eff_sep=eff_sep)
        m = (
            TC.meter(TC.expose(self._mono(E, kind), tr["gamma"]), adaptive=True)
            if kind != "slide"
            else dict(ev=1.0, black=0.0, contrast=TC.CONTRAST)
        )
        s.timing["tri"] = dict(m, quality=q, eff_sep=round(eff_sep, 3))

    @staticmethod
    def _grade(H, adj, ev):
        g = GR.make(adj)
        if g is None:
            return H
        x = np.log10(np.maximum(H * np.float32(ev) / TC.MID, 1e-6))
        return (10.0 ** -g(-x, 0.0) * TC.MID / ev).astype(np.float32)

    def _adaptive(self, s, D, adj, gain, region=None):
        """Adaptive Tri-Chrome: the frame model is measured once on the preview, then applied at any size.
        region: D is a crop of the full-size frame, (y0, y1, x0, x1, H, W); the veil fields are placed by it."""
        tr = s.tri
        chroma = s.physics.get("chroma", "auto") == "auto"
        tm, m = s.timing["tri"], s.frame_model
        ppu = frame.px_per_um((s.small_D if D is s.small_D else s.D).shape)   # a crop keeps the full frame's um scale
        c = getattr(s, "scene_small", None) if D is s.small_D and region is None else None
        if c is not None and c[0] is m:   # the preview: its scene was made by _measure, the same steps on the same pixels
            S = c[1]
            if c[2] is not None:
                tm["chroma"] = c[2]
        else:
            S = m.scene(TC.expose(self._separate(tr, D, tm["eff_sep"]), tr["gamma"]), region)
            if chroma:
                S, ci = ATC.chroma_denoise(S, ppu, levels=tm["levels"], noise=None if D is s.small_D else self._full_noise(s))
                tm["chroma"] = ci
            else:
                S = np.maximum(S, 0)
        S = self._grade(S * gain, adj, m.tm["ev"])
        p3 = TC.render(S, m.tm)
        p3, _ = ATC.print_contrast(p3, ppu, S=S, rng=tm["rng"])
        return p3

    def _full_noise(self, s):
        """Colour-filter noise levels of the full-size frame, measured once on a fixed central window (at most
        NOISE_WIN px square) and kept with the frame model, so the export and every crop are filtered alike."""
        tm = s.timing["tri"]
        if "noise" not in tm:
            H, W = s.D.shape[:2]
            h, w = min(H, NOISE_WIN), min(W, NOISE_WIN)
            y0, x0 = (H - h) // 2, (W - w) // 2
            S = s.frame_model.scene(TC.expose(self._separate(s.tri, s.D[y0:y0 + h, x0:x0 + w], tm["eff_sep"]), s.tri["gamma"]), (y0, y0 + h, x0, x0 + w, H, W))
            tm["noise"] = ATC.chroma_noise(S, frame.px_per_um((H, W)), levels=tm["levels"])
        return tm["noise"]

    @staticmethod
    def _mono(E, kind):
        return np.repeat(E.mean(-1, keepdims=True), 3, -1) if kind == "bw_negative" else E

    def _positive(self, s, D, adj):
        return self._trichrome(s, D, adj)

    def _jpeg(self, p3, q=90):
        return output.encode_jpeg(np.clip(p3, 0, 1).astype(np.float32), q, self.icc)

    def _negative_view(self, rgb):
        s = self.current
        L = np.asarray(s.cal["light_centre"], np.float32)
        T = np.clip(rgb / L, 0, 1)
        return colour.cctf_encoding(T, function="sRGB")

    @_serial
    def view(self, adj):
        s = self.current
        t = time.time()
        adj = dict(ADJUST_DEFAULTS, **adj)
        b = self._jpeg(self._positive(s, s.small_D, adj))
        s.seconds["color"] = round(time.time() - t, 3)
        return b

    @_serial
    def before(self, adj):
        s = self.current
        x = cv2.resize(s.rgb, (s.small_D.shape[1], s.small_D.shape[0]), interpolation=cv2.INTER_AREA)
        return output.encode_jpeg(colour.cctf_decoding(self._negative_view(x), function="sRGB").astype(np.float32), 90, None)

    @_serial
    def crop(self, adj, x0, y0, w, h, which="film"):
        s = self.current
        adj = dict(ADJUST_DEFAULTS, **adj)
        H, W = s.D.shape[:2]
        w, h = max(1, min(int(w), W, 2048)), max(1, min(int(h), H, 2048))
        x0 = int(np.clip(x0, 0, W - w))
        y0 = int(np.clip(y0, 0, H - h))
        if which == "before":
            return output.encode_jpeg(colour.cctf_decoding(self._negative_view(s.rgb[y0:y0 + h, x0:x0 + w]), function="sRGB").astype(np.float32), 90, None)
        return self._jpeg(self.render_region(adj, y0, y0 + h, x0, x0 + w), 92)

    def render_region(self, adj, y0, y1, x0, x1):
        """Full-size positive of rows y0..y1, cols x0..x1, equal to the same pixels of the export: rendered with a margin
        wider than the local filters (print contrast's clarity band, the colour filter), then trimmed."""
        s = self.current
        adj = dict(ADJUST_DEFAULTS, **adj)
        self._measure(s)
        H, W = s.D.shape[:2]
        pad = int(np.ceil(2.5 * max(ATC.DETAIL_UM[-1], 4 * ATC.CHROMA_R_UM) * frame.px_per_um((H, W))))
        Y0, Y1, X0, X1 = max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)
        p3 = self._trichrome(s, s.D[Y0:Y1, X0:X1], adj, region=(Y0, Y1, X0, X1, H, W))
        return p3[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]

    @_serial
    def export(self, adj, fmt, out_dir):
        s = self.current
        adj = dict(ADJUST_DEFAULTS, **adj)
        t = time.time()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.status(engine="output", message="Turning the three records positive at full resolution")
        p3 = np.clip(self._positive(s, s.D, adj), 0, 1).astype(np.float32)
        stem = f"{s.path.stem}_{s.tri['kind']}"
        if fmt == "jxl":
            p = out_dir / f"{stem}.jxl"
            output.write_jxl(p3, p)
        elif fmt == "tiff":
            import tifffile
            p = out_dir / f"{stem}.tif"
            tifffile.imwrite(p, (output.srgb_oetf(p3) * 65535 + 0.5).astype(np.uint16), photometric="rgb", iccprofile=self.icc)
        else:
            p = out_dir / f"{stem}.jpg"
            p.write_bytes(output.encode_jpeg(p3, 96, self.icc))
        mask_path = None
        if s.mask is not None and s.mask.any():
            mask_path = out_dir / f"{stem}_dustmask.png"
            cv2.imwrite(str(mask_path), s.mask * 255)
        rec = dict(
            file=p.name, source=s.path.name, format=fmt, bytes=p.stat().st_size, shape=list(p3.shape),
            seconds=round(time.time() - t, 1), adjust=adj, physics=s.physics,
            module="reversalforge",
            calibration=dict(source=s.cal.get("source"), base_T=s.cal.get("base_T"),
                             neutral_correction=round(s.neutral, 3), denoise=s.denoise,
                             frame_box=list(map(int, s.box)), frame=s.physics.get("frame"),
                             geometry=dict(mirror=s.geo[0], turns=s.geo[1], angle=s.geo[2], crop=s.geo[3])),
            inversion=s.inversion,
            dust=dict(s.dust_rep or {}, mask=mask_path.name if mask_path else None),
            timing=s.timing,
            when=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        with open(out_dir / "history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        s.seconds["output"] = rec["seconds"]
        rec["path"] = str(p)
        return rec


def main(argv=None):
    """Turn every picture of a scanned roll positive. Usage: python src/reversalforge/rstudio.py <scan folder or files> <out folder>
    [--kind auto|colour_negative|clear_negative|bw_negative|slide] [--format jpeg|jxl|tiff] [--mirror] [--turns 0-3]
    [--frame auto|off] [--angle deg] [--crop x0,y0,x1,y1]"""
    import argparse
    a = argparse.ArgumentParser(description=main.__doc__); a.add_argument("scans", nargs="+"); a.add_argument("out")
    a.add_argument("--kind", default="auto", choices=("auto",) + tuple(KINDS)); a.add_argument("--format", default="jpeg", choices=[f["id"] for f in FORMATS])
    a.add_argument("--mirror", action="store_true"); a.add_argument("--turns", type=int, default=0)
    a.add_argument("--frame", default="auto", choices=("auto", "off")); a.add_argument("--angle", type=float, default=0.0)
    a.add_argument("--crop", default=None, help="x0,y0,x1,y1 as fractions of the turned picture"); a = a.parse_args(argv)
    files = []
    for x in map(Path, a.scans):
        if x.is_dir():
            raws = sorted(f for f in x.iterdir() if f.suffix.lower() in RAW_EXT); files += adapt.picture_files(raws[0]) if raws else []
        else:
            files.append(x)
    st = Studio(status=lambda **k: None)
    for f in files:
        st.open(f, dict(kind=a.kind, mirror=a.mirror, turns=a.turns, frame=a.frame, angle=a.angle, crop=[float(v) for v in a.crop.split(",")] if a.crop else None)); r = st.export({}, a.format, a.out); print(r["file"], r["seconds"], "s")


if __name__ == "__main__":
    main()
