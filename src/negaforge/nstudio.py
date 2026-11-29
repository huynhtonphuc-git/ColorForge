"""NegaForge studio engine (colour negative film emulation) behind the app. Same shape as ChromeForge's studio.Studio.

  1 Input adapt  file -> CF-Scene (ColorForge raw path) -> engine raw under the scene's own light (frontend.py)   cached per file
  2 Negative     film density (exposure), dye separation (measured interimage), white balance and stops modes     ~seconds, cached
  3 Darkroom     paper (dropdown), print exposure, red / green / blue printer lights                               fast (fastprint)
  4 Calibrate    grading in the paper's log exposure, before the paper curve (grade.py)                            fast
  5 Output       full resolution: the negative developed at full size, printed through the same tables

Defaults (user decisions 2026-11-09): film-native white balance, film-native stops. The output is always the print."""
import gc, json, os, sys, time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import colour

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "chromeforge")]
import dispe_engine.spectral_data as SD
SD._DB_INSTANCE = SD.SpectralDatabase(HERE / "data_rebuilt")
from dispe_engine.pipeline import PrintConfig
import runner as RN, frontend as FE, fastprint as FP, grade as GR, catalog
RN.FAST_BLUR = True
import ingest, output, route
from cf_dng import srgb_preview

PREVIEW_SIDE = 1400
PHYSICS_DEFAULTS = dict(film="kodak_portra_400", wb="native", stops="native", density=0.0, dye_sep=1.0, grain=True, halation=True, denoise="auto", lens=True)
ADJUST_DEFAULTS = dict(view="print", paper="recommended", print_ev=0.0, red=0.0, green=0.0, blue=0.0, **GR.DEFAULTS)
FORMATS = [dict(id="jpeg", name="JPEG", detail="8-bit Display P3, universal"), dict(id="jxl", name="JPEG XL", detail="16-bit lossless Display P3"),
           dict(id="tiff", name="TIFF", detail="16-bit Display P3, for printing or archiving")]


class Session:
    def __init__(self, path):
        self.path = Path(path); self.scene = self.rep = None; self.raw = None; self.small_raw = None; self.cct = 5500.0; self.duv = 0.0; self.auto_ev = 0.0
        self.physics = None; self.neg = None; self.memory = OrderedDict(); self.seconds = {}; self.lut = {}; self.small_logH = None


class Studio:
    def __init__(self, status=lambda **k: None):
        self.status = status; self.current = None; self.sessions = OrderedDict(); self.dn = None; self.device = "CPU"
        self.icc = output.icc_profile("p3", "ColorForge Display P3")

    def _denoiser(self):
        """The raw denoise model, loaded on first need. Whether it runs is the shared rule in route.auto_denoiser."""
        if self.dn is None:
            from denoise import RawDenoiser
            self.dn = RawDenoiser("AUTO")
        return self.dn

    @staticmethod
    def input_key(p):
        return f"{p['denoise']}-{p.get('lens', True)}"

    def purge(self):
        self.sessions.clear(); self.current = None; gc.collect()

    # ---- 1 input adapt
    def open(self, path, physics=None):
        path = str(Path(path).resolve()); phys = dict(PHYSICS_DEFAULTS, **(physics or {})); s = self.sessions.get(path)
        if s is None or s.physics is None or self.input_key(s.physics) != self.input_key(phys):
            s = Session(path); t = time.time(); self.status(engine="input", message="Reading the file, denoising raw data")
            s.scene, s.rep = ingest.load_scene(path, lens=phys.get("lens", True), model=self._denoiser if phys["denoise"] == "auto" else None); s.plan = route.plan(s.rep)
            raw, s.cct, s.duv = FE.scene_to_engine_raw(s.scene, s.rep, path); s.raw = raw.astype(np.float32)
            g = s.raw[..., 1]; H, W = g.shape; c = g[H // 10:-H // 10 or None, W // 10:-W // 10 or None]; c = c[c > np.percentile(c, 2)]
            s.auto_ev = float(np.clip(np.log2(0.18 / np.exp(np.mean(np.log(np.clip(c, np.percentile(c, 1), np.percentile(c, 99.5)))))), -4, 4))  # metered like a camera: geometric mean of the frame to 18 %
            k = min(1.0, PREVIEW_SIDE / max(H, W)); s.small_raw = cv2.resize(s.raw, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA)
            s.small_scene = cv2.resize(s.scene, (s.small_raw.shape[1], s.small_raw.shape[0]), interpolation=cv2.INTER_AREA); s.seconds["input"] = round(time.time() - t, 1)
        self.sessions[path] = s; self.sessions.move_to_end(path); self.current = s
        while len(self.sessions) > 2:
            self.sessions.popitem(last=False)
        if s.physics != phys:
            self.run_physics(s, phys)
        return s

    def metered(self, s, raw):
        """Raw scaled by the metering gain before the engine. The engine's spectral lift (a 3D table on v in [0,1]) is not proportional for small v: feeding a dark frame
        and adding the gain as exposure_ev printed greys purple (+6 a*, -8 b* at +3 EV, found 2026-11-15). Scaled here, mid grey enters the table at 0.18 like a metered frame."""
        return raw.astype(np.float64) * (2.0 ** s.auto_ev)

    def neg_config(self, s, p, **kw):
        return FE.negative_config(p["film"], s.cct, s.duv, beta_adaptation=0.0 if p["wb"] == "native" else 1.0, latitude_mode="film_native_stops" if p["stops"] == "native" else "keep_raw_stops",
                                  exposure_ev=p["density"], eta_dir=0.85 * p["dye_sep"], enable_grain=bool(p["grain"]), enable_halation=bool(p["halation"]), **kw)

    # ---- 2 negative
    def run_physics(self, s, p):
        key = json.dumps(p, sort_keys=True)
        if key in s.memory:
            s.neg = s.memory[key]; s.memory.move_to_end(key); s.physics = dict(p); s.lut = {}; s.seconds["physics"] = 0.0; return
        t = time.time(); self.status(engine="physics", message="Exposing and developing the negative")
        s.neg = dict(D_neg_cmy=RN.develop_negative(self.metered(s, s.small_raw), self.neg_config(s, p), spectra=False)["D_neg_cmy"])  # the light-table view is made when first shown
        s.memory[key] = s.neg; s.physics = dict(p); s.lut = {}; s.seconds["physics"] = round(time.time() - t, 1)
        while len(s.memory) > 3:
            s.memory.popitem(last=False)

    # ---- 3 + 4 print
    def print_cfg(self, adj):
        return PrintConfig(print_stock=adj.get("paper", "recommended"), exposure_slide_ev=float(adj.get("print_ev", 0.0)), use_printer_points=True,
                           printer_points_rgb=tuple(25.0 + float(adj.get(k, 0.0)) for k in ("red", "green", "blue")))

    def _print(self, s, D, adj, glare_from=None):
        """Display-linear P3 print of dye amounts D through the two tables; glare from this picture (or the preview's, for tiles)."""
        film = s.physics["film"]; pc = self.print_cfg(adj); plain = FP._plain(pc); paper = pc.print_stock
        ka = (film, paper)
        if s.lut.get("A_key") != ka:
            st = RN.print_setup(film, plain); lo, hi = s.neg["D_neg_cmy"].reshape(-1, 3).min(0) - 0.05, s.neg["D_neg_cmy"].reshape(-1, 3).max(0) + 0.05
            s.lut.update(A_key=ka, st=st, A=FP.lut_a(st, lo, hi, plain)); s.small_logH = FP.glare(FP._interp(s.neg["D_neg_cmy"], *s.lut["A"]), plain); s.lut.pop("B_key", None)
        if D is s.neg["D_neg_cmy"]:
            logH = s.small_logH  # the preview's paper exposure is cached: a slider move only rebuilds and applies table B
        else:
            logH = FP.glare(FP._interp(D, *s.lut["A"]), plain) if glare_from is None else glare_from(FP._interp(D, *s.lut["A"]))
        off = FP.offsets(pc); gkey = json.dumps({k: adj.get(k, 0.0) for k in GR.DEFAULTS}, sort_keys=True); kb = (ka, gkey, tuple(np.round(off, 4)))
        if s.lut.get("B_key") != kb:
            ref = (s.small_logH + off).reshape(-1, 3); lo, hi = float(np.percentile(ref, 0.01, 0).min()) - 0.4, float(np.percentile(ref, 99.99, 0).max()) + 0.4
            s.lut.update(B_key=kb, B=FP.lut_b_uniform(s.lut["st"], lo, hi, plain, GR.make(adj)))
        return FP.apply_b(logH + off.astype(np.float32), *s.lut["B"])

    def _jpeg(self, p3, q=90):
        return output.encode_jpeg(np.clip(p3, 0, 1).astype(np.float32), q, self.icc)

    def view(self, adj):
        s = self.current; t = time.time()
        if adj.get("view") == "negative":
            if "srgb_neg_lighttable" not in s.neg:  # the negative on a light table, from its dye amounts (stage 6)
                film = SD.get_db().load_profile(s.physics["film"]); D = s.neg["D_neg_cmy"]; out = np.empty_like(D)
                for sl in RN._strips(D.shape[0]):
                    out[sl] = RN.P.compute_stage6_negative_spectra_and_densitometry(D[sl], film)["srgb_neg_lighttable"]
                s.neg["srgb_neg_lighttable"] = out
            b = output.encode_jpeg(colour.cctf_decoding(np.clip(s.neg["srgb_neg_lighttable"], 0, 1), function="sRGB").astype(np.float32), 90, None)
        else:
            b = self._jpeg(self._print(s, s.neg["D_neg_cmy"], adj))
        s.seconds["color"] = round(time.time() - t, 3); return b

    def before(self, adj):
        s = self.current; x = srgb_preview(np.ascontiguousarray(s.small_scene) * np.float32(2 ** s.auto_ev), 0.0, s.small_scene.shape[1])
        return output.encode_jpeg(x.astype(np.float32) / 255, 90, None)

    def _develop_region(self, s, y0, x0, h, w, pad=96):
        """Full-resolution negative of a region (with a margin for the spatial effects), film format scaled so um stay true."""
        H, W = s.raw.shape[:2]; Y0, X0 = max(0, y0 - pad), max(0, x0 - pad); Y1, X1 = min(H, y0 + h + pad), min(W, x0 + w + pad)
        reg = self.metered(s, s.raw[Y0:Y1, X0:X1]); fmt = 36.0 * max(reg.shape[:2]) / max(H, W)
        D = RN.develop_negative(reg, self.neg_config(s, s.physics, film_format_mm=fmt), spectra=False)["D_neg_cmy"]
        return D[y0 - Y0:y0 - Y0 + h, x0 - X0:x0 - X0 + w]

    def _glare_from_preview(self, s, adj, y0, x0, h, w):
        """Glare is a broad blur: its blurred part comes from the preview, upsampled to the tile."""
        pc = FP._plain(self.print_cfg(adj)); g = float(np.clip(pc.glare_amount, 0, 0.25)); H, W = s.raw.shape[:2]
        if g <= 0:
            return lambda lh: lh
        small = 10.0 ** s.small_logH; blur = (RN.print_glare(small, pc) - (1 - g) * small) / g
        big = cv2.resize(blur.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[y0:y0 + h, x0:x0 + w]
        return lambda lh: np.log10(np.maximum((1 - g) * 10.0 ** lh + g * big, 1e-12))

    def crop(self, adj, x0, y0, w, h, which="film"):
        s = self.current; H, W = s.raw.shape[:2]; w, h = max(1, min(int(w), W, 2048)), max(1, min(int(h), H, 2048)); x0 = int(np.clip(x0, 0, W - w)); y0 = int(np.clip(y0, 0, H - h))
        if which == "before":
            x = srgb_preview(np.ascontiguousarray(s.scene[y0:y0 + h, x0:x0 + w]) * np.float32(2 ** s.auto_ev), 0.0, w); return output.encode_jpeg(x.astype(np.float32) / 255, 90, None)
        D = self._develop_region(s, y0, x0, h, w)
        if adj.get("view") == "negative":
            return self.view(adj)
        return self._jpeg(self._print(s, D, adj, glare_from=self._glare_from_preview(s, adj, y0, x0, h, w)), 92)

    # ---- 5 output
    def export(self, adj, fmt, out_dir):
        s = self.current; t = time.time(); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        self.status(engine="output", message="Developing the negative at full resolution")
        D = RN.develop_negative(self.metered(s, s.raw), self.neg_config(s, s.physics), spectra=False)["D_neg_cmy"]
        self.status(engine="output", message="Printing at full resolution")
        p3 = np.clip(self._print(s, D, adj), 0, 1).astype(np.float32); paper = self.print_cfg(adj).print_stock
        paper = catalog.get_recommended_print_stock(s.physics["film"]) if paper == "recommended" else paper; stem = f"{s.path.stem}_{s.physics['film']}_{paper}"
        if fmt == "jxl":
            p = out_dir / f"{stem}.jxl"; output.write_jxl(p3, p)
        elif fmt == "tiff":
            import tifffile
            p = out_dir / f"{stem}.tif"; tifffile.imwrite(p, (output.srgb_oetf(p3) * 65535 + 0.5).astype(np.uint16), photometric="rgb", iccprofile=self.icc)
        else:
            p = out_dir / f"{stem}.jpg"; p.write_bytes(output.encode_jpeg(p3, 96, self.icc))
        rec = dict(file=p.name, source=s.path.name, format=fmt, bytes=p.stat().st_size, shape=list(D.shape), seconds=round(time.time() - t, 1), adjust=adj, physics=s.physics, auto_ev=round(s.auto_ev, 2),
                   scene_light=dict(cct=round(s.cct), duv=round(s.duv, 4)), module="negaforge", when=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(out_dir / "history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        s.seconds["output"] = rec["seconds"]; rec["path"] = str(p); return rec
