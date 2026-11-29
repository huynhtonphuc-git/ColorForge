"""CineForge studio: the glue between the app and the CineForge engine (`src/cineforge/cineforge_engine`, the user's engine; moved here from `CineForge engine/` on 2026-11-15, package renamed from cineforge, code otherwise unchanged).

  1 Input    file -> CF-Scene (the app's own raw path, ingest.load_scene), scene light level (EV at ISO 100) from the capture report
  2 Looks    cineforge.variants.preview_image: about five small looks, the recommended one first
  3 Render   cineforge.variants.finish_image on the full-size CF-Scene for the look chosen; written with the engine's save_image
  4 Calibrate (ColorForge's, after the engine) exposure, white balance, contrast, tonal zones, saturation and three colour wheels on
             the chosen look, in log2 linear light about 18 % grey. All at 0 = the engine's look, bit for bit.

Only the engine makes the looks; Calibrate is the user's own grade on top of one. This file loads, calls, encodes tiles for the page and writes the file. One job at a time (the engine's
reference registry is process-global), which the app's single worker thread already guarantees."""
import gc, json, math, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; REF = ROOT / "research" / "resources" / "cineforge" / "Ref"; LOOKS = HERE / "data" / "looks"  # Ref: the film-frame reference library (private, never served); looks: the numbers made from it
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ingest, route, wheels

OPTIONS_DEFAULTS = dict(strength=1.0, tonal="auto", n_film=2, denoise="auto", lens=True)
PHYSICS_DEFAULTS = OPTIONS_DEFAULTS  # the name the app's server uses for a module's per-photo options
TONAL = [dict(id="auto", name="Auto"), dict(id="day_hard", name="Hard daylight"), dict(id="day_soft", name="Soft daylight"), dict(id="atmosphere", name="Atmosphere"), dict(id="dusk", name="Dusk"), dict(id="night", name="Night")]
GRADE_DEFAULTS = dict(exposure=0.0, temp=0.0, tint=0.0, contrast=0.0, highlights=0.0, midtones=0.0, shadows=0.0, saturation=0.0, **wheels.DEFAULTS)
GRADE_ZONES = dict(highlights=(2.0, 1.2), midtones=(0.0, 1.2), shadows=(-3.0, 1.5))  # stops about 18 % grey, centre and width (`assumption`, by eye)
WB_STOPS, ZONE_STOPS, WHEEL_STOPS = 0.5, 0.75, 0.35  # stops at slider 100 (`assumption`)
FORMATS = [dict(id="jpeg", ext=".jpg", bits=8, name="JPEG", detail="8-bit sRGB, universal"), dict(id="png", ext=".png", bits=16, name="PNG", detail="16-bit sRGB, lossless"),
           dict(id="tiff", ext=".tif", bits=16, name="TIFF", detail="16-bit sRGB, for printing or archiving")]


def models():
    """What the engine has to work with, and what is lost, by file name, when a part is missing (shown in the page)."""
    from cineforge_engine.vision import depth, embed
    from cineforge_engine.reference import filmlib
    rel = lambda p: str(Path(p).relative_to(ROOT)).replace("\\", "/")
    return [dict(id="depth", name="Depth Anything V2 Small", role="near / far map for the depth look", ok=bool(depth.available()), file=rel(Path(depth.MODEL_DIR) / "depth.xml"), missing="no cinema deep + depth look"),
            dict(id="embed", name="SigLIP 2 base", role="matches film colours to the scene", ok=bool(embed.available()), file=rel(Path(embed.MODEL_DIR) / "vision.xml"), missing="film colours are ranked by popularity, not by this scene"),
            dict(id="looks", name="Film look library", role="16 film colour looks, numbers only", ok=Path(filmlib.LOOKS_PATH).exists(), file=rel(filmlib.LOOKS_PATH), missing="no film colour looks")]


def ev100(capture):
    """Scene light level from the exposure data: log2(N^2 / t) - log2(ISO / 100). None when any part is missing."""
    c = capture or {}; n, t, iso = c.get("fnumber"), c.get("exposure_s"), c.get("iso")
    try:
        return float(math.log2(float(n) ** 2 / float(t)) - math.log2(float(iso) / 100.0)) if n and t and iso else None
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def clean_options(options):
    o = dict(OPTIONS_DEFAULTS, **{k: v for k, v in (options or {}).items() if k in OPTIONS_DEFAULTS})
    o["strength"] = float(np.clip(float(o["strength"]), 0.0, 1.0)); o["n_film"] = int(np.clip(int(o["n_film"]), 0, 3)); o["tonal"] = o["tonal"] if o["tonal"] in [t["id"] for t in TONAL] else "auto"
    return o


def clean_grade(g):
    return {k: float(np.clip(float((g or {}).get(k, v)), -100.0, 360.0 if k.endswith("_hue") else 100.0)) for k, v in GRADE_DEFAULTS.items()}


def grade(img, g):
    """The user's grade on a look: img display-encoded sRGB, float in [0, 1] or uint8, RGB. Returns float sRGB in [0, 1], or img itself
    when every control is at 0. Exposure and white balance are gains on the light; contrast, zones, colour wheels and saturation act on
    log2 linear light about 18 % grey, so hue ratios hold and greys stay grey unless a white balance or wheel is moved."""
    g = clean_grade(g)
    if all(abs(v) < 1e-9 for k, v in g.items() if not k.endswith("_hue")):
        return img
    x = np.asarray(img, np.float32) / (np.float32(255) if np.asarray(img).dtype == np.uint8 else np.float32(1))
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    L = np.maximum(np.log2(np.maximum(lin, 1e-6) / 0.18), -12.0)
    L += np.float32(g["exposure"]) + np.float32(WB_STOPS / 100) * (g["temp"] * np.array([1, 0, -1], np.float32) + g["tint"] * np.array([0.5, -1, 0.5], np.float32))  # warm = more red, less blue; tint + = magenta
    Y = L.mean(-1, keepdims=True)
    if g["contrast"]:
        L += Y * np.float32(0.5 * g["contrast"] / 100)
    for z in ("highlights", "midtones", "shadows"):
        if g[z]:
            c, w = GRADE_ZONES[z]; L += np.exp(-0.5 * ((Y - c) / w) ** 2) * np.float32(ZONE_STOPS * g[z] / 100)
    L = wheels.apply(L, 0.0, g, GRADE_ZONES, WHEEL_STOPS)
    if g["saturation"]:
        m = L.mean(-1, keepdims=True); L = m + (L - m) * np.float32(1 + g["saturation"] / 100)
    lin = np.clip(0.18 * np.exp2(L), 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055).astype(np.float32)


def graded_jpeg(rgb8, g, quality=90):
    out = grade(rgb8, g)
    return _jpeg(out if out is rgb8 else np.round(out * 255).astype(np.uint8), quality)


def _jpeg(rgb8, quality=90):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb8[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Session:
    def __init__(self, path):
        self.path = Path(path); self.scene = self.rep = self.plan = None; self.ev100 = None; self.options = None; self.input_options = None
        self.looks = []; self.tiles = {}; self.raw = {}; self.seconds = {}; self.renders = {}  # raw: each look's preview pixels (uint8 RGB), graded on request


class Studio:
    def __init__(self, status=lambda **k: None):
        self.status = status; self.current = None; self.dn = None; self.device = "CPU"; self._loaded = False

    def _engine(self):
        """Import the engine and load its reference library once per process."""
        from cineforge_engine import variants
        if not self._loaded:
            self.status(engine="looks", message="Loading the CineForge look library")
            from cineforge_engine.reference import load_library
            load_library(str(REF), str(LOOKS)); self._loaded = True
        return variants

    def _denoiser(self):
        """The raw denoise model, loaded on first need. Whether it runs is the shared rule in route.auto_denoiser."""
        if self.dn is None:
            from denoise import RawDenoiser
            self.dn = RawDenoiser("AUTO")
        return self.dn

    @staticmethod
    def input_key(o):
        return f"{o.get('denoise', 'auto')}-{o.get('lens', True)}"

    def purge(self):
        self.current = None; gc.collect()

    def open(self, path, options=None):
        """Load the photo (kept if it is the one already open with the same input options) and solve its looks."""
        path = Path(path).resolve(); o = clean_options(options); s = self.current
        if s is None or s.path != path or self.input_key(s.input_options) != self.input_key(o):
            self.current = None; gc.collect(); s = Session(path); t = time.time(); self.status(engine="input", message="Reading the file")
            s.scene, s.rep = ingest.load_scene(str(path), lens=o["lens"], model=self._denoiser if o["denoise"] == "auto" else None)
            s.scene = np.ascontiguousarray(s.scene, dtype=np.float32); s.plan = route.plan(s.rep); s.ev100 = ev100(s.rep.get("capture")); s.input_options = dict(o); s.seconds["input"] = round(time.time() - t, 1)
            self.current = s
        self.preview(s, o)
        return s

    def preview(self, s, options):
        o = clean_options(options); v = self._engine(); t = time.time(); self.status(engine="looks", message="Measuring the photo and solving the looks")
        res = v.preview_image(s.scene, s.ev100, n_film=o["n_film"], tonal=None if o["tonal"] == "auto" else o["tonal"], strength=o["strength"])
        s.raw = {0: np.ascontiguousarray(res["neutral_rgb"])}; s.tiles = {0: _jpeg(s.raw[0])}; s.looks = []
        for look in res["looks"]:
            s.raw[int(look["id"])] = np.ascontiguousarray(look.pop("image_rgb")); s.tiles[int(look["id"])] = _jpeg(s.raw[int(look["id"])]); s.looks.append(json.loads(json.dumps(look, default=float)))  # exactly as it would come back from a saved session
        s.options = o; s.renders = {}; s.seconds["looks"] = round(time.time() - t, 1); s.seconds.pop("render", None)
        return s

    def look(self, s, look_id):
        look = next((x for x in s.looks if int(x["id"]) == int(look_id)), None)
        if look is None:
            raise ValueError(f"no look {look_id}; available: {[x['id'] for x in s.looks]}")
        return look

    def tile(self, look_id, g=None):
        """A look's preview as JPEG, with the user's grade (none = the engine's own tile)."""
        s = self.current; i = int(look_id)
        if s is None or i not in s.raw:
            return None
        g = clean_grade(g)
        return s.tiles[i] if all(abs(v) < 1e-9 for k, v in g.items() if not k.endswith("_hue")) else graded_jpeg(s.raw[i], g)

    def render(self, look_id, fmt, out_dir, g=None):
        """The chosen look at the photo's full size, with the user's grade, written to out_dir. Returns the export record."""
        from cineforge_engine.imageio import save_image
        s = self.current; look = self.look(s, look_id); f = next((x for x in FORMATS if x["id"] == fmt), FORMATS[0]); v = self._engine(); t = time.time()
        self.status(engine="render", message=f"Rendering look {look['id']} at full size" + (", with a new depth map" if look.get("depth") else ""))
        full = grade(v.finish_image(s.scene, look), g); H, W = full.shape[:2]; g = clean_grade(g)
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); dst = out_dir / f"{s.path.stem}__cine{look['id']}_{time.strftime('%H%M%S')}{f['ext']}"
        self.status(engine="render", message="Writing the file"); save_image(dst, full, f["bits"]); del full; gc.collect()
        s.seconds["render"] = round(time.time() - t, 1); rec = dict(file=dst.name, path=str(dst), bytes=dst.stat().st_size, shape=[H, W, 3], seconds=s.seconds["render"], format=f["id"], look=look["label"], look_id=int(look["id"]), grade={k: round(v, 1) for k, v in g.items() if v})
        s.renders[int(look["id"])] = rec
        return rec

    def info(self, s=None):
        """Everything the page shows about the open photo (no pixels)."""
        s = s or self.current
        if s is None:
            return None
        cap = s.rep.get("capture") or {}
        return dict(looks=[dict(id=int(x["id"]), label=x["label"], note=x["note"], depth=bool(x.get("depth")), recommended=i == 0) for i, x in enumerate(s.looks)], ev100=None if s.ev100 is None else round(s.ev100, 1),
                    options=s.options, seconds=dict(s.seconds), renders={str(k): v for k, v in s.renders.items()}, width=int(s.scene.shape[1]), height=int(s.scene.shape[0]),
                    make=s.rep.get("make"), model=s.rep.get("model"), kind=(s.plan or {}).get("kind"), exposure=dict(iso=cap.get("iso"), exposure_s=cap.get("exposure_s"), fnumber=cap.get("fnumber")))
