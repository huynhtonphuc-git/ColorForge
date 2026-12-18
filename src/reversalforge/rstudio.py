"""ReversalForge studio engine behind the app: a camera scan of film -> a finished colour picture. Same shape as NegaForge's nstudio.

  1 Input     raw scan -> camera-native linear RGB (PMRID raw denoise at full strength, then a share of the scan's own luma
              texture given back: max/high/medium/low/off), the picture's frame found and cropped (frame.py), mirror and quarter
              turns                                                                                                          cached per file
  2 Scan      roll calibration (light, its unevenness, the blank-film frame or base from the sprocket holes and rebate) -> scan
              densities; automatic dust and scratch removal on the densities (dust.py; mask kept)                            cached per file
  3 Roll      the roll read once (adapt.py): film kind (colour negative, clear negative, black and white, slide), the roll's grey
              line and sunlit white                                                                                          cached per roll
  4 Positive  the three-channel engine (trichrome.py): the three records separated, made positive on one exposure axis, the
              frame's small cast, exposure and black, one S-curve. Sliders: print exposure, red/green/blue in printer points
  5 Calibrate grading in log exposure about mid grey (NegaForge's grade.py)
  6 Output    full resolution, Display P3, with the dust mask

The print and lab-scanner engine that came before (DISPE papers, cine print film, Noritsu and Frontier models, grey balance,
B&W-first tone) was replaced by the three-channel engine on 2026-12-18 (user decision)."""
import gc, json, sys, time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import colour

import bridge
from bridge import GR
import scan, invert, dust, frame, adapt
import trichrome as TC
import output

ROOT = Path(__file__).resolve().parents[2]
PREVIEW_SIDE = 1400
# PMRID cannot tell film grain from sensor noise (grain_check.py: 0.6 removed 55 % of the fine texture). 'high' is the default
# (user decision 2026-11-17: dim camera scans are too noisy; the user judges the grain).
# Since 2026-11-17 PMRID always runs at full strength (colour noise must go) and the level sets how much of the scan's own luma
# texture (grain and sensor noise alike, the neutral part of the scan densities) is given back afterwards: `assumption` shares.
DENOISE = dict(max=0.0, high=0.25, medium=0.5, low=0.85, off=1.0, auto=0.25)
SHARPEN = dict(off=0.0, low=0.3, auto=0.5, high=0.9)   # scanner capture sharpening on the neutral part of the densities (assumption)
SHARPEN_SIGMA = 1.2                                    # px at full size (assumption, as a lab scanner's default USM radius)
PHYSICS_DEFAULTS = dict(kind="auto", film="auto", denoise="high", sharpen="auto", chroma="auto", dust="auto", light_fix="auto", frame="auto", mirror=False, turns=0)
ADJUST_DEFAULTS = dict(print_ev=0.0, red=0.0, green=0.0, blue=0.0, view="positive", **GR.DEFAULTS)
KINDS = adapt.KINDS
FORMATS = [dict(id="jpeg", name="JPEG", detail="8-bit Display P3, universal"), dict(id="jxl", name="JPEG XL", detail="16-bit lossless Display P3"),
           dict(id="tiff", name="TIFF", detail="16-bit Display P3, for printing or archiving")]
RAW_EXT = (".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2", ".pef", ".srw")
_TABLES = OrderedDict()  # film model through camera and light, per (camera, film, light): built once per roll

class Session:
    def __init__(self, path):
        self.path = Path(path); self.rgb = None; self.rep = {}; self.cal = None; self.Dcam = None; self.mask = None; self.dust_rep = None
        self.physics = None; self.D = None; self.small_D = None; self.timing = {}; self.seconds = {}; self.input_key = None
        self.box = None; self.orient = (False, 0); self.denoise = {}; self.film = None; self.tri = None


class Studio:
    def __init__(self, status=lambda **k: None):
        self.status = status; self.current = None; self.sessions = OrderedDict(); self.dn = None
        self.icc = output.icc_profile("p3", "ColorForge Display P3")

    def _denoiser(self):
        if self.dn is None:
            from denoise import RawDenoiser
            self.dn = RawDenoiser("AUTO")
        return self.dn

    def purge(self):
        self.sessions.clear(); self.current = None; gc.collect()

    # ---- 1 + 2 input, scan
    def open(self, path, physics=None):
        path = str(Path(path).resolve()); phys = dict(PHYSICS_DEFAULTS, **(physics or {})); s = self.sessions.get(path)
        key = (phys["denoise"], phys["dust"], phys["frame"], phys["light_fix"], tuple(phys.get("crop") or ())); keep = float(DENOISE.get(phys["denoise"], 0.25))
        if s is None or s.input_key != key:
            s = Session(path); t = time.time(); self.status(engine="input", message="Reading the scan" + (", reducing sensor noise" if keep < 1 else ""))
            s.rgb, s.rep, noisy = scan.read_raw(path, self._denoiser() if keep < 1 else None, 1.0, also_noisy=True)
            self.status(engine="input", message="Measuring the light and the film base"); s.cal = scan.frame_calibration(path, noisy, self.status, light_fix=phys["light_fix"])
            s.Dcam = scan.scan_density(s.rgb, s.cal); H, W = s.Dcam.shape[:2]; sk = s.cal.get("skew", 0.0); level = lambda a: a
            if 0.1 < abs(sk) < 5:  # film not square in the holder: straighten on its rows of sprocket holes
                M = cv2.getRotationMatrix2D((W / 2, H / 2), sk, 1.0); level = lambda a: cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                s.Dcam = level(s.Dcam); s.rgb = level(s.rgb)
            small_D = cv2.resize(s.Dcam, (800, max(1, int(800 * H / W))), interpolation=cv2.INTER_AREA)
            s.box = (frame.film_box(small_D, (H, W)) if s.cal.get("base_measured") and phys["frame"] == "auto" else None) or frame.frame_box(cv2.resize(s.Dcam, (615, max(1, int(615 * H / W))), interpolation=cv2.INTER_AREA), (H, W)) if phys["frame"] == "auto" else (0, H, 0, W)
            if phys.get("crop"):  # manual trim (top, bottom, left, right) in scan pixels, after the auto box (Roll 0384 804: a light line the box missed)
                c = phys["crop"]; y0, y1, x0, x1 = s.box; s.box = (y0 + c[0], y1 - c[1], x0 + c[2], x1 - c[3])
            if s.cal.get("base_measured") and phys["frame"] == "auto":  # the holder's or the gap's soft edge left inside the box
                y0, y1, x0, x1 = s.box; c = frame.trim_edges(s.Dcam[y0:y1, x0:x1]); s.box = (y0 + c[0], y1 - c[1], x0 + c[2], x1 - c[3])
            y0, y1, x0, x1 = s.box; s.rgb = np.ascontiguousarray(s.rgb[y0:y1, x0:x1]); s.Dcam = np.ascontiguousarray(s.Dcam[y0:y1, x0:x1])
            s.neutral = 0.0 if s.cal.get("base_measured") else self._neutral(s.Dcam); s.Dcam += np.float32(s.neutral)
            Dn = s.Dcam if keep >= 1 else np.ascontiguousarray(level(scan.scan_density(noisy, s.cal))[y0:y1, x0:x1]) + np.float32(s.neutral); del noisy
            if Dn is not s.Dcam and keep > 0:  # give back part of the scan's own luma texture (the grain), equal in the three channels
                s.Dcam += np.float32(keep) * np.nan_to_num((Dn - s.Dcam).mean(-1, keepdims=True), nan=0.0, posinf=0.0, neginf=0.0)
            s.denoise = dict(pmrid_strength=1.0 if keep < 1 else 0.0, luma_texture_kept=keep, provenance="assumption")
            if phys["dust"] == "auto":  # specks, hair, scratches found on the scan without denoise (denoise smooths the grain the thresholds
                # are measured against); faint dust in flat areas on the denoised scan, where sensor noise no longer hides it. Repaired on this one
                self.status(engine="input", message="Finding dust and scratches"); s.mask, s.dust_rep = dust.detect_fast(Dn, passes=("dust", "hair", "scratch"))
                if Dn is not s.Dcam:
                    m2, r2 = dust.detect_fast(s.Dcam, passes=("flat",)); s.mask |= m2; s.dust_rep["flat_specks"] = r2["flat_specks"]; s.dust_rep["pixels_pct"] = round(float(s.mask.mean() * 100), 4)
                s.Dcam = dust.repair(s.Dcam, s.mask)
            else:
                s.mask = np.zeros(s.Dcam.shape[:2], np.uint8); s.dust_rep = dict(specks=0, scratches=0, pixels_pct=0.0, method="off")
            s.input_key = key; s.orient = (False, 0); s.seconds["input"] = round(time.time() - t, 1)
        want = (bool(phys["mirror"]), int(phys["turns"]) % 4)
        if s.orient != want:  # turn the scan, not the result, so previews, 100 % crops and exports agree
            for k in ("rgb", "Dcam", "mask"):
                setattr(s, k, np.ascontiguousarray(frame.orient(frame.orient(getattr(s, k), *s.orient, inverse=True), *want)))
            s.orient = want; s.physics = None
        self.sessions[path] = s; self.sessions.move_to_end(path); self.current = s
        while len(self.sessions) > 2:
            self.sessions.popitem(last=False)
        if s.physics != phys:
            self.run_physics(s, phys)
        return s

    @staticmethod
    def _neutral(Dcam):
        """Neutral correction (log10) so the frame's thinnest picture areas sit at base + fog, not below it: the light behind the
        picture is brighter than the light behind the holes shows (the field model is a smooth fit). `assumption`."""
        H, W = Dcam.shape[:2]; c = Dcam[H // 10:-H // 10, W // 10:-W // 10].mean(-1); c = c[np.isfinite(c)]
        return float(max(0.0, -np.percentile(c, 0.1))) if c.size else 0.0


    # ---- 3 roll and film
    def _table(self, s, film):
        light = tuple(np.round(np.asarray(s.cal["light_centre"]) / s.cal["light_centre"][1], 3)); key = (s.rep.get("model"), film, light)
        if key not in _TABLES:
            ssf, prov = invert.camera_ssf(s.rep.get("model")); I, lfit = invert.fit_light(ssf, s.cal["light_centre"])
            _TABLES[key] = dict(inv=invert.Inverter(film, ssf, I), camera=prov, light=lfit)
            while len(_TABLES) > 6:
                _TABLES.popitem(last=False)
        return _TABLES[key]

    def run_physics(self, s, p):
        """Three-channel engine (trichrome.py) with the roll read by adapt.py: kind, grey line and sunlit white of this roll."""
        t = time.time(); self.status(engine="physics", message="Reading the roll's grey line")
        roll = adapt.analyse(s.path, s.input_key[3] if s.input_key else "auto", self.status); kind = roll["kind"] if p.get("kind", "auto") == "auto" else p["kind"]
        s.film = adapt.FILM_FOR[kind] if p["film"] == "auto" else p["film"]; tb = self._table(s, s.film)
        gamma = TC.sheet_line(tb["inv"], bridge.db().load_profile(s.film))[1]; line = adapt.grey_line(roll, gamma)
        M = TC.matrix(tb["inv"]) if kind in ("colour_negative", "clear_negative") else np.eye(3, dtype=np.float32)
        D = s.Dcam
        if kind == "slide":  # from the light, the clearest film of the roll at 0
            clear = np.asarray(roll["measures"].get("slide_clear", [0.0] * 3), np.float32) if roll["kind"] == "slide" else np.zeros(3, np.float32)
            D = D - np.log10(np.maximum(np.asarray(s.cal["base_T"], np.float32), 1e-6)) - clear
        if p.get("chroma", "auto") == "auto" and kind != "bw_negative":
            self.status(engine="physics", message="Reducing colour noise"); D = frame.chroma_clean(D)
        amt = float(SHARPEN.get(p.get("sharpen", "auto"), 0.5))
        if amt > 0:
            D = frame.sharpen_neutral(D, amt, SHARPEN_SIGMA)
        s.D = D; H, W = D.shape[:2]; k = min(1.0, PREVIEW_SIDE / max(H, W))
        s.small_D = cv2.resize(D, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA)
        s.tri = dict(kind=kind, M=M, grey=line, gamma=gamma)
        s.inversion = dict(engine="trichrome", camera=tb["camera"], light=tb["light"], kind=kind, kind_source="roll" if p.get("kind", "auto") == "auto" else "set by user", film=s.film,
                           measures=roll["measures"], frames=len(roll["frames"]), sun=np.round(roll["sun"], 3).tolist(), sun_source=roll["sun_source"],
                           grey_line=dict(gamma=np.round(line["gamma"], 4).tolist(), speed=np.round(line["speed"], 4).tolist(), rms=round(line["rms"], 4)))
        s.physics = dict(p); s.timing = {}; s.seconds["physics"] = round(time.time() - t, 1)

    def _trichrome(self, s, D, adj):
        """Positive of the three-channel engine. Frame cast and metering from the preview, so exports match it. Sliders: print_ev
        in stops (+ darker, as on the print), red/green/blue in printer points (0.025 log exposure each, + less of that colour), the
        Calibrate grade in log exposure about mid grey."""
        tr = s.tri; kind = tr["kind"]
        if "tri" not in s.timing:
            E = TC.separate(s.small_D, tr["M"], tr["grey"]); f, near = np.zeros(3, np.float32), 0.0
            if kind in ("colour_negative", "clear_negative"):
                E, f, near = TC.frame_grey(E)
            m = TC.meter(TC.expose(self._mono(E, kind), tr["gamma"])) if kind != "slide" else dict(ev=1.0, black=0.0, contrast=TC.CONTRAST)
            s.timing["tri"] = dict(m, shift=np.round(f, 4).tolist(), grey_share=round(near, 3))
        tm = s.timing["tri"]; E = TC.shift(TC.separate(D, tr["M"], tr["grey"]), tm["shift"]) if kind in ("colour_negative", "clear_negative") else TC.separate(D, tr["M"], tr["grey"])
        pts = np.array([adj.get(k, 0.0) for k in ("red", "green", "blue")], np.float32); gain = np.float32(2.0 ** -float(adj.get("print_ev", 0.0))) * (10.0 ** (-0.025 * pts)).astype(np.float32)
        if kind == "slide":  # the slide as it looks on the light: its own tone, no second curve
            H = 10.0 ** -np.minimum(E, 4.0) * gain
        else:
            H = TC.expose(self._mono(E, kind), tr["gamma"]) * gain
        g = GR.make(adj)
        if g is not None:  # grade.py works in paper exposure (more = darker)
            ev = tm["ev"] if kind != "slide" else 1.0; x = np.log10(np.maximum(H * np.float32(ev) / TC.MID, 1e-6)); H = (10.0 ** -g(-x, 0.0) * TC.MID / ev).astype(np.float32)
        if kind == "slide":
            return np.clip(H, 0, 1).astype(np.float32)
        return TC.render(H, tm)

    @staticmethod
    def _mono(E, kind):
        """One record on black-and-white film: the three channels' mean (less grain than one), equal in R, G, B."""
        return np.repeat(E.mean(-1, keepdims=True), 3, -1) if kind == "bw_negative" else E

    def _positive(self, s, D, adj):
        return self._trichrome(s, D, adj)

    def _jpeg(self, p3, q=90):
        return output.encode_jpeg(np.clip(p3, 0, 1).astype(np.float32), q, self.icc)

    def _negative_view(self, rgb):
        """The scan as the camera saw it (the negative on the light), display-referred, for 'before'."""
        s = self.current; L = np.asarray(s.cal["light_centre"], np.float32); T = np.clip(rgb / L, 0, 1)
        return colour.cctf_encoding(T, function="sRGB")

    def view(self, adj):
        s = self.current; t = time.time(); adj = dict(ADJUST_DEFAULTS, **adj)
        b = self._jpeg(self._positive(s, s.small_D, adj)); s.seconds["color"] = round(time.time() - t, 3); return b

    def before(self, adj):
        s = self.current; x = cv2.resize(s.rgb, (s.small_D.shape[1], s.small_D.shape[0]), interpolation=cv2.INTER_AREA)
        return output.encode_jpeg(colour.cctf_decoding(self._negative_view(x), function="sRGB").astype(np.float32), 90, None)


    def crop(self, adj, x0, y0, w, h, which="film"):
        s = self.current; adj = dict(ADJUST_DEFAULTS, **adj); H, W = s.D.shape[:2]; w, h = max(1, min(int(w), W, 2048)), max(1, min(int(h), H, 2048))
        x0 = int(np.clip(x0, 0, W - w)); y0 = int(np.clip(y0, 0, H - h))
        if which == "before":
            return output.encode_jpeg(colour.cctf_decoding(self._negative_view(s.rgb[y0:y0 + h, x0:x0 + w]), function="sRGB").astype(np.float32), 90, None)
        self._trichrome(s, s.small_D, adj); return self._jpeg(self._trichrome(s, s.D[y0:y0 + h, x0:x0 + w], adj), 92)

    # ---- 6 output
    def export(self, adj, fmt, out_dir):
        s = self.current; adj = dict(ADJUST_DEFAULTS, **adj); t = time.time(); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        self.status(engine="output", message="Turning the three records positive at full resolution")
        self._positive(s, s.small_D, adj)  # frame cast and metering from the preview, so the export matches it
        p3 = np.clip(self._positive(s, s.D, adj), 0, 1).astype(np.float32); stem = f"{s.path.stem}_{s.tri['kind']}"
        if fmt == "jxl":
            p = out_dir / f"{stem}.jxl"; output.write_jxl(p3, p)
        elif fmt == "tiff":
            import tifffile
            p = out_dir / f"{stem}.tif"; tifffile.imwrite(p, (output.srgb_oetf(p3) * 65535 + 0.5).astype(np.uint16), photometric="rgb", iccprofile=self.icc)
        else:
            p = out_dir / f"{stem}.jpg"; p.write_bytes(output.encode_jpeg(p3, 96, self.icc))
        mask_path = None
        if s.mask is not None and s.mask.any():
            mask_path = out_dir / f"{stem}_dustmask.png"; cv2.imwrite(str(mask_path), s.mask * 255)
        rec = dict(file=p.name, source=s.path.name, format=fmt, bytes=p.stat().st_size, shape=list(p3.shape), seconds=round(time.time() - t, 1), adjust=adj, physics=s.physics,
                   module="reversalforge", calibration=dict(source=s.cal.get("source"), base_T=s.cal.get("base_T"), neutral_correction=round(s.neutral, 3), denoise=s.denoise, frame_box=list(map(int, s.box)), orient=list(s.orient)),
                   inversion=s.inversion,
                   dust=dict(s.dust_rep or {}, mask=mask_path.name if mask_path else None), timing=s.timing,
                   when=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(out_dir / "history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        s.seconds["output"] = rec["seconds"]; rec["path"] = str(p); return rec


def main(argv=None):
    """Turn every picture of a scanned roll positive. Usage: python src/reversalforge/rstudio.py <scan folder or files> <out folder>
    [--kind auto|colour_negative|clear_negative|bw_negative|slide] [--format jpeg|jxl|tiff] [--mirror] [--turns 0-3]"""
    import argparse
    a = argparse.ArgumentParser(description=main.__doc__); a.add_argument("scans", nargs="+"); a.add_argument("out")
    a.add_argument("--kind", default="auto", choices=("auto",) + tuple(KINDS)); a.add_argument("--format", default="jpeg", choices=[f["id"] for f in FORMATS])
    a.add_argument("--mirror", action="store_true"); a.add_argument("--turns", type=int, default=0); a = a.parse_args(argv)
    files = []
    for x in map(Path, a.scans):
        if x.is_dir():
            raws = sorted(f for f in x.iterdir() if f.suffix.lower() in RAW_EXT); files += adapt.picture_files(raws[0]) if raws else []
        else:
            files.append(x)
    st = Studio(status=lambda **k: None)
    for f in files:
        st.open(f, dict(kind=a.kind, mirror=a.mirror, turns=a.turns)); r = st.export({}, a.format, a.out); print(r["file"], r["seconds"], "s")


if __name__ == "__main__":
    main()
