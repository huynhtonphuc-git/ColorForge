"""Artificial scans of film (raw DNG files made from cached film densities), and what the Python 2.0 ReversalForge reads from them.
Three rolls: with a frame of blank film, with frames of the bare light, and with sprocket holes only. Private: output/rust_golden/scan_*.
Usage: env/cf/python.exe rust/tools/golden_scan.py"""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bake_reversalforge  # noqa: F401  sets the paths
import cv2
import numpy as np

import cfb
import rstudio as RS
import scan

OUT = bake_reversalforge.ROOT / "output/rust_golden"; ROLLS = bake_reversalforge.ROOT / "output/reversalforge_rolls"
H, W = 2000, 3000
LIGHT = np.array([.62, .84, .50]); BLACK, WHITE = 512, 16383


def dng(path, cfa, iso, exposure):
    px = (cfa * (WHITE - BLACK) + BLACK + .5).clip(0, WHITE).astype("<u2").tobytes(); data = b""; tags = []; base = 8
    s = lambda v: struct.pack(f"<{len(v)}H", *v); l = lambda v: struct.pack(f"<{len(v)}I", *v); r = lambda v: b"".join(struct.pack("<iI", round(x * 10000), 10000) for x in v)
    t = lambda v: v.encode() + b"\0"
    ent = [(254, 4, 1, l([0])), (256, 4, 1, l([W])), (257, 4, 1, l([H])), (258, 3, 1, s([16])), (259, 3, 1, s([1])), (262, 3, 1, s([32803])), (271, 2, None, t("SONY")), (272, 2, None, t("NEX-5R")), (273, 4, 1, None), (274, 3, 1, s([1])), (277, 3, 1, s([1])), (278, 4, 1, l([H])), (279, 4, 1, l([len(px)])), (284, 3, 1, s([1])),
           (33421, 3, 2, s([2, 2])), (33422, 1, 4, bytes([0, 1, 1, 2])), (34665, 4, 1, None), (50706, 1, 4, bytes([1, 4, 0, 0])), (50708, 2, None, t("SONY NEX-5R")), (50714, 4, 1, l([BLACK])), (50717, 4, 1, l([WHITE])), (50721, 10, 9, r([.6129, -.1545, -.0418, -.4930, 1.2490, .2743, -.0977, .1693, .6615])), (50728, 5, 3, b"".join(struct.pack("<II", round(x * 10000), 10000) for x in (.48, 1, .6))), (50778, 3, 1, s([21]))]
    exif = [(33434, 5, 1, struct.pack("<II", 1, round(1 / exposure))), (34855, 3, 1, s([iso]))]

    def ifd(ent, at, extra):
        n = len(ent); out = struct.pack("<H", n); tail = b""; pos = at + 2 + 12 * n + 4
        for tag, ty, c, v in ent:
            v = extra.get(tag, v); c = c or len(v)
            if len(v) <= 4: val = v.ljust(4, b"\0")
            else: val = l([pos + len(tail)]); tail += v + b"\0" * (len(v) % 2)
            out += struct.pack("<HHI", tag, ty, c) + val
        return out + l([0]) + tail
    x = {273: l([0]), 34665: l([0])}; n0 = len(ifd(ent, 8, x)); n1 = len(ifd(exif, 8 + n0, {})); x = {273: l([8 + n0 + n1]), 34665: l([8 + n0])}
    path.write_bytes(b"II*\0" + l([8]) + ifd(ent, 8, x) + ifd(exif, 8 + n0, {}) + px)


def small(rid, k):
    z = np.load(sorted((ROLLS / f"{rid}_small").glob("*.npz"))[k]); return z["D"].astype(np.float32), z["base_T"]


def frame(rng, D, base, view_mm, holder, skew, light=False, marks=True):
    """One shot: view_mm of film across the sensor, the picture in the middle."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); u, v = x / W * 2 - 1, y / H * 2 - 1
    flat = np.exp(.06 * u - .03 * v - .05 * u * u - .07 * v * v + .02 * u * v + .1 * np.exp(-((np.abs(u) - .9) / .1) ** 2))[..., None] * LIGHT
    if not light:
        mm = W / view_mm; d = np.zeros((H, W, 3), np.float32); cx, cy = W / 2 + holder * .2, H / 2
        if D is not None:
            pw, ph = int(36 * mm), int(24 * mm); p = cv2.resize(D, (pw, ph), interpolation=cv2.INTER_CUBIC)
            for off in (-38, 0, 38):
                x0, y0 = int(cx - pw / 2 + off * mm), int(cy - ph / 2); a, b = max(0, -x0), min(pw, W - x0); c, e = max(0, -y0), min(ph, H - y0)
                if b > a: d[y0 + c:y0 + e, x0 + a:x0 + b] = p[c:e, a:b]
        g = rng.normal(size=(H, W, 4)).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), .8) / .35; d += .012 * (g[..., 3:] * .7 + g[..., :3] * .7) * np.sqrt(np.clip(d, .05, 2))
        t = base * 10 ** -d
        hole = np.zeros((H, W), np.uint8); hw, hh = 1.98 * mm, 2.8 * mm
        for k in range(-6, 7):
            hx = cx + (k + .3) * 4.75 * mm
            for hy in (cy - 12.69 * mm - hh, cy + 12.69 * mm): cv2.rectangle(hole, (int(hx - hw / 2), int(hy)), (int(hx + hw / 2), int(hy + hh)), 1, -1)
        t = np.where(hole[..., None] > 0, 1.0, t)
        t = t + .03 * cv2.GaussianBlur(cv2.resize(hole.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 2 * mm / 8).repeat(8, 0).repeat(8, 1)[..., None]  # flare around the holes
        M = cv2.getRotationMatrix2D((W / 2, H / 2), skew, 1.0); t = cv2.warpAffine(t.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if D is None: t[int(.19 * H):int(.19 * H) + 24] *= .1  # a mark that tells blank film from bare light
        if marks:
            m = np.zeros((H, W), np.float32)
            for _ in range(25): cv2.circle(m, (int(rng.uniform(.15, .85) * W), int(rng.uniform(.15, .85) * H)), int(rng.integers(3, 9)), float(rng.uniform(.4, .9)), -1, cv2.LINE_AA)
            for _ in range(3):
                a = rng.uniform(0, 6.28); c0 = np.array([rng.uniform(.2, .8) * W, rng.uniform(.2, .8) * H]); q = np.linspace(0, 1, 40); pts = c0 + np.stack([130 * np.cos(a + 2 * q) * q, 130 * np.sin(a + 2 * q) * q], 1)
                cv2.polylines(m, [pts.astype(np.int32)], False, .5, 4, cv2.LINE_AA)
            t = t * 10 ** -(cv2.GaussianBlur(m, (0, 0), 1)[..., None] * np.array([.95, .94, 1.1]))
        t[:, :holder] = .0005; rgb = flat * t
    else: rgb = flat
    cfa = np.empty((H, W), np.float32); cfa[::2, ::2] = rgb[::2, ::2, 0]; cfa[::2, 1::2] = rgb[::2, 1::2, 1]; cfa[1::2, ::2] = rgb[1::2, ::2, 1]; cfa[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return cfa + rng.normal(size=cfa.shape) * np.sqrt(3e-5 * cfa + 1e-7)


def make(name, rid, view, blank, lights, skew):
    d = OUT / f"scan_{name}"; d.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(5); n = 0
    def put(*a, **k):
        nonlocal n; n += 1; f = d / f"DSC{n:05}.dng"
        if not f.exists(): dng(f, frame(rng, *a, **k), 100, 1 / 30)
        return f
    base = small(rid, 0)[1]
    if blank: put(None, base, view, 60, skew, marks=False)
    for _ in range(lights): put(None, None, view, 0, 0, light=True)
    return [put(small(rid, 3 + 3 * i)[0], base, view, 60 + 7 * i if blank else 0, skew) for i in range(9)]


def main():
    scan.ROLL_DIR = OUT / "scan_cache"
    for name, rid, view, blank, lights, skew in (("blank", "7b3be00ca134ab43", 48, True, 2, .6), ("light", "e7712f39b4eea532", 33, False, 2, 0), ("holes", "bd76aecbd2f03a3a", 42, False, 0, 0)):
        files = make(name, rid, view, blank, lights, skew); st = RS.Studio()
        for tag, f, phys in (("off", files[1], dict(denoise="off")), ("on", files[4], {}), ("cut", files[1], dict(denoise="off", dust="off", mirror=True, turns=1, angle=2.5, crop=[.1, .05, .9, .8]))):
            s = st.open(f, phys); p3 = st._positive(s, s.small_D, RS.ADJUST_DEFAULTS); roll = RS.adapt.analyse(s.path, "auto", st.status); c = s.cal
            cfb.write(OUT / f"scan_{name}_{tag}.cfb", dict(D=s.Dcam[::2, ::2], D0=s.Dcam0[::2, ::2], mask=s.mask0.astype(np.uint8), rgb=s.rgb[::4, ::4] / np.asarray(c["light_centre"], np.float32), view=p3.astype(np.float32)),
                      dict(file=f"scan_{name}/{f.name}", phys=dict(RS.PHYSICS_DEFAULTS, **phys), light=list(map(float, c["light_centre"])), base_T=list(map(float, c["base_T"])), measured=bool(c.get("base_measured")), skew=float(c.get("skew", 0)), source=c.get("source"), box=list(map(int, s.box)), neutral=s.neutral, dust=s.dust_rep, kind=s.tri["kind"], film=s.film, film_id=roll["film_id"], grey=s.inversion["grey_line"], roll_base=roll["base_T"]))
            print(name, tag, s.box, c.get("source"), np.round(c["light_centre"], 4), np.round(c["base_T"], 4), c.get("skew"), s.tri["kind"], s.film, s.dust_rep, flush=True)


if __name__ == "__main__":
    main()
