"""Checks the Rust file writers against the Python ones: python rust/tools/check_out.py <folder written by the cf-out example> <golden .cfb>"""
import io, sys
from pathlib import Path

import imagecodecs as ic
import numpy as np
import rawpy
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src/colorforge"), str(ROOT / "rust/tools")]
import cfb, output

D = Path(sys.argv[1]); g = cfb.read(sys.argv[2])[0]; sdr, hdr = np.clip(g["dev_lightbox"], 0, 1), g["dev_hdr"]; bad = []


def check(name, ok, text):
    print("ok  " if ok else "BAD ", name, text); bad.extend([] if ok else [name])


icc = output.icc_profile("p3", "ColorForge Display P3"); check("icc", (D / "a.icc").read_bytes() == icc, f"{len(icc)} bytes")
want = (output.srgb_oetf(sdr) * 255).round()
for n, q, c in (("a.jpg", 96, icc), ("b.jpg", 90, None)):
    a = np.asarray(Image.open(D / n), float); b = np.asarray(Image.open(io.BytesIO(output.encode_jpeg(sdr, q, c))), float)
    check(n, abs(a - want).mean() < 1.05 * abs(b - want).mean() + 0.02 and (Image.open(D / n).info.get("icc_profile") == c), f"error {abs(a - want).mean():.3f} levels, Python {abs(b - want).mean():.3f}")
x = ic.jpegxl_decode((D / "a.jxl").read_bytes()).astype(int); w = (output.srgb_oetf(sdr) * 65535 + 0.5).astype(np.uint16).astype(int)
check("a.jxl", x.dtype.kind == "i" and x.shape == w.shape and abs(x - w).max() <= 1, f"largest difference {abs(x - w).max()} of 65535; {(D / 'a.jxl').stat().st_size} bytes")
p = D / "py_hdr.jpg"; output.write_hdr_jpeg(sdr, hdr, p); top = np.clip(hdr, 0, 64)
dec = lambda f: np.asarray(ic.ultrahdr_decode(f.read_bytes(), dtype="float16", transfer=ic.ULTRAHDR.CT.LINEAR), float)[..., :3]
a, b = dec(D / "a_hdr.jpg"), dec(p); e = lambda v: np.median(abs(v - top) / (top + 0.02)) * 100
check("a_hdr.jpg", a.shape == b.shape and e(a) < e(b) + 0.5, f"HDR peak {a.max():.2f} (Python's file {b.max():.2f}, wanted {top.max():.2f}); typical error {e(a):.2f} %, Python {e(b):.2f} %; {(D / 'a_hdr.jpg').stat().st_size} against {p.stat().st_size} bytes")
q = D / "py.dng"; output.write_linear_dng(hdr, q)
r = [rawpy.imread(str(f)) for f in (D / "a.dng", q)]; a, b = (v.raw_image.astype(int) for v in r)
check("a.dng", a.shape == b.shape and abs(a - b).max() <= 1, f"largest difference {abs(a - b).max()} of 65535")
import tifffile
t = [tifffile.TiffFile(f).pages[0].tags for f in (D / "a.dng", q)]
for k in (50706, 50707, 50717, 50721, 50728, 50730, 50778, 50940, 50964):
    u, v = (np.ravel(np.array(list(z[k].value) if isinstance(z[k].value, bytes) else z[k].value, float)) for z in t); check(f"dng tag {k}", np.allclose(u, v, atol=1), f"{u[:4]}")
sys.exit(f"outside tolerance: {bad}" if bad else 0)
