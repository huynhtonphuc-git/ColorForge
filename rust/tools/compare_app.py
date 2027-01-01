"""The whole Rust app against the Python app over HTTP: python rust/tools/compare_app.py <rust port> <python port> <raw file>... Start both first."""
import io, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def call(port, path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode()); return urllib.request.urlopen(r, timeout=300).read()


def idle(port):
    while True:
        s = json.loads(call(port, "/api/state"))
        if s["error"]:
            raise SystemExit(f"{port}: {s['error']}")
        if s["ready"] and not s["busy"]:
            return s
        time.sleep(0.2)


ADJ = dict(hl_hue=0, hl_amt=0, mid_hue=0, mid_amt=0, sh_hue=0, sh_amt=0, exposure=0, temp=0, tint=0, contrast=0, low=0, mid=0, high=0, saturation=0, vibrance=0, view="lightbox")
MOVED = dict(ADJ, hl_hue=40, hl_amt=30, exposure=0.5, temp=20, contrast=20, saturation=15, view="projected"); img = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), float)


def run(port, f, film, changes):
    t = time.time(); d = next(x for x in idle(port)["films"] if x["id"] == film)["defaults"]
    phys = dict(film=film, lens=True, camera_sharp=False, grain=d["grain"], micro=d["micro"], clarity=0.0, deblur=True, interimage=d["interimage"], denoise="auto", real_film_texture=False, **{}) | changes
    call(port, "/api/open", dict(path=str(Path(f).resolve()), physics=phys)); s = idle(port); c = s["capture"]; q = lambda a: urllib.parse.urlencode(a)
    x, y = c["width"] // 2 - 350, c["height"] // 2 - 250; tile = f"&x={x}&y={y}&w=700&h=500"
    out = dict(view=call(port, "/api/view.jpg?" + q(ADJ)), moved=call(port, "/api/view.jpg?" + q(MOVED)), crop=call(port, "/api/crop.jpg?which=film&" + q(ADJ) + tile), before=call(port, "/api/before.jpg?" + q(ADJ)))
    return s, {k: img(v) for k, v in out.items()}, time.time() - t


if __name__ == "__main__":
    R, P = sys.argv[1:3]
    for f in sys.argv[3:]:
        for film, ch in (("k14", {}), ("velvia50", dict(clarity=0.4)), ("provialegacy", {}), ("e100", dict(real_film_texture=True))):
            rs, a, ta = run(R, f, film, ch); ps, b, tb = run(P, f, film, ch)  # one after the other, so the times are fair
            print(f"{Path(f).name[:30]} {film:13} EV {rs['auto_ev']} / {ps['auto_ev']}  size {rs['capture']['width']}x{rs['capture']['height']} / {ps['capture']['width']}x{ps['capture']['height']}  time {ta:.1f} s / {tb:.1f} s")
            for k in a:
                x, y = a[k], b[k]; h, w = min(x.shape[0], y.shape[0]), min(x.shape[1], y.shape[1]); x, y = x[:h, :w], y[:h, :w]
                print(f"    {k:7} difference {abs(x - y).mean():.2f} levels of 255, average shift {np.round((x - y).mean((0, 1)), 2)}")
