"""Finds how Lensfun's automatic scale follows from its unscaled mapping, over many lenses. Research aid for crates/raw/src/lens.rs."""
import lensfunpy, numpy as np
db = lensfunpy.Database(); r = np.random.default_rng(1); W, H = 1200, 800; out = []
lenses = [l for l in db.lenses if str(l.type).endswith("RECTILINEAR")]
for l in [lenses[i] for i in r.choice(len(lenses), 160, replace=False)]:
    f = float(l.min_focal)
    if f <= 0: continue
    def mk(scale, flags=lensfunpy.ModifyFlags.ALL):
        m = lensfunpy.Modifier(l, l.crop_factor, W, H); m.initialize(f, 5.6, 1000.0, scale, pixel_format=np.float32, flags=flags); return m
    a, b = mk(1.0).apply_geometry_distortion(), mk(0.0).apply_geometry_distortion()
    if b is None: continue
    cx, cy = (W - 1) / 2, (H - 1) / 2
    if a is None: yy, xx = np.mgrid[0:H, 0:W]; a = np.stack([xx, yy], -1).astype(np.float32)
    # the scaled map at p equals the unscaled map at c + (p - c) / s ; find s at a mid radius on the x axis
    xs = np.arange(W); row = (a[400, :, 0] + a[399, :, 0]) / 2; target = (b[400, 1100, 0] + b[399, 1100, 0]) / 2
    s = (1100 - cx) / (np.interp(target, row, xs) - cx)
    tca = l.interpolate_tca(f) is not None
    dist = l.interpolate_distortion(f)
    # directions: radius (unscaled map, by extrapolated radial function) whose mapped radius meets the frame edge
    def need(d):
        m = lensfunpy.Modifier(l, l.crop_factor, W, H); m.initialize(f, 5.6, 1000.0, 1.0, pixel_format=np.float32, flags=lensfunpy.ModifyFlags.DISTORTION)
        g = m.apply_geometry_distortion()
        if g is None: return 1.0
        rr = np.hypot(np.mgrid[0:H, 0:W][1] - cx, np.mgrid[0:H, 0:W][0] - cy).ravel()[::97]; q = np.hypot(g[..., 0] - cx, g[..., 1] - cy).ravel()[::97]
        o = np.argsort(rr); c = np.polyfit(rr[o][1:], q[o][1:] / rr[o][1:], 6); lo, hi = d * .5, d * 2
        x = np.linspace(d * .6, d * 1.4, 20001); y = x * np.polyval(c, x); i = np.argmin(np.abs(y - d)); return d / x[i]
    ns = {"edgeW": need(W / 2), "edgeH": need(H / 2), "corner": need(np.hypot(W, H) / 2), "edgeW1": need(cx), "edgeH1": need(cy), "corner1": need(np.hypot(cx, cy))}
    best = max(ns["edgeW"], ns["edgeH"], ns["corner"]); out.append((s / best, tca, dist.model.name if dist else None, s, best, l.model))
for t in (True, False):
    v = np.array([o[0] for o in out if o[1] == t and o[2] and o[2] != "NONE"]); print("with colour correction" if t else "without", len(v), "ratio median", np.median(v), "5-95 %", np.percentile(v, [5, 95]))
for o in sorted(out, key=lambda o: -abs(o[0] - np.median([q[0] for q in out])))[:8]: print(o)
