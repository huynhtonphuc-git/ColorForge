"""Reference outputs of the Python 2.0 engine, for the Rust tests to match. Private: written to output/rust_golden (never published).
Usage: env/cf/python.exe rust/tools/golden.py ops|dng|chrome [film ...]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src/colorforge"), str(ROOT / "src/chromeforge")]
import cv2
import numpy as np

import cfb

OUT = ROOT / "output/rust_golden"; DNG = ROOT / "samples/IMG_20261104_105228.dng"; UPX = 8.8


def ops():
    import first_developer_pde as pde
    import grain_field
    from scipy import fft
    r = np.random.default_rng(7); x = np.cumsum(r.standard_normal((211, 317, 3), np.float32), 1) * np.float32(.1); a = dict(x=x)
    for s in (0.4, 1.5, 6.3, 22.7):
        a[f"blur_{s}"] = cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT)
    a["blur101_1.5"] = cv2.GaussianBlur(x[..., 0], (0, 0), 1.5)
    a["area"] = cv2.resize(x, (123, 77), interpolation=cv2.INTER_AREA); a["area_int"] = cv2.resize(x[:210, :316], (158, 105), interpolation=cv2.INTER_AREA)
    a["linear"] = cv2.resize(x, (700, 500), interpolation=cv2.INTER_LINEAR)
    pad = 20; shape = (fft.next_fast_len(211 + 40, real=True), fft.next_fast_len(317 + 40, real=True)); f = pde._radial_freqs(shape, UPX)
    a["fft"] = pde._fft_filter(x[..., 0], 1 / (1 + np.float32((2 * np.pi * 7.5) ** 2) * f * f), pad, shape); a["fft_shape"] = np.array(shape, np.int32)
    a["normal"] = np.random.default_rng(0).standard_normal(200000, np.float32); a["normal1"] = np.random.default_rng(1).standard_normal(1000, np.float32)
    for s in (0.05, 0.2, 0.5, 1.7):
        a[f"cloud_{s}"] = grain_field.cloud_field((200, 300), s, np.random.default_rng(3))
    a["apvar"] = np.array([grain_field.aperture_variance(c, UPX) for c in (1.0, 3.0, 5.0, 15.0, 60.0)])
    yy, xx = np.mgrid[0:211, 0:317].astype(np.float32); a["lanczos"] = cv2.remap(x[..., 0], xx * 0.98 + 2.3, yy * 1.02 - 1.7, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    cfbw("ops", a)


def cfbw(name, a, meta=None):
    cfb.write(OUT / f"{name}.cfb", a, meta); print(name, {k: v.shape for k, v in a.items()}, flush=True)


def dng():
    import cf_dng
    import denoise
    import ingest
    import route
    cfa, tg, _ = cf_dng.read_dng(str(DNG)); img, rep, _, _ = cf_dng.to_cf_scene(str(DNG)); M, _ = cf_dng.camera_to_xyz_d50(tg)
    dn = denoise.RawDenoiser("CPU"); den, rep2, _, _ = cf_dng.to_cf_scene(str(DNG), route.auto_denoiser(lambda: dn, True)); print(rep2["denoise"])
    y, x = 1200, 900
    cfbw("dng", dict(cfa=cfa[1000:1400, 1000:1600], scene=img[y:y + 400, x:x + 600], denoised=den[y:y + 400, x:x + 600], M=M, mean=img.mean((0, 1)).astype(np.float64), mean_dn=den.mean((0, 1)).astype(np.float64)),
         dict(shape=list(img.shape), crop=[y, x], report={k: rep[k] for k in ("colour", "stats", "lens_correction")}, denoise={k: rep2["denoise"][k] for k in ("strength", "snr18")}))


def chrome(films):
    import studio
    from cf_dng import to_cf_scene
    p = OUT / "scene.npy"
    if not p.exists():
        np.save(p, to_cf_scene(str(DNG))[0][1000:1400, 900:1500])
    sc = np.load(p); import os; os.environ["COLORFORGE_COMPUTE"] = "cpu"; st = studio.Studio(); import film
    for spec in films:
        fid, _, tex = spec.partition("+"); phys = dict(studio.PHYSICS_DEFAULTS, film=fid, real_film_texture=bool(tex), **studio.film_defaults(fid)); st.use(fid)
        s = studio.Session("x"); s.scene = sc; s.rep = {}; s.auto_ev, s.exp_rep = film.auto_exposure(sc, st.stock); s.ev_stock = (studio.FILM_STOCK[fid], "auto"); st.current = s; a = dict(scene=sc)
        keep = studio.acutance.um_per_px; studio.acutance.um_per_px = lambda shape, frame_long_mm=36.0: UPX
        try:
            st.run_physics(s, dict(phys, grain=0.0, real_film_texture=False)); a["nograin"] = s.logH.copy()
            if tex:  # film_resolution would shrink this small crop: keep its size
                import first_developer_pde as pde; fr = pde.film_resolution; pde.film_resolution = lambda *q, **k: (10 ** 6, fr(*q, **k)[1]); a["film_px"] = np.array([fr(st.stock, pde.build_params(st.stock, None if st.stock.process == "K-14" else studio.pde_profile(fid), texture=True))[0]], np.int32)
            st.run_physics(s, phys); a["logH"] = s.logH.copy(); a["ev"] = np.array([s.auto_ev])
            adj = dict(studio.ADJUST_DEFAULTS); moved = dict(adj, exposure=0.4, temp=30.0, tint=-20.0, contrast=25.0, low=-30.0, mid=15.0, high=20.0, saturation=20.0, vibrance=30.0, hl_hue=40.0, hl_amt=30.0, sh_hue=220.0, sh_amt=40.0)
            for v in (("lightbox",) if tex else ("lightbox", "scan", "projected", "projector")):
                a["dev_" + v] = np.asarray(st.develop(s.logH, dict(adj, view=v), upx=UPX), np.float32)
            a["dev_moved"] = np.asarray(st.develop(st._graded(moved, s.logH), moved, upx=UPX), np.float32)
            a["dev_hdr"] = np.asarray(st.develop(s.logH, adj, hdr=True, upx=UPX) if tex else st.develop(s.logH, adj, st.lut_hdr, hdr=True) * np.float32(st._hdr_scale("lightbox")), np.float32)
        finally:
            studio.acutance.um_per_px = keep
            if tex:
                pde.film_resolution = fr
        cfbw("chrome_" + spec, a, dict(physics=phys, moved=moved, upx=UPX))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"ops": ops, "dng": dng}[sys.argv[1]]() if sys.argv[1] != "chrome" else chrome(sys.argv[2:])
