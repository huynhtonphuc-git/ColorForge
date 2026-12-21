"""Fast print for the app: the exact print stage (runner.print_*) sampled on two 3D grids and interpolated.
  A  negative dye amounts (C, M, Y) -> log10 paper exposure           depends on film and paper only
  glare on the linear paper exposure (whole picture, as runner.print_glare)
  B  log10 paper exposure (R, G, B) -> display-linear Display P3      depends on paper, timing, calibration and the grade
Printer lights and print exposure are gains on the paper exposure, so they are log offsets between A and B. Accuracy against the
exact per-pixel path is checked by research/analysis/negaforge/fastprint_check.py."""
import os
import numpy as np, colour
from scipy.ndimage import map_coordinates
import runner as RN

NA, NB = 24, 33  # grid points per axis
D50 = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D50"]
P3 = colour.RGB_COLOURSPACES["Display P3"]


def _grid(lo, hi, n):
    return [np.linspace(a, b, n) for a, b in zip(lo, hi)]


def _sample(axes):
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1); return g.reshape(-1, 1, 3)


def _interp(img, axes, table):
    """Trilinear lookup of img (..., 3) in table (n, n, n, k) defined on per-channel axes."""
    sh = img.shape[:-1]; flat = img.reshape(-1, 3); n = flat.shape[0]; out = np.empty((n, table.shape[-1]), table.dtype)

    def run(sl):  # per pixel: row blocks on threads (np.interp and map_coordinates release the GIL), same numbers as one call
        c = [np.interp(flat[sl, k], axes[k], np.arange(len(axes[k]), dtype=np.float64)) for k in range(3)]
        for j in range(table.shape[-1]):
            out[sl, j] = map_coordinates(table[..., j], c, order=1, mode="nearest")
    RN._pmap(run, [slice(i, min(i + RN.STRIP_PX, n)) for i in range(0, n, RN.STRIP_PX)])
    return out.reshape(*sh, table.shape[-1])


def lut_a(st, D_lo, D_hi, print_cfg):
    """log10 paper exposure for dye amounts across the negative's range (printer points and exposure excluded: offsets later)."""
    axes = _grid(D_lo, D_hi, NA); pc = _plain(print_cfg)
    H = RN.print_exposure(_sample(axes), st, pc)[:, 0]
    return axes, np.log10(np.maximum(H, 1e-12)).reshape(NA, NA, NA, 3)


def lut_b(st, h_lo, h_hi, print_cfg, grade):
    """Display-linear P3 of the print for paper exposures across [h_lo, h_hi] (log10, per channel)."""
    axes = _grid(h_lo, h_hi, NB)
    r = RN.print_from_exposure(10.0 ** _sample(axes), st, print_cfg, grade=grade)
    p3 = colour.XYZ_to_RGB(r["XYZ_print"][:, 0], P3, illuminant=D50, chromatic_adaptation_transform="Bradford", apply_cctf_encoding=False)
    return axes, p3.reshape(NB, NB, NB, 3)


def _plain(pc):
    """The same print settings without exposure and printer points, which are applied as log offsets."""
    import dataclasses
    return dataclasses.replace(pc, exposure_slide_ev=0.0, print_exposure_ev=0.0, use_printer_points=False)


def offsets(pc):
    """log10 paper-exposure offsets of print exposure (EV) and printer points (0.025 log per point)."""
    o = np.full(3, (float(pc.exposure_slide_ev) + float(pc.print_exposure_ev)) * np.log10(2.0))
    if pc.use_printer_points:
        o = o + 0.025 * (np.array(pc.printer_points_rgb, float) - 25.0)
    return o


def glare(logH, pc):
    """runner.print_glare on the linear exposure, back to log."""
    return np.log10(np.maximum(RN.print_glare(10.0 ** logH, pc), 1e-12))


NU = 48  # uniform grid for table B (one range for all channels, as ChromeForge's 3D LUT code expects)


def lut_b_uniform(st, lo, hi, print_cfg, grade):
    """Table B on one shared log-exposure range [lo, hi] for all channels: ChromeForge's LUT format (grid = (lo, hi, n))."""
    ax = np.linspace(lo, hi, NU); r = RN.print_from_exposure(10.0 ** _sample([ax, ax, ax]), st, print_cfg, grade=grade)
    p3 = colour.XYZ_to_RGB(r["XYZ_print"][:, 0], P3, illuminant=D50, chromatic_adaptation_transform="Bradford", apply_cctf_encoding=False)
    return (float(lo), float(hi), NU), np.ascontiguousarray(p3.reshape(NU, NU, NU, 3), np.float32)


_GPU = {}


def apply_b(logH, grid, table):
    """Table B on the GPU (ChromeForge's develop kernel with every slider off and gamut compression a pass-through) or on the CPU."""
    if "dev" not in _GPU:
        try:
            if os.environ.get("COLORFORGE_COMPUTE", "").lower() == "cpu":
                raise RuntimeError("cpu")
            import gpu
            gpu.device(); _GPU["dev"] = gpu
        except Exception:
            _GPU["dev"] = None
    if _GPU["dev"] is not None:
        try:
            return _GPU["dev"].develop(np.asarray(logH, np.float32), np.zeros(3, np.float32), table, grid, np.eye(3, dtype=np.float32), gamut_scale=1e6)
        finally:  # the kernel keeps each table's buffer by id; a grade makes a new table per slider move, so free it
            _GPU["dev"]._res.pop(("lut", id(table)), None)
    import film
    return film.apply_lut_cpu(np.asarray(logH, np.float32), dict(grid=grid, p3=table), "p3")
