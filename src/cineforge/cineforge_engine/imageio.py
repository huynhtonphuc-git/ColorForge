"""Image loading and saving. Paths with spaces or non-ASCII characters are safe (bytes in/out)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .color.spaces import ACES2065_1, WORKING, SRGB, RGBSpace, convert, srgb_eotf


def load_image(path, input_space: RGBSpace = SRGB, working: RGBSpace = WORKING) -> np.ndarray:
    """Load 8/16-bit sRGB-style encoded images (PNG, JPEG, TIFF) -> linear working space, float32.

    Float images are taken as already linear in `input_space`. Camera RAW files go to load_raw().
    """
    if Path(path).suffix.lower() in RAW_EXT:
        return load_raw(path, working)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)   # applies EXIF orientation
    if img is None:
        raise ValueError(f"could not decode image: {path}")
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:
        img = img[..., :3]
    img = img[..., ::-1]  # BGR -> RGB
    if img.dtype == np.uint8:
        lin = srgb_eotf(img.astype(np.float32) / 255.0)
    elif img.dtype == np.uint16:
        lin = srgb_eotf(img.astype(np.float32) / 65535.0)
    elif img.dtype.kind == "f":
        lin = img.astype(np.float32)
    else:
        raise ValueError(f"unsupported image dtype: {img.dtype}")
    return convert(lin.astype(np.float32), input_space, working).astype(np.float32)


RAW_EXT = {".dng", ".nef", ".nrw", ".cr2", ".cr3", ".arw", ".srf", ".sr2", ".raf", ".rw2", ".orf",
           ".pef", ".srw", ".3fr", ".iiq", ".erf", ".kdc", ".mrw", ".x3f"}


# Stops added to developed RAW so the photo's key sits where the camera's own JPEG puts it.
# Sensor data scaled to 1.0 = sensor white leaves metered grey well under 0.18 (highlight headroom).
# Provenance: MEASURED 2026-11-12, median of (embedded JPEG median - developed RAW median) over 10
# files from 10 bodies (tools/compare_tables.py); range 0.3 to 2.3 stops, so this is a coarse
# interim value, not a per-camera calibration. ISO 12232 alone predicts about 0.5.
RAW_BASELINE_STOPS = 1.2


def load_raw(path, working: RGBSpace = WORKING, half_size: bool = False,
             baseline_stops: float | None = None) -> np.ndarray:
    """Camera RAW -> scene-linear working space, float32. Needs the `rawpy` package (LibRaw).

    `baseline_stops` (default RAW_BASELINE_STOPS) is a plain gain applied after development; pass 0
    for sensor-referred data where 1.0 = sensor white.

    Developed with: camera white balance, linear gamma, no auto-brightening, no tone curve, output
    in ACES2065-1 (AP0) so the camera's full gamut survives; then AP0 -> working space.
    1.0 = sensor white (clipped highlights are exactly neutral 1, 1, 1).

    Not CIE XYZ: LibRaw's 16-bit output clips each channel at 1.0, and D65 white has Z = 1.089, so
    XYZ output turned every clipped highlight yellow (measured 2026-11-12, tools/verify_raw.py:
    white came out as sRGB 1.044, 0.996, 0.906). AP0 white is 1, 1, 1 and nothing clips; on
    unclipped pixels the result matches LibRaw's own linear sRGB to ~1e-5.
    """
    try:
        import rawpy
    except ImportError as e:
        raise RuntimeError("reading RAW files needs rawpy:  pip install rawpy") from e
    with open(path, "rb") as fh, rawpy.imread(fh) as raw:      # file object: safe for any path
        black = [float(b) for b in raw.black_level_per_channel]
        if max(black) - min(black) > 0.5 * max(black):         # real sensors: channels within ~15%
            # e.g. Canon EOS R6 III under LibRaw 0.22.1: black 0/58/145/113 -> strong pink cast
            import warnings
            warnings.warn(f"{Path(path).name}: LibRaw reports uneven black levels {black}; this body is "
                          "probably not supported yet and the colours are not to be trusted", stacklevel=2)
        ap0 = raw.postprocess(gamma=(1, 1), no_auto_bright=True, use_camera_wb=True, output_bps=16,
                              output_color=rawpy.ColorSpace.ACES, half_size=half_size)
    gain = 2.0 ** (RAW_BASELINE_STOPS if baseline_stops is None else baseline_stops)
    lin = ap0.astype(np.float32) * np.float32(gain / 65535.0)
    return convert(lin, ACES2065_1, working).astype(np.float32)


def read_exposure(path):
    """Exposure settings from EXIF: {"iso", "shutter", "aperture", "ev100"} or None if unreadable.

    ev100 = log2(N^2 / t) - log2(ISO / 100): the light level the camera exposed for. It is what
    separates a real night scene from a dark-looking day scene. Tries exifread, then Pillow
    (which reads JPEG/TIFF/DNG and many TIFF-based RAWs).
    """
    iso = t = n = None
    if Path(path).suffix.lower() in RAW_EXT:
        try:                                          # LibRaw parses every maker's metadata
            import rawpy
            with open(path, "rb") as fh, rawpy.imread(fh) as raw:
                o = raw.other
                iso, t, n = o.iso_speed, o.shutter_speed, o.aperture
        except Exception:
            pass
    try:
        if iso and t and n:
            raise LookupError
        import exifread
        with open(path, "rb") as fh:
            tags = exifread.process_file(fh, details=False)

        def val(k):
            v = tags.get(k)
            if v is None:
                return None
            x = v.values[0]
            return float(x.num) / float(x.den) if hasattr(x, "num") else float(x)
        iso, t, n = val("EXIF ISOSpeedRatings"), val("EXIF ExposureTime"), val("EXIF FNumber")
    except Exception:
        pass
    if not (iso and t and n):
        try:
            from PIL import Image
            with Image.open(path) as im:
                ex = im.getexif()
                sub = ex.get_ifd(0x8769)
            iso = iso or sub.get(34855) or ex.get(34855)
            t = t or sub.get(33434) or ex.get(33434)
            n = n or sub.get(33437) or ex.get(33437)
            if isinstance(iso, (tuple, list)):
                iso = iso[0]
        except Exception:
            pass
    try:
        iso, t, n = float(iso), float(t), float(n)
        if min(iso, t, n) <= 0:
            return None
    except (TypeError, ValueError):
        return None
    return {"iso": iso, "shutter": t, "aperture": n, "ev100": float(np.log2(n * n / t) - np.log2(iso / 100.0))}


def raw_preview(path, working: RGBSpace = WORKING, min_side: int = 600) -> np.ndarray:
    """The largest JPEG embedded in a RAW file -> linear working space, float32.

    This is the camera's own 8-bit rendering (tone curve and picture style baked in), NOT the raw
    sensor data. Use it for quick looks and for testing analysis without rawpy; never as a
    substitute for load_raw() when grading.
    """
    import io

    from PIL import Image
    data = Path(path).read_bytes()
    best, best_area, pos = None, 0, 0
    for _ in range(200):
        pos = data.find(b"\xff\xd8\xff", pos)
        if pos < 0:
            break
        try:
            with Image.open(io.BytesIO(data[pos:pos + 40_000_000])) as im:
                if im.format == "JPEG" and im.size[0] * im.size[1] > best_area:
                    im.load()
                    best, best_area = np.asarray(im.convert("RGB")), im.size[0] * im.size[1]
        except Exception:
            pass
        pos += 3
    if best is None or min(best.shape[:2]) < min_side:
        raise ValueError(f"no usable embedded preview in {path}")
    lin = srgb_eotf(best.astype(np.float32) / 255.0)
    return convert(lin, SRGB, working).astype(np.float32)


def save_image(path, encoded, bits: int = 16) -> None:
    """Save display-encoded floats in [0, 1]. 16-bit for PNG/TIFF; JPEG is always 8-bit."""
    path = Path(path)
    ext = path.suffix.lower()
    arr = np.clip(np.asarray(encoded, dtype=np.float64), 0.0, 1.0)
    if bits == 16 and ext in (".png", ".tif", ".tiff"):
        out = np.round(arr * 65535.0).astype(np.uint16)
    else:
        out = np.round(arr * 255.0).astype(np.uint8)
    ok, buf = cv2.imencode(ext, out[..., ::-1])
    if not ok:
        raise ValueError(f"could not encode image as {ext}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
