"""Input routing, the same for every module: decide denoise and blur removal from what the raw file really is (map: docs/PIPELINE_MAP.md).

Input policy (user decision 2026-11-15): raw only, from phones and cameras. Phone raw: AI denoise always, lens correction. Camera raw: AI denoise switches itself on
only when the photo is noisy (CAMERA_AI_SNR), lens correction. No AI micro-contrast or detail enhancement anywhere.

Facts come from the file, never from its extension alone: bit depth (white level), single frame vs stacked (mosaic vs LinearRaw /
already-demosaiced), phone vs camera (Make), the noise model. A plan is recorded in every render report.
"""
import math

PHONE_MAKES = ("xiaomi", "redmi", "samsung", "google", "apple", "huawei", "honor", "oneplus", "oppo", "vivo", "realme", "motorola", "sony mobile", "nothing", "htc", "lg", "hmd")


def denoise_strength(S, O):
    """Stronger denoise for noisier photos, from the photo's own NoiseProfile: SNR at 18 % signal. SNR 50 -> 0.40, SNR 10 -> 0.90
    (end points are choices tuned by eye and scan texture, not measurements). Lower strength keeps more real micro-texture."""
    snr = 0.18 / math.sqrt(max(S * 0.18 + O, 1e-12))
    t = (math.log(50) - math.log(max(snr, 1e-3))) / (math.log(50) - math.log(10))
    return round(min(0.95, max(0.30, 0.40 + 0.50 * t)), 3), round(snr, 1)


CAMERA_AI_SNR = 30.0  # camera raw gets AI denoise only below this SNR at 18 % signal. `assumption`: between the ends of denoise_strength (SNR 50 = clean, 10 = noisy); not a measurement


def is_phone(make):
    return any(str(make or "").lower().startswith(m) for m in PHONE_MAKES)


def auto_denoiser(model, phone):
    """The one denoise rule for every module. model: zero-argument function that returns the loaded raw denoiser (loaded only when it is needed).
    Returns the callable ingest hands to the raw paths: (cfa01, pattern, S, O) -> (cfa01, change map, info)."""
    import numpy as np

    def run(cfa, pattern, S, O):
        strength, snr = denoise_strength(S, O)
        if not phone and snr >= CAMERA_AI_SNR:
            return cfa, np.zeros(1, np.float16), dict(model=None, strength=None, snr18=snr, rule=f"camera raw, SNR {snr} at 18 %: clean enough, AI denoise stays off (switches on below {CAMERA_AI_SNR:.0f})")
        out, change, info = model()(cfa, pattern, S, O, strength=strength)
        return out, change, dict(info, snr18=snr, rule="phone raw: AI denoise always" if phone else f"camera raw, SNR {snr} at 18 %: noisy, AI denoise switched on (below {CAMERA_AI_SNR:.0f})")
    return run


def plan(rep):
    """rep: capture report from ingest.load_scene. Returns the routing plan actually applied."""
    cls = rep.get("source_class"); make = str(rep.get("make") or "").lower(); bits = (rep.get("raw") or {}).get("bits") or (rep.get("libraw") or {}).get("bits")
    is_phone = any(make.startswith(m) for m in PHONE_MAKES)
    if cls == "raw-own":
        kind = "phone single-frame raw" if is_phone else "camera mosaic DNG"
    elif cls == "raw-linear-dng":
        kind = "stacked / linear phone raw"
    elif cls == "raw-camera":
        kind = "phone single-frame raw" if is_phone else "camera raw"
    elif cls == "raw-libraw":
        kind = "phone single-frame raw (LibRaw path)" if is_phone else "camera raw"
    elif cls in ("hdr-gainmap", "encoded-float"):
        kind = "HDR encoded"
    else:
        kind = "SDR encoded"
    deblur = rep.get("phone_profile")  # only phones we measured; others: per-photo estimate is not built yet
    dn = rep.get("denoise") or {}
    return dict(kind=kind, bits=bits, is_phone=is_phone, denoise=dn.get("strength"), denoise_rule=dn.get("rule"), denoise_model=dn.get("model"), lens=rep.get("lens_correction"), phone_blur_removal=deblur,
                ai_hdr_extension=None, scene_estimated=rep.get("scene_estimated"))
