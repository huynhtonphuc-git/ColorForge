"""End of Input Adapt: removal of the measured phone blur, before any film sees the photo. The film then "photographs" this result.

AI micro-contrast and tonal enhancement were removed from the app on 2026-11-15 (user decision); their code is kept in research/experiments/ai_enhance/.
"""
import numpy as np
from scipy import fft

import acutance2



def remove_phone_blur(scene, pitch_um, phone):
    """Wiener inverse of the phone's measured MTF, per channel, in linear light. Keeps the photo's own mean."""
    H, W, _ = scene.shape; pad = 32; shape = (fft.next_fast_len(H + 2 * pad, real=True), fft.next_fast_len(W + 2 * pad, real=True)); f = acutance2._radial(shape, pitch_um).astype(np.float32); out = np.empty_like(scene)
    for k in range(3):
        out[..., k] = acutance2._filt(np.ascontiguousarray(scene[..., k]), acutance2.phone_wiener(f, pitch_um, k, phone).astype(np.float32), pad, shape)
    return out
