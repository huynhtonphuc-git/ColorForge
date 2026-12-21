"""Calibrate grades outside NegaForge: CineForge's grade on a look (ColorForge's, after the engine)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src" / "colorforge"), str(ROOT / "src" / "cineforge")]
import cinestudio  # noqa: E402


def test_cine_grade_identity_and_directions():
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    assert cinestudio.grade(img, {}) is img and cinestudio.grade(img, dict(hl_hue=90.0)) is img  # a hue with no amount is no grade
    grey = np.full((1, 1, 3), 118, np.uint8)  # about 18 % grey
    assert np.allclose(cinestudio.grade(grey, dict(contrast=60, saturation=50)), 118 / 255, atol=0.01)  # greys stay grey and mid grey stays put
    up = cinestudio.grade(grey, dict(exposure=1.0)); assert up.mean() > 0.6 and np.ptp(up) < 1e-4
    warm = cinestudio.grade(grey, dict(temp=60))[0, 0]; assert warm[0] > warm[1] > warm[2]
    sh = cinestudio.grade(np.full((1, 1, 3), 20, np.uint8), dict(sh_hue=240, sh_amt=100))[0, 0]; assert sh[2] > sh[0]
    hl = cinestudio.grade(np.full((1, 1, 3), 20, np.uint8), dict(hl_hue=240, hl_amt=100))[0, 0]; assert np.ptp(hl) < np.ptp(sh) / 4  # a highlight wheel leaves shadows nearly alone
