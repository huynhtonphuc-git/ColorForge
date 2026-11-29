"""NegaForge grading tools (Calibrate tab). They act where a printer grades a negative: on the paper's log exposure, after timing and
calibration and before the paper curve. Every grade is therefore printed through the real paper's curves and dyes, so the output is
always a print (its tone scale, its gamut, its blacks and whites). Sliders -100..100, 0 = untouched.

Directions as on a print: more exposure on paper = darker; more red light = more cyan dye (cooler); a print colour v (RGB, zero mean)
is obtained by exposing -v. Zones are on the print's own tone scale: x = mean over channels of (h - grey aim); highlights are the
lightly exposed end (x < 0), shadows the dense end (x > 0)."""
import numpy as np

LOG2 = np.log10(2.0)
ZONES = dict(highlights=(-0.55, 0.30), midtones=(0.0, 0.30), shadows=(0.55, 0.30))  # centre and width in log H about the grey aim
WB_SCALE = 0.15   # log H at slider 100 (about 15 CC on a printer)
ZONE_SCALE = 0.25  # log H at slider 100: dodge / burn of a tonal zone
WHEEL_SCALE = 0.12  # log H at slider 100: colour of a tonal zone
DEFAULTS = dict(brightness=0.0, temp=0.0, tint=0.0, contrast=0.0, highlights=0.0, midtones=0.0, shadows=0.0, saturation=0.0,
                hl_hue=0.0, hl_amt=0.0, mid_hue=0.0, mid_amt=0.0, sh_hue=0.0, sh_amt=0.0)


def hue_vector(deg):
    """Print colour of hue `deg` (0 red, 120 green, 240 blue) as a zero-mean RGB direction."""
    t = np.radians(deg); return np.array([np.cos(t), np.cos(t - 2 * np.pi / 3), np.cos(t - 4 * np.pi / 3)])


def is_neutral(g):
    return all(abs(float(g.get(k, 0.0))) < 1e-9 for k in ("brightness", "temp", "tint", "contrast", "highlights", "midtones", "shadows", "saturation", "hl_amt", "mid_amt", "sh_amt"))


def make(g):
    """Grade function h' = f(h, c0) for runner.print_from_exposure, or None when every control is at 0."""
    g = {**DEFAULTS, **{k: float(v) for k, v in (g or {}).items() if k in DEFAULTS}}
    if is_neutral(g):
        return None

    def f(h, c0):
        h = np.array(h, dtype=np.float64, copy=True); d = h - c0
        x = d.mean(-1, keepdims=True)  # the print's tone position
        w = {z: np.exp(-0.5 * ((x - c) / s) ** 2) for z, (c, s) in ZONES.items()}
        # white balance (warm = less red light, more blue light: less cyan, more yellow dye) and tint (magenta = more green light)
        h = h + (WB_SCALE * g["temp"] / 100) * np.array([-1.0, 0.0, 1.0]) + (WB_SCALE * g["tint"] / 100) * np.array([0.0, 1.0, 0.0])
        # three-way colour: each zone pushed toward a print hue
        for z, (hk, ak) in (("highlights", ("hl_hue", "hl_amt")), ("midtones", ("mid_hue", "mid_amt")), ("shadows", ("sh_hue", "sh_amt"))):
            if g[ak]:
                h = h - w[z] * (WHEEL_SCALE * g[ak] / 100) * hue_vector(g[hk])
        # saturation: colour separation of the paper exposure about each pixel's own grey
        if g["saturation"]:
            m = h.mean(-1, keepdims=True); h = m + (h - m) * (1 + g["saturation"] / 100)
        # contrast: paper grade, about the grey aim
        if g["contrast"]:
            h = c0 + (h - c0) * (1 + 0.5 * g["contrast"] / 100)
        # tonal zones: brighter (positive) = less exposure in that zone, like dodging
        for z in ZONES:
            if g[z]:
                h = h - w[z] * (ZONE_SCALE * g[z] / 100)
        if g["brightness"]:
            h = h - g["brightness"] * LOG2  # print brightness in stops: one stop less light on the paper per +1
        return h
    return f
