"""The vision model as director: it reads the scene; the engine decides what that means.

The model answers a fixed questionnaire (every field a choice from a list). Anything outside the
lists is dropped. `direction_to_look` then turns the answers into at most three things the engine
already understands: a tonal style, a palette, and a strength. The mapping table below is an
ASSUMPTION about taste, written to be edited; it is not learned and not from any source.

Gate result 2026-11-13 (tools/vision_gate*.py): this model is NOT usable as a critic (side by side
it always answers "A"; rating single pictures it calls most night grades faulty). It is used only
to read the scene.
"""
from __future__ import annotations

import numpy as np

from ..display import DisplayParams, scene_white
from ..pipeline import GradeParams, render
from .backend import VisionModel, fit

FIELDS = {
    "subject": ("person", "people", "architecture", "landscape", "street", "object", "none"),
    "time": ("day", "golden hour", "dusk", "night", "interior"),
    "light": ("sun", "overcast", "shade", "window", "practical lamps", "signage", "mixed"),
    "mood": ("calm", "tense", "warm", "cold", "gritty", "dreamy", "epic"),
}
PROMPT = ("Describe this photograph for a film colorist. Answer with JSON only, no other text. Fields: "
          + ", ".join(f'"{k}" (one of: {", ".join(v)})' for k, v in FIELDS.items()) + ".")

DAY_STYLES = ("day_hard", "day_soft", "atmosphere")
MOOD_PALETTES = {                      # mood -> palettes preferred, best first (assumption)
    "warm": ("fire_ramp", "mono_warm", "warm_neutral", "complementary"),
    "calm": ("natural", "warm_neutral", "complementary"),
    "cold": ("mono_cool", "complementary", "dusty_accent"),
    "gritty": ("dusty_accent", "complementary", "mono_cool"),
    "tense": ("complementary", "mono_cool", "dusty_accent"),
    "dreamy": ("complementary", "mono_free", "mono_warm"),
    "epic": ("complementary", "warm_neutral", "fire_ramp"),
}

LIT = ("practical lamps", "signage", "mixed")


def neutral_view(rgb_working, long_side: int = 448):
    """The picture the model is shown: a plain neutral rendering, small."""
    small = fit(np.asarray(rgb_working, dtype=np.float32), long_side).astype(np.float64)
    enc = render(small, GradeParams(display=DisplayParams(peak_in=scene_white(small))))
    return (np.clip(enc, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]


def direct(vm: VisionModel, rgb_working) -> dict:
    """Ask the questionnaire. Returns only the fields whose answer is on the list."""
    ans = vm.ask_json(neutral_view(rgb_working), PROMPT, 80)
    return {k: ans[k] for k, allowed in FIELDS.items() if ans.get(k) in allowed}


def direction_to_look(direction: dict, tonal_ranking: list, palette_names: list, design: str | None = None,
                      light_measured: bool = False):
    """Scene reading -> (tonal override or None, palette override or None, strength, reasons).

    tonal_ranking: the engine's own ranked tonal styles (names, best first).
    palette_names: palettes the engine can use, best first by its own colour ranking.
    design: name of a registered palette design, if one was supplied.
    light_measured: True when the scene light level came from the camera's exposure data. A
    measurement outranks the model's impression, so the tonal style is then left to the engine.
    """
    why = []
    time, light, mood, subject = (direction.get(k) for k in ("time", "light", "mood", "subject"))
    said_dark = time in ("night", "dusk")             # what the model itself saw, before any correction
    tonal = None
    engine_dark = bool(tonal_ranking) and tonal_ranking[0] not in DAY_STYLES
    if time == "day" and light in LIT and engine_dark:
        time = "dusk"                                # lamps doing the lighting in a dark frame is not day
        why.append("model says day but the light is lamps and the frame is dark: read as dusk")
    if light_measured:
        why.append("light level measured by the camera: tonal style left to the engine")
        if time in ("night", "dusk") and not engine_dark:
            time = None                              # the camera says daylight; do not grade it as night
    elif time in ("night", "dusk"):
        tonal = time
        why.append(f"model reads the time as {time}")
    elif time == "day" and tonal_ranking and tonal_ranking[0] not in DAY_STYLES:
        tonal = next((t for t in tonal_ranking if t in DAY_STYLES), None)
        why.append("model reads daylight; engine's dark-scene guess overruled")
    palette = None
    dark_scene = time in ("night", "dusk") or (light_measured and engine_dark)
    # the design needs the model itself to see a dark scene, or signage: a lamp in a dark room is not a neon street
    lit_night = dark_scene and light in LIT and (said_dark or light == "signage")
    if lit_night:
        # A night scene lit by its own sources gets the light-aware look whatever the mood word:
        # generic palettes repaint the lights (a green tower went yellow under 'complementary').
        palette = design or "neon"
        why.append(f"night scene lit by {light}: {'palette design' if design else 'neon'} (lights keep their colours)")
    elif time == "golden hour":
        # the model knows it is sunset light even when the camera rendered the subject cool
        palette = next((p for p in ("warm_neutral", "mono_warm", "complementary", "fire_ramp")
                        if p in palette_names), None)
        if palette:
            why.append(f"golden hour: {palette} (warm light kept)")
    elif mood in MOOD_PALETTES:
        palette = next((p for p in MOOD_PALETTES[mood] if p in palette_names[:4]), None)
        if palette:
            why.append(f"mood {mood}: {palette} (among the engine's top palettes)")
    strength = 1.0
    if subject in ("person", "people") and palette == design and design:
        strength = 0.8
        why.append("people in frame: design held to 80% for skin")
    return tonal, palette, strength, why
