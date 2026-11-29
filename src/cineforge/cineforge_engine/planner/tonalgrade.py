"""TonalGrade: solve the grade that brings THIS photo to a style's tone and palette targets.

Two steps.
  plan():  open-loop. From the photo's measurements and the style's targets, compute each
           parameter directly (exposure from the key error, contrast from the range ratio, palette
           anchor by fitting the template to the photo's hue energy, tints net of the cast the
           photo already has, chroma gain from the chroma ratio).
  solve(): closed-loop. Apply the plan to a small proxy, MEASURE the result, and correct exposure,
           contrast and chroma for what the plan could not predict (operators interact: contrast
           moves the median, palette desaturation lowers chroma, tints raise it).

`strength` (0..1) scales every stylistic move; 0 returns a neutral grade.
The returned report lists each decision with the numbers behind it.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..analysis.stats import ImageStats, analyze, palette_fit
from ..checker.check import check_grade
from ..color.spaces import WORKING, RGBSpace, to_oklab
from ..display import DisplayParams, render_display, scene_white, tonescale
from ..ops.secondary import SKIN_HUE, skin_band_mask, skin_not_light  # noqa: F401
from ..pipeline import GradeParams, grade_linear
from ..styles.spec import StyleSpec

SKY_HUE = 245.0
KEY_GAIN = 0.85            # fraction of the key error corrected (full correction looks forced)
ADAPT_FLOOR = 0.55         # palette strength when the photo's colour does not sit on the palette at all
# Measured on low-chroma misty frames (c95=0.019): lower floor prevents washes from
# flooding near-neutral frames while keeping vivid-scene headroom proportional via slope.
WASH_CAP_BASE, WASH_CAP_SLOPE = 0.006, 0.25   # max MID wash chroma = base + slope * photo chroma p95
SPLIT_CAP_BASE, SPLIT_CAP_SLOPE = 0.016, 0.34 # same for shadow / highlight washes (split toning)
CHROMA_GAIN_POWER = 0.4    # how far chroma moves toward the style target (1 = all the way)
ROLE_CAP = 0.11            # largest ambient wash a palette design may ask for (Oklab chroma)
LIFT_FREE = 0.6           # stops of brightening allowed in full
LIFT_REST = 0.5           # share of any further brightening kept when the frame has real highlights
LIFT_P99 = -0.5           # p99 above this (stops about grey) = the frame has highlights it was exposed for
ZONE_GAIN = 0.7            # fraction of a shadow / highlight placement error corrected by zone exposure
ZONE_LIMIT = (-0.9, 1.0)   # stops a zone may move (darkening allowed further than lifting)
SPLIT_SWING = 20.0         # degrees the warm/cool axis may lean from the skin axis toward the scene's own
# Editor baseline. MEASURED 2026-11-13: median change that human editors made from the neutral
# rendering, over 410 human edits of 23 reference scenes:
# highlights warmer along the skin axis by 0.0108 (23 of 23 scenes), mid-tones by 0.0072 (17/23),
# strongest colours (chroma p95) up by 0.0246 (22/23). Shadow warmth (0.006, 15/23) is too mixed to use.
EDITOR_WARM = (0.0, 0.0072, 0.0108)            # shadows, mids, highlights (Oklab chroma, toward SKIN_HUE)
# Fitted over the 23 scenes: human chroma p95 = 0.77 x neutral + 0.0415 (r 0.81): dull scenes gain a
# lot, colourful ones are held. Human range = 0.37 x neutral + 3.6 stops (r 0.76): editors pull the
# range toward a common value far more than the square root rule did.
EDITOR_CHROMA = (0.77, 0.0415)
CONTRAST_POWER = 0.7                           # was 0.5 (square root)
# Editors hold an existing cast about where it is (human warmth = 0.96 x neutral); the engine's chroma
# gain and palettes multiplied it by about 1.4. This fraction of each zone's own cast is taken back
# out (shadows, mids, highlights) so cool scenes are not made colder nor warm ones hotter.
RESCUE_KEY = -3.0          # DISPLAY stops: no graded frame is left keyed darker on screen (assumption, two cases)
RESCUE_MAX = 5.0           # most stops the rescue may add
SUBJECT_WEIGHT = 0.5       # how far the exposure reference moves from the frame median to the subject's tone
CAST_HOLD = (0.0, 0.2, 0.3)
EDITOR_SCALE = {"night": 0.3, "dusk": 0.7}     # editors barely warmed night scenes; others full
# Cinema dial. MEASURED 2026-11-14 (docs/round10_data/film_study.txt, 3,996 frames of 312 films,
# medians across films) against the 410 human photo edits: how much lower films put the key, the
# shadows (p5) and the highlights (p95), in stops, and their colourfulness as a ratio. Day rows pair
# the film light class with the tonal style (sunny, soft daylight, overcast). The editors' scenes
# are nearly all daylight, so the dusk and night rows are ASSUMPTIONS (half the sunny-day shift).
CINE = {"day_hard": (0.7, 0.3, 0.25, 0.84), "day_soft": (1.8, 1.1, 0.8, 0.64),
        "atmosphere": (1.5, 0.5, 1.1, 0.57), "dusk": (0.35, 0.15, 0.12, 0.92), "night": (0.35, 0.15, 0.12, 0.92)}
TINT_ADAPT = 0.5           # how much of an existing matching cast is credited against a tint


def _clip(v, lo, hi):
    return float(min(max(v, lo), hi))


def _lift_limit(ev: float, stats: ImageStats) -> float:
    """Brightening is held back when the frame has real highlights: then a dark key was the
    photographer's choice (low key, silhouette, light on a peak), not underexposure. A frame with
    no highlights at all is underexposed and may be lifted in full."""
    if ev <= LIFT_FREE or stats.stops["p99"] <= LIFT_P99:
        return ev
    return LIFT_FREE + LIFT_REST * (ev - LIFT_FREE)


def _vec(hue, chroma):
    r = math.radians(hue)
    return chroma * math.cos(r), chroma * math.sin(r)


def protect_mask(rgb, stats: ImageStats, style: StyleSpec, strength: float, working: RGBSpace = WORKING):
    """Skin shield for the Oklab stage: skin-hue band minus light sources. None if unused."""
    amount = style.skin_protect * strength
    if amount <= 0.0:
        return None
    x = np.asarray(rgb)
    y = np.maximum(x @ working.luma.astype(x.dtype), 1e-9)
    stops = np.log2(y / (0.18 * 2.0 ** stats.median))
    return skin_not_light(to_oklab(x, working), stops) * amount


def _scene_stops_for_display(d_stops: float, disp: DisplayParams) -> float:
    """Scene stops (about 18% grey) that this display transform renders at `d_stops` display stops."""
    target = 0.18 * 2.0 ** d_stops
    lo, hi = -14.0, math.log2(disp.peak_in / 0.18)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(tonescale(np.array(0.18 * 2.0 ** mid), disp)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def plan(stats: ImageStats, style: StyleSpec, strength: float = 1.0, working: RGBSpace = WORKING):
    """Open-loop plan. Returns (GradeParams, report)."""
    k = _clip(strength, 0.0, 1.0)
    rep = {"style": style.name, "strength": k}

    # --- reference tone (palette design): the reference was measured on the display, so its key and
    # its ends are turned back into scene stops through the display transform this look will use,
    # then the look's own targets move `tone_reach` of the way toward them.
    style_key = style.key
    ref = None
    if style.tone_target and style.tone_reach > 0.0 and k > 0.0:
        b0 = DisplayParams()
        disp = replace(b0, contrast=b0.contrast + (style.display_contrast - b0.contrast) * k,
                       mid_out=b0.mid_out + (style.display_mid - b0.mid_out) * k)
        s_key, s5, s95 = (_scene_stops_for_display(v, disp) for v in style.tone_target)
        style_key = style.key + style.tone_reach * (s_key - style.key)
        ref = {"key": s_key, "below": s_key - s5, "above": s95 - s_key}
    rep["reference_tone"] = ref
    cine = CINE.get(style.name.split("+")[0], (0.0, 0.0, 0.0, 1.0)) if style.cine > 0.0 and k > 0.0 else None
    if cine:
        style_key -= style.cine * cine[0]
    rep["cine"] = {"amount": style.cine if cine else 0.0, "shift": list(cine) if cine else None}

    # --- exposure: move the median toward the style key, inside limits, without blowing highlights
    key_ref = stats.median + SUBJECT_WEIGHT * (stats.subject_key - stats.median)
    want = KEY_GAIN * (style_key - key_ref) * k
    ev = _lift_limit(_clip(want, *style.exposure_limit), stats)
    room = style.highlight_ceiling - stats.stops["p99"]
    if ev > room:
        ev = max(room, min(ev, 0.0))
    # Rescue: a frame whose key would still sit below RESCUE_KEY is underexposed, not low-key (editors
    # lifted two such frames about 6 stops; study 2026-11-14). Lift it to that floor whatever the style's
    # limit says, as far as the highlights allow.
    if k > 0.0:
        b1 = DisplayParams()
        floor = _scene_stops_for_display(RESCUE_KEY, replace(
            b1, contrast=b1.contrast + (style.display_contrast - b1.contrast) * k,
            mid_out=b1.mid_out + (style.display_mid - b1.mid_out) * k))
        if key_ref + ev < floor:
            ev = max(ev, min(floor - key_ref, RESCUE_MAX, max(room, 0.0)))
    key_target = stats.median + ev
    rep["exposure"] = {"median_stops": stats.median, "style_key": style_key, "subject_key": stats.subject_key, "wanted": want, "applied": ev,
                       "highlight_room": room}

    # --- contrast: scale the stop range toward the style's, pivoting on the photo's own median
    ratio = style.spread / max(stats.spread, 0.5)
    con = _clip(1.0 + (ratio ** CONTRAST_POWER - 1.0) * k, *style.contrast_limit)
    spread_target = stats.spread * con
    pivot = 0.18 * 2.0 ** key_target
    rep["contrast"] = {"spread_stops": stats.spread, "style_spread": style.spread, "applied": con, "pivot": pivot}

    # --- tonal separation: place the shadows and the highlights separately (zone exposure, stops).
    # The look decides how much of the range sits under the key; the photo's own p5 / p95 after
    # exposure and contrast say how far each end is from that place.
    p5 = key_target + con * (stats.stops["p5"] - stats.median)
    p95 = key_target + con * (stats.stops["p95"] - stats.median)
    below, above = style.shadow_share * spread_target, (1.0 - style.shadow_share) * spread_target
    if ref:                                   # how far the reference puts its shadows and lights from its key
        below += style.tone_reach * (ref["below"] - below)
        above += style.tone_reach * (ref["above"] - above)
    if cine:                                  # the key drops further than the ends: mids go down, range holds
        below += style.cine * k * (cine[1] - cine[0])
        above += style.cine * k * (cine[0] - cine[2])
    want5, want95 = key_target - below, key_target + above
    sh_ev = _clip(ZONE_GAIN * (want5 - p5) * k, *ZONE_LIMIT)
    hi_ev = _clip(ZONE_GAIN * (want95 - p95) * k, *ZONE_LIMIT)
    rep["zones"] = {"p5": p5, "p95": p95, "want_p5": want5, "want_p95": want95,
                    "shadows_ev": sh_ev, "highlights_ev": hi_ev}

    # --- white balance: partly neutralise the measured cast (styles that keep the cast set 0)
    slope = (1.0, 1.0, 1.0)
    wb = style.wb_neutralize * k
    if wb > 0.0 and stats.neutral_rgb is not None:
        n = np.asarray(stats.neutral_rgb)
        g = np.clip((1.0 / np.maximum(n, 1e-6)) ** wb, 0.85, 1.18)
        g = g / float((g * n) @ working.luma)          # keep the neutral's luminance
        slope = tuple(float(v) for v in g)
    rep["white_balance"] = {"neutral_rgb": stats.neutral_rgb, "amount": wb, "slope": slope}

    # --- palette: rotate the template to the photo's hue energy, inside the style's allowed range
    anchor, fit = palette_fit(stats.hue_hist, style.anchors, style.anchor_range)
    anchors = [float((anchor + o) % 360.0) for o in style.anchors]
    # Enhance what is there: a palette the photo already leans on is completed at full strength;
    # one it barely supports is only suggested. Washes also scale with the photo's own colourfulness,
    # so a near-neutral scene is never drowned in tint.
    adapt = ADAPT_FLOOR + (1.0 - ADAPT_FLOOR) * fit
    ka = k * adapt
    wash_cap = WASH_CAP_BASE + WASH_CAP_SLOPE * stats.chroma_p95
    split_cap = SPLIT_CAP_BASE + SPLIT_CAP_SLOPE * stats.chroma_p95
    rep["palette"] = {"anchor": anchor, "anchors": anchors, "fit_before": fit, "adapt": adapt,
                      "pull": style.pull * ka, "off_desat": style.off_desat * ka, "wash_cap": wash_cap,
                      "split_cap": split_cap}

    # --- zone washes, net of any cast the photo already has in that direction
    tints = []
    for (off, chroma), (a0, b0), cap in zip((style.tint_shadows, style.tint_mids, style.tint_highlights),
                                            stats.zone_ab, (split_cap, wash_cap, split_cap)):
        hue = (anchor + off) % 360.0
        if chroma == 0.0:
            tints.append((hue, 0.0))
            continue
        ux, uy = _vec(hue, 1.0)
        have = max(0.0, a0 * ux + b0 * uy) * (1.0 - wb)
        tints.append((hue, min(max(chroma - TINT_ADAPT * have, 0.25 * chroma), cap) * ka))
    # --- warm/cool separation by tone, along the skin axis, in the direction the scene's own light
    # already runs. Highlights minus shadows in Oklab (a, b) is the photo's existing colour contrast:
    # sun against sky-lit shade gives warm highlights; a window in a tungsten room gives the reverse.
    # The look amplifies that separation instead of imposing one.
    split = {"amount": 0.0}
    if style.split > 0.0 and k > 0.0:
        da, db = stats.zone_ab[2][0] - stats.zone_ab[0][0], stats.zone_ab[2][1] - stats.zone_ab[0][1]
        mag = math.hypot(da, db)
        ux, uy = _vec(SKIN_HUE, 1.0)
        warm_highlights = (da * ux + db * uy) >= -0.004            # default unless the scene clearly reverses
        base = SKIN_HUE if warm_highlights else (SKIN_HUE + 180.0) % 360.0
        lean = 0.0
        if mag > 0.006:
            scene = math.degrees(math.atan2(db, da)) % 360.0
            lean = _clip((scene - base + 180.0) % 360.0 - 180.0, -SPLIT_SWING, SPLIT_SWING)
        hue_hi = (base + lean) % 360.0
        amount = min(style.split * (0.6 + 0.4 * min(mag / 0.03, 1.0)), split_cap) * k
        for i, (hue, a) in ((2, (hue_hi, 0.8 * amount)), (0, ((hue_hi + 180.0) % 360.0, amount))):
            x0, y0 = _vec(*tints[i])
            x1, y1 = _vec(hue, a)
            tints[i] = (math.degrees(math.atan2(y0 + y1, x0 + x1)) % 360.0, math.hypot(x0 + x1, y0 + y1))
        split = {"amount": amount, "highlight_hue": hue_hi, "scene_separation": mag,
                 "warm_highlights": bool(warm_highlights), "lean": lean}
    rep["split"] = split

    # --- chroma: gain toward the target p95 (Oklab chroma scales with exposure as 2^(ev/3))
    c_now = max(stats.chroma_p95 * 2.0 ** (ev / 3.0), 1e-4)
    gain = _clip((style.chroma_p95 / c_now) ** CHROMA_GAIN_POWER, *style.chroma_limit)
    has_eb = k > 0.0 and not style.light_anchors and not style.role_targets
    eb = EDITOR_SCALE.get(style.name.split("+")[0], 1.0) * k if has_eb else 0.0
    if eb > 0.0:                                  # editors' fitted colourfulness, blended with the look's own
        want_c = EDITOR_CHROMA[0] * c_now + EDITOR_CHROMA[1]
        gain = _clip(gain + eb * (0.25 * gain + 0.75 * want_c / c_now - gain), 0.75, 1.7)
    if cine:
        gain *= cine[3] ** style.cine
    chroma = 1.0 + (gain - 1.0) * k
    chroma_target = c_now * chroma
    rep["chroma"] = {"p95_now": stats.chroma_p95, "style_p95": style.chroma_p95, "applied": chroma}

    # --- editor baseline: warmth human editors add almost everywhere (measured above), except on cool
    # palettes whose intent is cool neutrality. CAST_HOLD was calibrated for ~1.4x chroma gain; scale it
    # by actual chroma amplification above 1.0 so cinema-dial frames (chroma <= 1.1) do not invert casts.
    is_cool_palette = style.skip_editor_warm or (180.0 <= style.anchor_range[0] and style.anchor_range[1] <= 290.0)
    if eb > 0.0 and not is_cool_palette:
        cast_scale = _clip((chroma - 1.0) / 0.4, 0.0, 1.0)
        for i, amt in enumerate(EDITOR_WARM):
            if amt <= 0.0:
                continue
            x0, y0 = _vec(*tints[i])
            x1, y1 = _vec(SKIN_HUE, amt * eb)
            x1 -= CAST_HOLD[i] * cast_scale * stats.zone_ab[i][0] * k
            y1 -= CAST_HOLD[i] * cast_scale * stats.zone_ab[i][1] * k
            tints[i] = (math.degrees(math.atan2(y0 + y1, x0 + x1)) % 360.0, math.hypot(x0 + x1, y0 + y1))
    rep["editor_baseline"] = eb
    rep["tints"] = {"shadows": tints[0], "mids": tints[1], "highlights": tints[2]}

    # --- anti-mud warm hue separation (Sean Dalton Mistake #2: separate crowded red/orange/yellow/green
    # tones on warm multi-hue scenes while keeping skin pinned at SKIN_HUE = 50 deg). Assumption: +/-4.5 deg
    # bounded below half the 12 deg checker skin-hue limit; off for monochrome/fire/design/neon palettes.
    hvh = []
    pname_base = style.name.split("+")[-1]
    if k > 0.0 and style.hue_vs_hue:
        hvh = [(float(h), float(d) * k) for h, d in style.hue_vs_hue]
    elif k > 0.0 and pname_base in ("natural", "complementary", "warm_neutral", "dusty_accent"):
        if stats.warm_frac > 0.45 and stats.chroma_p95 > 0.03:
            hvh = [
                (20.0, -4.0 * k),
                (SKIN_HUE, 0.0),
                (95.0, +4.5 * k),
                (145.0, +3.0 * k),
                (230.0, 0.0),
                (320.0, 0.0),
            ]
    rep["hue_separation"] = hvh

    # --- sky: drain blue only when sky was actually found
    hvs = []
    sky = style.sky_desat * k if stats.sky_frac > 0.03 else 0.0
    if sky > 0.0:
        hvs = [(SKY_HUE - 55.0, 0.0), (SKY_HUE, -sky), (SKY_HUE + 50.0, 0.0)]
    rep["sky"] = {"sky_frac": stats.sky_frac, "desat": sky}

    # --- light sources against ambient. The look offers hues for the lights; the photo's own lights
    # decide which of them are used (an alley lit only by sodium lamps gets amber, not pink).
    light = {"anchors": []}
    amb = (0.0, 0.0)
    if style.light_anchors and k > 0.0:
        hist = np.asarray(stats.light_hue_hist if stats.light_hue_hist else stats.hue_hist, dtype=np.float64)
        centers = (np.arange(len(hist)) + 0.5) * (360.0 / max(len(hist), 1))
        share = [float(hist[np.abs((centers - a + 180.0) % 360.0 - 180.0) < 50.0].sum()) for a in style.light_anchors]
        chosen = [float(a) for a, s_ in zip(style.light_anchors, share) if s_ >= 0.08] or list(style.light_anchors)
        cool = float(hist[(centers >= 180.0) & (centers < 280.0)].sum())
        # lights mostly cyan / blue already: lean the ambient deeper into blue so they still separate
        amb_hue = (style.ambient[0] + 30.0 * min(max((cool - 0.5) / 0.3, 0.0), 1.0)) % 360.0
        amb = (amb_hue, style.ambient[1] * k)
        light = {"anchors": chosen, "offered": list(style.light_anchors), "share": share, "cool_share": cool,
                 "ambient_hue": amb_hue, "light_frac": stats.light_frac}
    rep["lights"] = light

    # --- palette design: move the ambient of each tonal zone part of the way from the photo's own
    # colour to the design's colour for that zone. The wash is the DIFFERENCE, so a photo that
    # already sits on the design gets nothing, and a zone is never pushed past the design.
    amb_mid = amb_high = (0.0, 0.0)
    roles = []
    if style.role_targets and k > 0.0:
        # role_cast < 1: the design's cast in the mids is taken only in part, and the same part is
        # taken off every zone, so what remains is the design's SEPARATION between shadows, mids
        # and highlights laid over the photo's own balance (never one colour over the whole frame).
        (ma, mb), (pa, pb) = style.role_targets[1], stats.zone_ab[1]
        off_a, off_b = (1.0 - style.role_cast) * (ma - pa), (1.0 - style.role_cast) * (mb - pb)
        for (ta, tb), (a0, b0) in zip(style.role_targets, stats.zone_ab):
            ta, tb = ta - off_a, tb - off_b
            da, db = (ta - a0) * style.role_reach * k, (tb - b0) * style.role_reach * k
            mag = math.hypot(da, db)
            roles.append((math.degrees(math.atan2(db, da)) % 360.0, min(mag, ROLE_CAP)))
        amb, amb_mid, amb_high = roles
    rep["roles"] = {"washes": roles, "targets": [list(t) for t in style.role_targets],
                    "photo": [list(z) for z in stats.zone_ab]}

    base = DisplayParams()
    white = 0.18 * 2.0 ** (key_target + con * (stats.stops["p99"] - stats.median) + hi_ev) * 1.15
    p = GradeParams(
        exposure=ev, slope=slope, contrast=con, pivot=pivot, shadows_ev=sh_ev, highlights_ev=hi_ev,
        local_tone=style.local_tone * k, local_contrast=1.0 + (style.local_contrast - 1.0) * k,
        hue_drift=style.hue_drift * k, skin_compress=style.skin_compress * k, skin_protect=style.skin_protect * k,
        light_anchors=light["anchors"], light_pull=style.light_pull * k, light_boost=style.light_boost * k,
        ambient=amb, ambient_mid=amb_mid, ambient_high=amb_high, light_keep=style.light_keep * k,
        ambient_desat=style.ambient_desat * k if (style.light_anchors or style.role_targets) else 0.0,
        sat_shadows=style.sat_shadows * k, sat_highlights=style.sat_highlights * k,
        tint_shadows=tints[0], tint_mids=tints[1], tint_highlights=tints[2],
        hue_vs_hue=hvh, hue_vs_sat=hvs, palette_anchors=anchors if (style.pull or style.off_desat) and k > 0 else [],
        palette_pull=style.pull * ka, palette_off_desat=style.off_desat * ka,
        chroma=chroma, density=style.density * k, chroma_knee=style.chroma_knee if k > 0 else 0.0,
        highlight_desat=style.highlight_desat * k, glow=style.glow * k, vignette=style.vignette * k,
        display=replace(base, contrast=base.contrast + (style.display_contrast - base.contrast) * k,
                        mid_out=base.mid_out + (style.display_mid - base.mid_out) * k,
                        white_desat_start=base.white_desat_start
                        + (style.display_desat_start - base.white_desat_start) * k,
                        peak_in=_clip(white, 1.0, 64.0) if k > 0 else base.peak_in,
                        white_out=1.0 + (style.display_white - 1.0) * k, black_out=style.display_black * k),
    )
    rep["targets"] = {"key": key_target, "spread": spread_target, "chroma_p95": chroma_target}
    return p, rep


def solve(proxy, stats: ImageStats, style: StyleSpec, strength: float = 1.0, working: RGBSpace = WORKING,
          iters: int = 3):
    """Closed-loop refinement on a proxy image. Returns (GradeParams, report)."""
    p, rep = plan(stats, style, strength, working)
    if strength <= 0.0:
        rep["feedback"] = []
        return p, rep
    tgt = rep["targets"]
    ev_plan = p.exposure                       # a rescue lift may exceed the style's own limit
    prot = None                                # handled post-tone via GradeParams.skin_protect
    log = []
    for _ in range(iters):
        got = analyze(grade_linear(proxy, p, working, prot), working)
        ek, es = tgt["key"] - got.median, tgt["spread"] / max(got.spread, 0.5)
        ec = tgt["chroma_p95"] / max(got.chroma_p95, 1e-4)
        log.append({"key_err": ek, "spread_ratio": es, "chroma_ratio": ec})
        if abs(ek) < 0.05 and abs(es - 1.0) < 0.03 and abs(ec - 1.0) < 0.04:
            break
        ev = _clip(p.exposure + 0.8 * ek, style.exposure_limit[0], max(style.exposure_limit[1], ev_plan))
        ev = min(ev, max(style.highlight_ceiling - stats.stops["p99"], min(ev, 0.0)))
        p = replace(
            p, exposure=ev,
            contrast=_clip(p.contrast * es ** 0.6, *style.contrast_limit),
            chroma=_clip(p.chroma * ec ** 0.8, min(style.chroma_limit[0] * 0.9, 0.75), max(style.chroma_limit[1] * 1.1, 1.7)),
        )
    graded = grade_linear(proxy, p, working, prot)
    # size the display shoulder to the headroom this photo really has after the grade
    p = replace(p, display=replace(p.display, peak_in=scene_white(graded, working)))

    # Closed-loop checker guardrail on proxy: damp extreme skin shifts or garish saturation once.
    neutral_disp = render_display(proxy, DisplayParams(peak_in=scene_white(proxy, working)), working)
    chk = check_grade(neutral_disp, render_display(graded, p.display, working))
    guard = {"flags_before": list(chk["flags"]), "applied": False, "flags_after": list(chk["flags"])}
    bad_flags = set(chk["flags"]) & {"skin_hue", "skin_chroma", "garish"}
    if bad_flags:
        upd = {}
        if "skin_hue" in bad_flags:
            upd["tint_shadows"] = (p.tint_shadows[0], p.tint_shadows[1] * 0.65)
            upd["tint_mids"] = (p.tint_mids[0], p.tint_mids[1] * 0.65)
            upd["tint_highlights"] = (p.tint_highlights[0], p.tint_highlights[1] * 0.65)
            if p.palette_pull > 0.0:
                upd["palette_pull"] = p.palette_pull * 0.65
            if p.skin_protect < 0.85 * strength:
                upd["skin_protect"] = 0.85 * strength
        if "skin_chroma" in bad_flags or "garish" in bad_flags:
            if p.chroma > 1.0:
                upd["chroma"] = 1.0 + 0.5 * (p.chroma - 1.0)
            if "garish" in bad_flags:
                upd["chroma_knee"] = min(p.chroma_knee, 0.24) if p.chroma_knee > 0.0 else 0.24
        if upd:
            p = replace(p, **upd)
            graded = grade_linear(proxy, p, working, prot)
            p = replace(p, display=replace(p.display, peak_in=scene_white(graded, working)))
            chk2 = check_grade(neutral_disp, render_display(graded, p.display, working))
            guard["applied"] = True
            guard["flags_after"] = list(chk2["flags"])
    rep["guard"] = guard
    rep["display"] = {"scene_white": p.display.peak_in, "mid_out": p.display.mid_out,
                      "contrast": p.display.contrast}
    final = analyze(graded, working)
    rep["feedback"] = log
    rep["result"] = {"key": final.median, "spread": final.spread, "chroma_p95": final.chroma_p95,
                     "hue_conc": final.hue_conc, "mean_hue": final.mean_hue,
                     "palette_fit_after": palette_fit(final.hue_hist, style.anchors, style.anchor_range)[1]}
    rep["final_params"] = {"exposure": p.exposure, "contrast": p.contrast, "chroma": p.chroma}
    return p, rep
