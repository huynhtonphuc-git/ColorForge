//! Looks are composed, not fixed: a tonal style chosen from the light, plus a palette chosen from the photo's colour.
//! Both are targets; plan.rs solves the parameters that bring one photo to them.
use crate::grade::Wash;
use crate::stats::{palette_fit, Stats};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Spec {
    /// "tonal+palette"
    pub name: String,
    pub key: f64,
    pub spread: f64,
    pub exposure_limit: (f64, f64),
    pub contrast_limit: (f64, f64),
    pub display_contrast: f64,
    pub display_mid: f64,
    pub display_desat_start: f64,
    pub wb_neutralize: f64,
    pub anchors: Vec<f64>,
    pub anchor_range: (f64, f64),
    pub pull: f64,
    pub off_desat: f64,
    pub chroma_p95: f64,
    pub chroma_limit: (f64, f64),
    /// hue as an offset from the fitted anchor, and chroma
    pub tint_shadows: Wash,
    pub tint_mids: Wash,
    pub tint_highlights: Wash,
    pub hue_vs_hue: Vec<Wash>,
    pub skip_editor_warm: bool,
    pub sky_desat: f64,
    pub skin_protect: f64,
    pub density: f64,
    pub chroma_knee: f64,
    pub hue_drift: f64,
    pub skin_compress: f64,
    pub sat_shadows: f64,
    pub sat_highlights: f64,
    pub local_tone: f64,
    pub local_contrast: f64,
    pub shadow_share: f64,
    /// warm and cool pushed apart by tone
    pub split: f64,
    pub light_anchors: Vec<f64>,
    pub light_pull: f64,
    pub light_boost: f64,
    pub ambient: Wash,
    pub ambient_desat: f64,
    pub light_keep: f64,
    /// colour a film look wants in shadows, mids and highlights, Oklab a, b
    pub role_targets: Vec<(f64, f64)>,
    pub role_reach: f64,
    pub role_cast: f64,
    /// 0 = photo-editor tone, 1 = the film median for this light
    pub cine: f64,
    /// the operators of 2027: dye density, colours eased into sRGB, the photo's own skin hue
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fresh: bool,
    /// share of colour taken away
    #[serde(default, skip_serializing_if = "crate::grade::zero")]
    pub fade: f64,
}

impl Spec {
    pub fn tonal(&self) -> &str { self.name.split('+').next().unwrap() }
    pub fn palette(&self) -> &str { self.name.rsplit('+').next().unwrap() }
}

pub type Band = (&'static str, f64, f64, f64);

pub struct Tonal {
    pub name: &'static str,
    affinity: &'static [Band],
    key: f64,
    spread: f64,
    exposure_limit: (f64, f64),
    contrast_limit: (f64, f64),
    display_contrast: f64,
    display_mid: f64,
    local_contrast: f64,
    density: f64,
    chroma_scale: f64,
    light_keep: f64,
    palettes: &'static [(&'static str, f64)],
}

// Tone numbers calibrated on human edits of reference scenes
pub static TONAL: [Tonal; 5] = [
    // hard daylight: full range, firm contrast, dense colour
    Tonal {
        name: "day_hard", affinity: &[("scene_ev", 12.5, 17.0, 2.0), ("spread", 5.0, 10.0, 1.5), ("haze", 0.0, 0.25, 1.0)], key: 0.0, spread: 5.6, exposure_limit: (-2.0, 2.0), contrast_limit: (0.75, 1.6),
        display_contrast: 1.25, display_mid: 0.17, local_contrast: 1.08, density: 0.45, chroma_scale: 1.0, light_keep: 0.0,
        palettes: &[("natural", 0.7), ("warm_neutral", 1.0), ("complementary", 1.0), ("mono_warm", 0.7), ("mono_cool", 0.6), ("mono_free", 0.7)],
    },
    // soft or overcast daylight: gentle contrast, open shadows
    Tonal {
        name: "day_soft", affinity: &[("scene_ev", 9.0, 14.5, 2.0), ("spread", 2.5, 5.5, 1.5), ("haze", 0.0, 0.5, 0.5), ("dark_frac", 0.0, 0.15, 0.5)], key: -0.1, spread: 4.8, exposure_limit: (-2.0, 2.0), contrast_limit: (0.75, 1.6),
        display_contrast: 1.15, display_mid: 0.17, local_contrast: 1.08, density: 0.35, chroma_scale: 0.9, light_keep: 0.0,
        palettes: &[("natural", 0.9), ("warm_neutral", 0.8), ("complementary", 0.8), ("mono_warm", 0.7), ("mono_cool", 0.8), ("mono_free", 0.8), ("dusty_accent", 0.7)],
    },
    // haze, fog, smoke: lifted blacks, short range
    Tonal {
        name: "atmosphere", affinity: &[("haze", 0.5, 1.0, 2.5), ("spread", 0.0, 4.5, 1.0), ("scene_ev", 6.0, 16.0, 0.5)], key: -0.3, spread: 3.9, exposure_limit: (-2.0, 2.0), contrast_limit: (0.8, 1.5),
        display_contrast: 1.15, display_mid: 0.17, local_contrast: 1.0, density: 0.25, chroma_scale: 0.85, light_keep: 0.0,
        palettes: &[("natural", 0.6), ("mono_warm", 1.0), ("mono_cool", 1.0), ("mono_free", 0.9), ("dusty_accent", 0.6)],
    },
    // low sun, twilight, dim rooms: lowered key, long shadows
    Tonal {
        name: "dusk", affinity: &[("scene_ev", 5.5, 9.5, 2.5), ("dark_frac", 0.05, 0.5, 1.0), ("spread", 4.5, 9.0, 1.0), ("haze", 0.0, 0.4, 0.5)], key: -0.8, spread: 5.2, exposure_limit: (-2.0, 1.5), contrast_limit: (0.75, 1.6),
        display_contrast: 1.25, display_mid: 0.17, local_contrast: 1.08, density: 0.45, chroma_scale: 1.0, light_keep: 0.8,
        palettes: &[("natural", 0.6), ("complementary", 1.0), ("mono_warm", 0.9), ("mono_cool", 0.9), ("mono_free", 0.8), ("fire_ramp", 1.0), ("dusty_accent", 0.7), ("neon", 1.0)],
    },
    // night: deep key that stays readable, colour carried by the lights
    Tonal {
        name: "night", affinity: &[("scene_ev", -10.0, 5.5, 2.5), ("dark_frac", 0.3, 1.0, 1.5), ("haze", 0.0, 0.4, 0.5)], key: -1.9, spread: 4.6, exposure_limit: (-3.0, 1.0), contrast_limit: (0.75, 1.6),
        display_contrast: 1.25, display_mid: 0.15, local_contrast: 1.08, density: 0.45, chroma_scale: 1.0, light_keep: 0.8,
        palettes: &[("natural", 0.5), ("complementary", 1.0), ("mono_warm", 0.9), ("mono_cool", 1.0), ("mono_free", 0.9), ("fire_ramp", 1.0), ("dusty_accent", 0.9), ("neon", 1.0)],
    },
];

impl Tonal {
    pub fn key(&self) -> f64 { self.key }
    pub fn spread(&self) -> f64 { self.spread }
    pub fn contrast(&self) -> f64 { self.display_contrast }
}

pub struct Palette {
    pub name: String,
    pub affinity: &'static [Band],
    pub anchors: Vec<f64>,
    pub anchor_range: (f64, f64),
    pub pull: f64,
    pub off_desat: f64,
    pub chroma_p95: f64,
    pub chroma_limit: (f64, f64),
    pub wb_neutralize: f64,
    pub tints: [Wash; 3],
    pub sky_desat: f64,
    pub skin_protect: f64,
    pub split: f64,
    pub hue_drift: f64,
    pub sat_highlights: f64,
    pub density: f64,
    pub chroma_knee: f64,
    pub display_desat_start: f64,
    pub light_anchors: Vec<f64>,
    pub light_pull: f64,
    pub light_boost: f64,
    pub ambient: Wash,
    pub ambient_desat: f64,
    pub role_targets: Vec<(f64, f64)>,
    pub role_reach: f64,
    pub role_cast: f64,
}

impl Default for Palette {
    fn default() -> Palette {
        Palette {
            name: String::new(), affinity: &[], anchors: vec![0.0], anchor_range: (0.0, 360.0), pull: 0.0, off_desat: 0.0, chroma_p95: 0.14, chroma_limit: (0.7, 1.3), wb_neutralize: 0.0, tints: [(0.0, 0.0); 3], sky_desat: 0.0,
            skin_protect: 0.0, split: 0.0, hue_drift: 1.0, sat_highlights: 1.0, density: 1.0, chroma_knee: 0.24, display_desat_start: 0.55, light_anchors: vec![], light_pull: 0.0, light_boost: 0.0, ambient: (0.0, 0.0),
            ambient_desat: 0.0, role_targets: vec![], role_reach: 0.0, role_cast: 1.0,
        }
    }
}

pub fn palette(name: &str) -> Palette {
    let d = Palette { name: name.into(), ..Default::default() };
    match name {
        // the photo's own palette, only cleaned and balanced
        "natural" => Palette { affinity: &[("mono_fit", 0.0, 0.6, 1.0), ("comp_gain", 0.0, 0.2, 1.0)], chroma_p95: 0.15, chroma_limit: (0.9, 1.15), wb_neutralize: 0.25, skin_protect: 0.5, split: 0.018, ..d },
        // one warm hue family
        "mono_warm" => Palette { affinity: &[("warm_frac", 0.6, 1.0, 2.0), ("hue_conc", 0.6, 1.0, 1.5)], anchor_range: (40.0, 80.0), pull: 0.5, off_desat: 0.45, chroma_p95: 0.16, skin_protect: 0.5, tints: [(0.0, 0.020), (0.0, 0.020), (10.0, 0.034)], ..d },
        // one cool hue family, unless the light on the subject is warm
        "mono_cool" => Palette {
            affinity: &[("cool_frac", 0.6, 1.0, 2.0), ("hue_conc", 0.6, 1.0, 1.5), ("subject_cool", 0.9, 1.0, 4.0)], anchor_range: (215.0, 255.0), pull: 0.6, off_desat: 0.5, chroma_p95: 0.11, wb_neutralize: 0.25,
            tints: [(0.0, 0.045), (0.0, 0.020), (0.0, 0.0)], skin_protect: 0.5, ..d
        },
        // one hue family, whichever the photo is built on
        "mono_free" => Palette {
            affinity: &[("hue_conc", 0.75, 1.0, 2.0), ("warm_frac", 0.0, 0.4, 1.0), ("cool_frac", 0.0, 0.4, 1.0), ("mean_chroma", 0.03, 0.3, 0.5)], pull: 0.7, off_desat: 0.5, chroma_p95: 0.14, tints: [(0.0, 0.025), (0.0, 0.020), (0.0, 0.006)],
            skin_protect: 0.75, ..d
        },
        // warm and cool pushed apart, the pair fitted to the photo
        "complementary" => Palette {
            affinity: &[("comp_gain", 0.2, 1.0, 2.5), ("warm_cool_mix", 0.25, 1.0, 1.5), ("mean_chroma", 0.03, 0.3, 0.5)], anchors: vec![0.0, 180.0], anchor_range: (40.0, 75.0), pull: 0.4, off_desat: 0.35, chroma_p95: 0.19, wb_neutralize: 0.25,
            skin_protect: 0.6, split: 0.038, ..d
        },
        // warm neutrals, the blue drained from the sky
        "warm_neutral" => Palette {
            affinity: &[("sky_frac", 0.08, 0.6, 2.0), ("warm_frac", 0.35, 1.0, 1.5)], anchor_range: (60.0, 85.0), pull: 0.35, off_desat: 0.3, chroma_p95: 0.10, wb_neutralize: 0.15, tints: [(0.0, 0.0), (0.0, 0.012), (0.0, 0.022)], sky_desat: 0.55,
            skin_protect: 0.7, split: 0.018, ..d
        },
        // hue climbs with brightness: red, orange, yellow
        "fire_ramp" => Palette {
            affinity: &[("warm_frac", 0.7, 1.0, 2.0), ("hue_conc", 0.7, 1.0, 1.0), ("mean_chroma", 0.04, 0.3, 1.0)], anchor_range: (45.0, 65.0), pull: 0.7, off_desat: 0.5, chroma_p95: 0.20, tints: [(-25.0, 0.040), (0.0, 0.030), (35.0, 0.030)], ..d
        },
        // mostly neutral, the photo's one strong colour kept
        "dusty_accent" => Palette { affinity: &[("neutral_frac", 0.5, 1.0, 2.0), ("mean_chroma", 0.0, 0.04, 1.0)], pull: 0.25, off_desat: 0.55, chroma_p95: 0.11, wb_neutralize: 0.2, skin_protect: 0.7, split: 0.022, ..d },
        // coloured lights gathered into a few strong hues over a quiet, cool dark
        "neon" => Palette {
            affinity: &[("light_frac", 0.012, 0.30, 2.0), ("light_variety", 5.0, 12.0, 3.0), ("chroma_p95", 0.07, 0.4, 1.0)], chroma_p95: 0.20, chroma_limit: (0.95, 1.4), skin_protect: 0.35, hue_drift: 0.0, sat_highlights: 0.0, density: 0.0, chroma_knee: 0.33,
            display_desat_start: 0.8, light_anchors: vec![350.0, 205.0, 62.0, 300.0, 138.0], light_pull: 0.65, light_boost: 0.35, ambient: (205.0, 0.034), ambient_desat: 0.4, ..d
        },
        _ => unreachable!("{name}"),
    }
}

pub fn tonal(name: &str) -> Option<&'static Tonal> { TONAL.iter().find(|t| t.name == name) }

pub fn compose(t: &Tonal, p: &Palette) -> Spec {
    let k = t.chroma_scale;
    let wash = |w: Wash| (w.0, w.1 * k);
    Spec {
        name: format!("{}+{}", t.name, p.name), key: t.key, spread: t.spread, exposure_limit: t.exposure_limit, contrast_limit: t.contrast_limit, display_contrast: t.display_contrast, display_mid: t.display_mid, display_desat_start: p.display_desat_start,
        wb_neutralize: p.wb_neutralize, anchors: p.anchors.clone(), anchor_range: p.anchor_range, pull: p.pull, off_desat: p.off_desat, chroma_p95: p.chroma_p95 * k, chroma_limit: p.chroma_limit, tint_shadows: wash(p.tints[0]),
        tint_mids: wash(p.tints[1]), tint_highlights: wash(p.tints[2]), hue_vs_hue: vec![], skip_editor_warm: false, sky_desat: p.sky_desat, skin_protect: p.skin_protect, density: t.density * p.density, chroma_knee: p.chroma_knee,
        hue_drift: p.hue_drift, skin_compress: 0.3, sat_shadows: 0.25, sat_highlights: 0.2 * p.sat_highlights, local_tone: 0.75, local_contrast: t.local_contrast, shadow_share: 0.5, split: p.split * k, light_anchors: p.light_anchors.clone(),
        light_pull: p.light_pull, light_boost: p.light_boost, ambient: p.ambient, ambient_desat: p.ambient_desat, light_keep: if p.light_anchors.is_empty() && p.role_targets.is_empty() { t.light_keep } else { 0.0 },
        role_targets: p.role_targets.clone(), role_reach: p.role_reach, role_cast: p.role_cast, cine: 0.0, fresh: false, fade: 0.0,
    }
}

/// Scene light in EV at ISO 100 at the photo's median; without exposure data a timid guess from the picture.
fn scene_ev(s: &Stats, ev100: Option<f64>) -> f64 {
    ev100.map_or_else(|| (12.0 + 1.5 * s.median - 4.0 * crate::color::smooth(s.dark_frac, 0.3, 0.6)).clamp(0.0, 16.0), |e| e + s.median)
}

/// Weighted mean of how well the measurements sit in their bands: 1 inside, falling to 0 over half a band's width outside.
fn affinity(s: &Stats, ev: f64, a: &[Band]) -> f64 {
    let fit = |off: &[f64], range| palette_fit(&s.hue_hist, off, range).1;
    let value = |n: &str| match n {
        "scene_ev" => ev, "spread" => s.spread, "haze" => s.haze, "dark_frac" => s.dark_frac, "warm_frac" => s.warm_frac, "cool_frac" => s.cool_frac, "hue_conc" => s.hue_conc, "mean_chroma" => s.mean_chroma, "sky_frac" => s.sky_frac,
        "neutral_frac" => s.neutral_frac, "light_frac" => s.light_frac, "light_variety" => s.light_variety, "chroma_p95" => s.chroma_p95, "warm_cool_mix" => 2.0 * s.warm_frac.min(s.cool_frac),
        "mono_fit" => fit(&[0.0], (0.0, 360.0)), "comp_gain" => fit(&[0.0, 180.0], (40.0, 95.0)) - fit(&[0.0], (0.0, 360.0)), "subject_cool" => (1.0 - s.subject_warmth / 0.015).clamp(0.0, 1.0),
        _ => unreachable!("{n}"),
    };
    let (mut num, mut den) = (0.0, 0.0);
    for &(n, lo, hi, w) in a {
        let (v, soft) = (value(n), ((hi - lo) * 0.5).max(1e-6));
        num += w * (1.0 - (lo - v).max(v - hi).max(0.0) / soft).max(0.0);
        den += w;
    }
    num / den
}

/// Python's round to n decimals.
pub fn round(v: f64, n: usize) -> f64 { format!("{v:.n$}").parse().unwrap() }

/// The tonal style from light and tone only, then the palette from colour only.
pub fn recommend(s: &Stats, ev100: Option<f64>, want: Option<&str>) -> (&'static Tonal, Palette) {
    let ev = scene_ev(s, ev100);
    let t = want.and_then(tonal).unwrap_or_else(|| first(TONAL.iter().map(|t| (affinity(s, ev, t.affinity), t))));
    // on a tie the palette that needed real light sources to score
    let p = first(t.palettes.iter().map(|&(n, prior)| {
        let p = palette(n);
        (round(affinity(s, ev, p.affinity) * (0.5 + 0.5 * prior), 2) + if p.light_anchors.is_empty() { 0.0 } else { 1e-6 }, p)
    }));
    (t, p)
}

/// The first of the best.
fn first<T>(v: impl Iterator<Item = (f64, T)>) -> T {
    v.reduce(|a, b| if b.0 > a.0 { b } else { a }).unwrap().1
}

/// One sentence on what was seen in the photo and what the look does about it.
pub fn reason(s: &Stats, t: &Tonal, y: &Spec, depth: bool) -> String {
    let light = match t.name { "day_hard" => "hard daylight", "day_soft" => "soft daylight", "atmosphere" => "haze and a short range of tones", "dusk" => "low or dim light", _ => "a dark scene" };
    let colour = if s.light_frac > 0.012 && s.light_variety > 4.0 { ", lamps of several colours" } else if s.light_frac > 0.012 { ", coloured lights" } else if s.warm_frac.min(s.cool_frac) > 0.2 { ", warm and cool side by side" } else if s.warm_frac > 0.6 { ", mostly warm colour" } else if s.cool_frac > 0.6 { ", mostly cool colour" } else if s.neutral_frac > 0.6 { ", little colour" } else { "" };
    let (sh, hi) = (y.tint_shadows, y.tint_highlights);
    let cool = |w: Wash| w.1 > 0.004 && (180.0..290.0).contains(&crate::color::wrap(w.0));
    let act = if !y.light_anchors.is_empty() { "lights gathered into a few clean hues" } else if y.palette() == "complementary" || (cool(sh) && !cool(hi)) { "shadows cooler, lights warmer" } else if y.palette() == "mono_warm" || y.palette() == "fire_ramp" { "one warm family of colour" }
        else if y.palette() == "mono_cool" || cool(sh) { "one cool family of colour" } else { "the photo's own colours, cleaner and deeper" };
    format!("seen: {light}{colour}. Done: tone of film, {act}{}", if depth { ", background quieter than the subject" } else { "" })
}
