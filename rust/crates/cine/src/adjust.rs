//! The user's own controls on a look. They work on scene light, before the display curve, so bright parts that were recorded come back
//! when they are turned down. Every amount here is an `assumption`, by eye.
use crate::color::*;
use crate::grade::{guided, log_y, px, size, Params};
use crate::plan::{Depth, DYE};
use cf_core::fast::Fast;
use cf_core::{ops, wheels::Wheels, Img};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

/// Group, name, label, least, most, step, what it does. The page builds its sliders from this list.
pub const CONTROLS: [(&str, &str, &str, f64, f64, f64, &str); 18] = [
    ("Look", "amount", "Amount of the look", -100.0, 50.0, 1.0, "-100: the plain photo. Above 0 the look goes further than the engine chose"),
    ("Look", "depth", "Background apart", -100.0, 100.0, 1.0, "Right: darker, cooler, quieter behind the subject. Left: no difference between near and far"),
    ("Look", "density", "Colour depth", -100.0, 100.0, 1.0, "Strong colours darken as they deepen, as in film dye. Greys and skin hardly move"),
    ("Look", "skin", "Natural skin", -100.0, 100.0, 1.0, "Right: skin keeps the photo's own colour. Left: the look colours skin too"),
    ("Look", "clarity", "Local contrast", -100.0, 100.0, 1.0, "Contrast of texture, without halos at edges"),
    ("Light", "exposure", "Exposure", -3.0, 3.0, 0.05, "In stops, in scene light"),
    ("Light", "contrast", "Contrast", -100.0, 100.0, 1.0, "About middle grey"),
    ("Light", "highlights", "Highlights", -100.0, 100.0, 1.0, "Left: recorded detail in bright parts comes back"),
    ("Light", "midtones", "Midtones", -100.0, 100.0, 1.0, "Brightness of the middle"),
    ("Light", "shadows", "Shadows", -100.0, 100.0, 1.0, "Right: opens dark regions and keeps their contrast"),
    ("Light", "matte", "Faded blacks", 0.0, 100.0, 1.0, "Black turns to dark grey, as on a faded print"),
    ("Colour", "temp", "Temperature", -100.0, 100.0, 1.0, "Left: cooler. Right: warmer"),
    ("Colour", "tint", "Tint", -100.0, 100.0, 1.0, "Left: greener. Right: more magenta"),
    ("Colour", "saturation", "Saturation", -100.0, 100.0, 1.0, "Strength of all colour"),
    ("Two lights", "warm_light", "Warm light", -100.0, 100.0, 1.0, "Brightness of what the warm light falls on"),
    ("Two lights", "warm_colour", "Colour of the warm light", -100.0, 100.0, 1.0, "Left: cooler. Right: warmer"),
    ("Two lights", "cool_light", "Cool light", -100.0, 100.0, 1.0, "Brightness of what the cool light falls on"),
    ("Two lights", "cool_colour", "Colour of the cool light", -100.0, 100.0, 1.0, "Left: cooler. Right: warmer"),
];
const WHEELS: [[&str; 2]; 3] = [["hl_hue", "hl_amt"], ["mid_hue", "mid_amt"], ["sh_hue", "sh_amt"]];
/// Centre and width in stops about grey: highlights, midtones, shadows.
const ZONES: [(f32, f32); 3] = [(2.0, 1.2), (0.0, 1.2), (-3.0, 1.5)];

/// Filters before black and white film: share of red, green and blue light.
pub const FILTERS: [(&str, &str, [f64; 3]); 6] = [
    ("none", "no filter", [0.2627, 0.6780, 0.0593]), ("yellow", "a yellow filter", [0.42, 0.54, 0.04]), ("orange", "an orange filter", [0.60, 0.37, 0.03]), ("red", "a red filter", [0.80, 0.18, 0.02]), ("green", "a green filter", [0.10, 0.86, 0.04]),
    ("blue", "a blue filter", [0.05, 0.25, 0.70]),
];

/// What the engine learned about a photo that the controls need.
#[derive(Clone, Default)]
pub struct Know {
    /// white of the plain photo
    pub peak: f64,
    pub depth: Depth,
    pub lights: Option<Lights>,
}

/// A photo lit by two lights: their red against blue, in stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lights { pub cool: f64, pub warm: f64 }

/// Red against blue of each pixel, in stops; near black, where it is only noise, nothing.
fn warmth(x: &Img) -> Img {
    const DARK: f32 = 0.004;
    Img { h: x.h, w: x.w, c: 1, d: x.d.par_chunks_exact(3).with_min_len(1024).map(|p| ((p[0].max(0.0) + DARK) / (p[2].max(0.0) + DARK)).qlog2()).collect() }
}

/// The same by region. Steps of colour stay sharp, texture and noise within a region go.
fn regions(x: &Img) -> Img { guided(&warmth(x), None, 0.03, 0.06) }

impl Lights {
    /// None where one light makes the whole picture.
    pub fn of(x: &Img) -> Option<Lights> {
        let (h, w) = size(x.h, x.w, 384.0);
        let u = regions(&ops::resize_area(x, h, w)).d;
        let mean = |v: &[f32]| v.iter().map(|v| *v as f64).sum::<f64>() / v.len().max(1) as f64;
        let mut cut = mean(&u);
        for _ in 0..30 {
            let (a, b): (Vec<f32>, Vec<f32>) = u.iter().partition(|v| (**v as f64) < cut);
            let least = u.len() / 20;
            if a.len() < least || b.len() < least { return None }
            let l = Lights { cool: mean(&a), warm: mean(&b) };
            let now = 0.5 * (l.cool + l.warm);
            if (now - cut).abs() < 1e-3 { return (l.warm - l.cool > 0.8).then_some(l) }
            cut = now;
        }
        None
    }

    /// Share of the warm light, 0..1, its edges following the photo's.
    pub fn map(&self, x: &Img) -> Img {
        regions(x).map(|v| smooth(v as f64, self.cool, self.warm) as f32)
    }
}

/// Gains on red, green and blue that keep the brightness of grey.
fn white(temp: f64, tint: f64) -> [f64; 3] {
    let g = [temp + 0.5 * tint, -tint, 0.5 * tint - temp].map(Fast::qexp2);
    let y = luma(g);
    g.map(|v| v / y)
}

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Adjust {
    v: [f64; CONTROLS.len()],
    wheels: Wheels,
    filter: Option<usize>,
}

impl Adjust {
    pub fn read(v: &Value) -> Adjust {
        let n = |k: &str, lo: f64, hi: f64| v[k].as_f64().filter(|v| v.is_finite()).unwrap_or(0.0).clamp(lo, hi);
        Adjust { v: CONTROLS.map(|c| n(c.1, c.3, c.4)), wheels: Wheels(WHEELS.map(|[h, a]| (n(h, 0.0, 360.0), n(a, 0.0, 100.0)))), filter: FILTERS.iter().position(|f| Some(f.0) == v["filter"].as_str()) }
    }

    /// The controls that were moved, by name.
    pub fn show(&self) -> Map<String, Value> {
        let wheels = WHEELS.iter().zip(self.wheels.0).filter(|(_, w)| w.1 != 0.0).flat_map(|(k, w)| [(k[0], w.0), (k[1], w.1)]);
        let mut o: Map<_, _> = CONTROLS.iter().map(|c| c.1).zip(self.v).filter(|(_, v)| *v != 0.0).chain(wheels).map(|(k, v)| (k.to_string(), json!((v * 100.0).round() / 100.0))).collect();
        if let Some(f) = self.filter { o.insert("filter".into(), json!(FILTERS[f].0)); }
        o
    }

    pub fn is_off(&self) -> bool { self.show().is_empty() }

    fn at(&self, name: &str) -> f64 {
        let i = CONTROLS.iter().position(|c| c.1 == name).unwrap();
        if name == "exposure" { self.v[i] } else { self.v[i] / 100.0 }
    }

    /// The look with what the user changed in the look itself.
    pub fn params(&self, p: &Params, k: &Know) -> Params {
        let amount = 1.0 + self.at("amount");
        let mut p = p.amount(amount, k.peak);
        let d = self.at("depth");
        if d != 0.0 {
            if p.no_depth() { p.depth_subject = k.depth.subject }
            let less = 1.0 + d.min(0.0);
            for v in [&mut p.depth_ev, &mut p.depth_fg_ev, &mut p.depth_cool, &mut p.depth_desat, &mut p.depth_subj_warm] { *v *= less }
            if d > 0.0 {
                let mut q = Params::default();
                k.depth.put(&mut q, d);
                if p.mono.is_some() { (q.depth_cool, q.depth_desat, q.depth_subj_warm) = (0.0, 0.0, 0.0) }
                for (v, more) in [(&mut p.depth_ev, q.depth_ev), (&mut p.depth_fg_ev, q.depth_fg_ev), (&mut p.depth_cool, q.depth_cool), (&mut p.depth_desat, q.depth_desat), (&mut p.depth_subj_warm, q.depth_subj_warm)] { *v += more }
            }
        }
        p.dye = (p.dye + DYE * self.at("density")).max(0.0);
        let s = self.at("skin");
        p.skin_protect += s * if s > 0.0 { 1.0 - p.skin_protect } else { p.skin_protect };
        p.local_contrast = (p.local_contrast + 0.35 * self.at("clarity")).max(0.5);
        if let Some(f) = self.filter.filter(|_| p.mono.is_some()) { p.mono = Some(FILTERS[f].2) }
        // more light needs a softer way into white
        p.display.peak_in = (p.display.peak_in * (0.5 * self.at("exposure").max(0.0)).qexp2()).min(64.0);
        p.display.lift = 0.02 * self.at("matte");
        p
    }

    /// Each of two lights on its own, before anything else.
    pub fn relight(&self, x: &mut Img, k: &Know) {
        let side = |light: &str, colour: &str| { let e = self.at(light); white(0.7 * self.at(colour), 0.0).map(|v| v.qlog2() + e) };
        let (warm, cool) = (side("warm_light", "warm_colour"), side("cool_light", "cool_colour"));
        let Some(l) = k.lights.filter(|_| warm.iter().chain(&cool).any(|v| v.abs() > 1e-12)) else { return };
        let m = l.map(x);
        x.d.par_chunks_exact_mut(3).zip(&m.d).with_min_len(1024).for_each(|(p, m)| {
            let m = *m as f64;
            (0..3).for_each(|i| p[i] = (p[i] as f64 * (cool[i] + m * (warm[i] - cool[i])).qexp2()) as f32);
        });
    }

    /// Light and colour of the graded scene, grey at 0.18. regions: dark and bright are judged by region, which keeps texture.
    pub fn light(&self, x: &mut Img, regions: bool) {
        let [ev, contrast, hi, mid, sh, sat] = ["exposure", "contrast", "highlights", "midtones", "shadows", "saturation"].map(|k| self.at(k));
        let g = white(0.5 * self.at("temp"), 0.5 * self.at("tint")).map(|v| (v * ev.qexp2()) as f32);
        if g != [1.0; 3] { x.each_px(|p| p.iter_mut().zip(g).for_each(|(v, g)| *v *= g)) }
        let wheels = self.wheels.0.iter().any(|w| w.1 != 0.0);
        if [contrast, hi, mid, sh] != [0.0; 4] || wheels {
            let ly = log_y(x, 0.18, 1e-9);
            let base = (regions && (hi != 0.0 || sh != 0.0)).then(|| guided(&ly, None, 0.03, 0.25));
            x.d.par_chunks_exact_mut(3).enumerate().with_min_len(256).for_each(|(i, p)| {
                let s = (ly.d[i] as f64).max(-14.0);
                let b = base.as_ref().map_or(s, |b| s + 0.75 * (b.d[i] as f64 - s));
                let d = 0.5 * contrast * s + 1.5 * (hi * smooth(b, -0.5, 2.5) + sh * smooth(-b, 0.0, 4.0)) + 0.75 * mid * (-0.5 * (s / 1.2).powi(2)).qexp();
                let mut g = [d as f32; 3];
                if wheels {
                    // the wheels' offsets at this tone, as gains
                    let y = (s + d) as f32;
                    let o = self.wheels.offsets(y, ZONES, 0.35);
                    (0..3).for_each(|i| g[i] += o[i]);
                }
                p.iter_mut().zip(g).for_each(|(v, g)| *v *= g.qexp2());
            });
        }
        if sat != 0.0 {
            x.each_px(|p| { let [l, a, b] = to_lab(px(p)); p.copy_from_slice(&from_lab([l, a * (1.0 + sat), b * (1.0 + sat)]).map(|v| v as f32)) });
        }
    }
}
