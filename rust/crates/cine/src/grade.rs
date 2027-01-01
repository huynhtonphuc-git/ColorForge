//! The fixed stack of operators that turns scene light into a look. Looks change its parameters, never its order:
//! exposure, white balance, contrast, shadows and highlights placed by region, local contrast; then in Oklab the hue curves, palette,
//! lights against ambient, washes, chroma and depth; then the display curve.
use cf_core::fast::Fast;
use crate::color::*;
use cf_core::{color::V3, morph, ops, Img};
use rayon::prelude::*;
use serde::Serialize;

/// A hue in Oklch degrees and an Oklab chroma (or, in hue curves, a change).
pub type Wash = (f64, f64);

/// Hue of skin in Oklch degrees (`assumption`, from published facial colour means).
pub const SKIN: f64 = 50.0;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Display {
    pub contrast: f64,
    /// scene value that reaches white
    pub peak_in: f64,
    /// display light of scene 18 % grey
    pub mid_out: f64,
    /// display light from which colour gives way to white
    pub white_desat_start: f64,
    /// 0: colours outside the gamut go to its edge; else the share of the way there from which they are eased in
    #[serde(skip_serializing_if = "zero")]
    pub ease: f64,
    /// light that black gives on a faded print
    #[serde(skip_serializing_if = "zero")]
    pub lift: f64,
}

pub fn zero(v: &f64) -> bool { *v == 0.0 }

impl Default for Display {
    fn default() -> Display {
        Display { contrast: 1.15, peak_in: 16.0, mid_out: 0.18, white_desat_start: 0.55, ease: 0.0, lift: 0.0 }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Params {
    pub exposure: f64,
    pub slope: V3,
    pub contrast: f64,
    pub pivot: f64,
    /// stops, shadows and highlights placed separately
    pub shadows_ev: f64,
    pub highlights_ev: f64,
    /// 0..1: the zones follow regions instead of single pixels
    pub local_tone: f64,
    pub local_contrast: f64,
    pub tint_shadows: Wash,
    pub tint_mids: Wash,
    pub tint_highlights: Wash,
    pub hue_vs_hue: Vec<Wash>,
    pub hue_vs_sat: Vec<Wash>,
    pub palette_anchors: Vec<f64>,
    pub palette_pull: f64,
    pub palette_off_desat: f64,
    pub light_anchors: Vec<f64>,
    pub light_pull: f64,
    pub light_boost: f64,
    pub ambient: Wash,
    pub ambient_mid: Wash,
    pub ambient_high: Wash,
    pub ambient_desat: f64,
    /// 0..1: lit signs keep their own hue
    pub light_keep: f64,
    pub chroma: f64,
    pub density: f64,
    /// density as dye has it: strong colours deepen, each hue by its own amount
    #[serde(skip_serializing_if = "zero")]
    pub dye: f64,
    pub chroma_knee: f64,
    pub hue_drift: f64,
    pub skin_compress: f64,
    /// the photo's own skin hue, from SKIN, and the turn of all skin together, degrees
    #[serde(skip_serializing_if = "zero")]
    pub skin_off: f64,
    #[serde(skip_serializing_if = "zero")]
    pub skin_turn: f64,
    pub skin_protect: f64,
    pub sat_shadows: f64,
    pub sat_highlights: f64,
    /// nearness of the subject's plane; nothing moves there
    pub depth_subject: f64,
    pub depth_ev: f64,
    pub depth_fg_ev: f64,
    pub depth_cool: f64,
    pub depth_desat: f64,
    pub depth_subj_warm: f64,
    /// black and white: how much of each light the film sees, sum 1
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mono: Option<V3>,
    pub display: Display,
}

impl Default for Params {
    fn default() -> Params {
        let z = (0.0, 0.0);
        Params {
            exposure: 0.0, slope: [1.0; 3], contrast: 1.0, pivot: 0.18, shadows_ev: 0.0, highlights_ev: 0.0, local_tone: 0.0, local_contrast: 1.0, tint_shadows: z, tint_mids: z, tint_highlights: z,
            hue_vs_hue: vec![], hue_vs_sat: vec![], palette_anchors: vec![], palette_pull: 0.0, palette_off_desat: 0.0, light_anchors: vec![], light_pull: 0.0, light_boost: 0.0, ambient: z, ambient_mid: z,
            ambient_high: z, ambient_desat: 0.0, light_keep: 0.0, chroma: 1.0, density: 0.0, dye: 0.0, skin_off: 0.0, skin_turn: 0.0, chroma_knee: 0.0, hue_drift: 0.0, skin_compress: 0.0, skin_protect: 0.0, sat_shadows: 0.0, sat_highlights: 0.0,
            depth_subject: 0.5, depth_ev: 0.0, depth_fg_ev: 0.0, depth_cool: 0.0, depth_desat: 0.0, depth_subj_warm: 0.0, mono: None, display: Display::default(),
        }
    }
}

impl Params {
    /// The photo without a look, its white at the brightness the camera really recorded.
    pub fn neutral(proxy: &Img) -> Params {
        Params { display: Display { peak_in: scene_white(proxy), ..Default::default() }, ..Default::default() }
    }

    /// The same light and dark without any colour.
    pub fn tone_only(&self) -> Params {
        let p = self.clone();
        Params {
            exposure: p.exposure, slope: p.slope, contrast: p.contrast, pivot: p.pivot, shadows_ev: p.shadows_ev, highlights_ev: p.highlights_ev, local_tone: p.local_tone, local_contrast: p.local_contrast,
            depth_subject: p.depth_subject, depth_ev: p.depth_ev, depth_fg_ev: p.depth_fg_ev, display: p.display, ..Default::default()
        }
    }

    /// The look taken k of the way from the plain photo, whose white is at `peak`; above 1 it goes further.
    pub fn amount(&self, k: f64, peak: f64) -> Params {
        if k == 1.0 { return self.clone() }
        let (mut p, b) = (self.clone(), Display::default());
        let to = |from: f64, v: f64| from + (v - from) * k;
        p.exposure *= k;
        p.pivot *= (self.exposure * (k - 1.0)).qexp2();
        p.slope = p.slope.map(|v| v.qpow(k));
        (p.contrast, p.local_contrast, p.chroma) = (to(1.0, p.contrast), to(1.0, p.local_contrast), to(1.0, p.chroma).max(0.0));
        for v in [&mut p.shadows_ev, &mut p.highlights_ev, &mut p.palette_pull, &mut p.palette_off_desat, &mut p.light_pull, &mut p.light_boost, &mut p.ambient_desat, &mut p.light_keep, &mut p.density, &mut p.dye, &mut p.hue_drift, &mut p.skin_compress, &mut p.skin_turn, &mut p.sat_shadows,
            &mut p.sat_highlights, &mut p.depth_ev, &mut p.depth_fg_ev, &mut p.depth_cool, &mut p.depth_desat, &mut p.depth_subj_warm] { *v *= k }
        for v in [&mut p.palette_pull, &mut p.palette_off_desat, &mut p.light_pull, &mut p.light_keep, &mut p.ambient_desat, &mut p.skin_compress] { *v = v.min(1.0) }
        for w in [&mut p.tint_shadows, &mut p.tint_mids, &mut p.tint_highlights, &mut p.ambient, &mut p.ambient_mid, &mut p.ambient_high].into_iter().chain(&mut p.hue_vs_hue).chain(&mut p.hue_vs_sat) { w.1 *= k }
        p.chroma_knee = if k > 0.0 { p.chroma_knee / k } else { 0.0 };
        let d = &mut p.display;
        (d.contrast, d.mid_out, d.white_desat_start) = (to(b.contrast, d.contrast), to(b.mid_out, d.mid_out), to(b.white_desat_start, d.white_desat_start).clamp(0.2, 0.95));
        d.peak_in = (peak * (d.peak_in / peak).qpow(k)).clamp(1.0, 64.0);
        p
    }

    pub fn no_depth(&self) -> bool {
        [self.depth_ev, self.depth_fg_ev, self.depth_cool, self.depth_desat, self.depth_subj_warm] == [0.0; 5]
    }

    fn no_colour(&self) -> bool {
        [self.tint_shadows.1, self.tint_mids.1, self.tint_highlights.1, self.ambient.1, self.ambient_mid.1, self.ambient_high.1, self.ambient_desat, self.light_boost, self.density, self.dye, self.skin_turn, self.chroma_knee, self.hue_drift, self.skin_compress, self.sat_shadows, self.sat_highlights].iter().all(|v| *v == 0.0)
            && self.hue_vs_hue.is_empty() && self.hue_vs_sat.is_empty() && (self.palette_anchors.is_empty() || (self.palette_pull == 0.0 && self.palette_off_desat == 0.0)) && (self.light_anchors.is_empty() || self.light_pull == 0.0) && self.chroma == 1.0
    }
}

/// Smooth curve over the hue circle through knots. None: 0 everywhere.
struct Curve(Vec<Wash>);

impl Curve {
    fn new(k: &[Wash]) -> Curve {
        let mut p: Vec<Wash> = k.iter().map(|&(h, v)| (wrap(h), v)).collect();
        p.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let (Some(&a), Some(&b)) = (p.first(), p.last()) {
            p.insert(0, (b.0 - 360.0, b.1));
            p.push((a.0 + 360.0, a.1));
        }
        Curve(p)
    }

    fn at(&self, h: f64) -> f64 {
        if self.0.is_empty() { return 0.0 }
        let i = self.0.partition_point(|k| k.0 <= h).clamp(1, self.0.len() - 1);
        let (a, b) = (self.0[i - 1], self.0[i]);
        let t = smooth(h, a.0, b.0);
        a.1 * (1.0 - t) + b.1 * t
    }
}

/// Shadow, mid and highlight shares of a tone in stops about the pivot; they sum to 1.
pub fn zones(stops: f64) -> [f64; 3] {
    let (sh, hi) = (1.0 - smooth(stops, -3.5, 0.5), smooth(stops, -0.5, 3.5));
    [sh, 1.0 - sh - hi, hi]
}

fn window(h: f64, centre: f64, width: f64) -> f64 {
    1.0 - smooth(turn(h, centre).abs(), 0.0, width)
}

/// Light sources and what they light: clearly brighter than the pivot and coloured.
fn light_mask(c: f64, stops: f64) -> f64 {
    smooth(stops, 0.5, 2.5) * smooth(c, 0.03, 0.09)
}

/// Skin-like by hue, chroma and lightness; also catches wood and sand.
pub fn skin_like([l, a, b]: V3) -> f64 {
    let band = |x: f64, lo: f64, hi: f64| { let e = (hi - lo) * 0.25; smooth(x, lo, lo + e) * (1.0 - smooth(x, hi - e, hi)) };
    band(hue(a, b), 20.0, 80.0) * band(a.qhypot(b), 0.03, 0.18) * band(l, 0.3, 0.92)
}

pub fn skin_not_light(lab: V3, stops: f64) -> f64 {
    skin_like(lab) * (1.0 - light_mask(lab[1].qhypot(lab[2]), stops))
}

fn polar([l, a, b]: V3) -> V3 { [l, a.qhypot(b), hue(a, b)] }
fn flat([l, c, h]: V3) -> V3 { let (s, k) = cf_core::fast::wide::sin_cos_deg(h); [l, c * k, c * s] }

/// Hues gathered toward a palette, and what stays off it greyed. A hue far from every anchor is never carried across the wheel.
fn palette([l, c, h]: V3, anchors: &[f64], pull: f64, off: f64, sigma: f64, reach: f64) -> V3 {
    let (mut sw, mut sd, mut near) = (0.0, 0.0, f64::INFINITY);
    for a in anchors {
        let d = turn(*a, h);
        let w = (-0.5 * (d / sigma).powi(2)).qexp() + 1e-6;
        sw += w;
        sd += w * d;
        near = near.min(d.abs());
    }
    let g = smooth(c, 0.0, 0.03);
    let h2 = h + pull * sd / sw * (1.0 - smooth(near, reach, 2.0 * reach)) * g;
    let far = anchors.iter().map(|a| turn(*a, h2).abs()).fold(f64::INFINITY, f64::min);
    [l, c * (1.0 - off * g * smooth(far, 20.0, 90.0)), wrap(h2)]
}

/// Washes fade out toward black, which has no room for colour.
fn toe(l: f64) -> f64 { smooth(l, 0.0, 0.28) }

struct Colour<'a> {
    p: &'a Params,
    hh: Curve,
    hs: Curve,
    tints: [V2; 3],
    ambient: [V2; 3],
    zoned: bool,
}

type V2 = [f64; 2];

fn vec2((h, c): Wash) -> V2 { let (s, k) = cf_core::fast::wide::sin_cos_deg(h); [c * k, c * s] }

impl Colour<'_> {
    fn new(p: &Params) -> Colour<'_> {
        Colour {
            p, hh: Curve::new(&p.hue_vs_hue), hs: Curve::new(&p.hue_vs_sat), tints: [p.tint_shadows, p.tint_mids, p.tint_highlights].map(vec2), ambient: [p.ambient, p.ambient_mid, p.ambient_high].map(vec2),
            zoned: p.ambient_mid.1 != 0.0 || p.ambient_high.1 != 0.0,
        }
    }

    fn run(&self, mut x: V3, near: Option<f64>) -> V3 {
        let p = self.p;
        // distance from the subject's plane, 0 at the subject
        let plane = near.map(|n| {
            let ease = |t: f64| smooth(t, 0.0, 1.0);
            (ease((p.depth_subject - n) / p.depth_subject.max(1e-3)), ease((n - p.depth_subject) / (1.0 - p.depth_subject).max(1e-3)))
        });
        if let Some((far, fg)) = plane {
            let k = (-(p.depth_ev * far + p.depth_fg_ev * fg)).qexp2();
            x = x.map(|v| v * k);
        }
        let lab0 = to_lab(x);
        let stops = (luma(x).max(1e-9) / p.pivot).qlog2();
        let z = zones(stops);
        let [l, c0, h0] = polar(lab0);

        let w = smooth(c0, 0.0, 0.03);
        let (mut h, c) = (wrap(h0 + self.hh.at(h0) * w), c0 * (1.0 + self.hs.at(h0) * w));
        let centre = SKIN + p.skin_off;
        h = wrap(h + (p.skin_turn + p.skin_compress * turn(centre, h)) * window(h, centre, 32.0));
        let skin = [l, c, h];
        if p.hue_drift != 0.0 {
            // hue moves with intensity as on print stock: red to orange, green to olive, blue to cyan (amounts are assumptions)
            let d = 12.0 * window(h, 22.0, 26.0) - 10.0 * window(h, 140.0, 45.0) - 16.0 * window(h, 262.0, 40.0);
            h = wrap(h + p.hue_drift * d * (0.35 + 0.65 * smooth(stops, -2.0, 2.5)) * smooth(c, 0.0, 0.03));
        }
        let mut q = [l, c, h];
        if !p.palette_anchors.is_empty() && (p.palette_pull != 0.0 || p.palette_off_desat != 0.0) { q = palette(q, &p.palette_anchors, p.palette_pull, p.palette_off_desat, 45.0, 55.0) }

        // lights and ambient apart
        let mut o = flat(q);
        let t = toe(l);
        let emit = light_mask(q[1], stops);
        if !p.light_anchors.is_empty() && p.light_pull != 0.0 && emit > 0.0 {
            let m = flat(palette(q, &p.light_anchors, p.light_pull, 0.0, 30.0, 70.0));
            (1..3).for_each(|i| o[i] += (m[i] - o[i]) * emit);
        }
        let gain = (1.0 + p.light_boost * emit) * (1.0 - p.ambient_desat * (1.0 - emit));
        let amb = if self.zoned { z } else { [1.0 - smooth(stops, 0.0, 3.0), 0.0, 0.0] };
        for i in 1..3 {
            o[i] *= gain;
            for k in 0..3 { o[i] += (1.0 - emit) * amb[k] * t * self.ambient[k][i - 1] + z[k] * t * self.tints[k][i - 1] }
        }

        // strength of colour; strong colours darken a little
        let c1 = o[1].qhypot(o[2]);
        let (mut l, mut c2) = (l, c1 * p.chroma);
        if p.dye > 0.0 { (l, c2) = deepen([l, o[1] * p.chroma, o[2] * p.chroma], p.dye) }
        if p.chroma_knee > 0.0 { c2 = p.chroma_knee * (c2 / p.chroma_knee).qtanh() }
        let k = c2 / c1.max(1e-9) * (1.0 - p.sat_shadows * (1.0 - smooth(stops, -6.0, -2.0)) - p.sat_highlights * smooth(stops, 1.0, 3.5));
        o = [l * (1.0 - p.density * c2), o[1] * k, o[2] * k];

        if p.light_keep > 0.0 {
            let (m, c) = (light_mask(c0, stops) * p.light_keep, o[1].qhypot(o[2]));
            (1..3).for_each(|i| o[i] += (lab0[i] / c0.max(1e-9) * c - o[i]) * m);
        }
        if let Some((far, fg)) = plane {
            let (k, t) = (1.0 - p.depth_desat * far, toe(o[0]) * (1.0 - z[2]));
            let (cool, warm) = (vec2((230.0, far * t * p.depth_cool)), vec2((SKIN, (1.0 - far) * (1.0 - fg) * t * p.depth_subj_warm)));
            (1..3).for_each(|i| o[i] = o[i] * k + cool[i - 1] + warm[i - 1]);
        }
        if p.skin_protect > 0.0 {
            let (s, keep) = (flat(skin), 1.0 - skin_not_light(lab0, stops) * p.skin_protect);
            o = std::array::from_fn(|i| s[i] + (o[i] - s[i]) * keep);
        }
        from_lab(o)
    }
}

/// Lightness and chroma of a colour (Oklab) seen through more dye: each of its three lights to a power, the strongest staying.
fn deepen(lab: V3, dye: f64) -> (f64, f64) {
    let v = from_lab(lab);
    // the strongest of the three, without the crease a plain maximum has; exact for greys
    let n = (v.iter().map(|v| v.max(0.0).powi(12)).sum::<f64>() / 3.0).qpow(1.0 / 12.0);
    if n < 1e-9 { return (lab[0], lab[1].qhypot(lab[2])) }
    let [l, a, b] = to_lab(v.map(|v| (v.abs() / n).qpow(1.0 + dye).copysign(v) * n));
    (l, a.qhypot(b))
}

/// Python's round of a size.
pub fn size(h: usize, w: usize, side: f64) -> (usize, usize) {
    let k = side / h.max(w) as f64;
    let f = |v: usize| (v as f64 * k).round_ties_even().max(1.0) as usize;
    if k < 1.0 { (f(h), f(w)) } else { (h, w) }
}

fn boxes(x: &Img, r: usize) -> Img { morph::box_mean(x, r, ops::Border::Reflect) }

fn zip(a: &Img, b: &Img, f: impl Fn(f32, f32) -> f32 + Sync) -> Img {
    Img { h: a.h, w: a.w, c: 1, d: a.d.par_iter().zip(&b.d).with_min_len(4096).map(|(&a, &b)| f(a, b)).collect() }
}

/// Guided filter with its coefficients found on a copy at most 640 px long and applied at full size.
pub fn guided(guide: &Img, src: Option<&Img>, radius: f64, eps: f32) -> Img {
    let (h, w) = size(guide.h, guide.w, 640.0);
    let g = ops::resize_area(guide, h, w);
    let s = src.map_or_else(|| g.clone(), |s| ops::resize_linear(s, h, w));
    let r = (radius * (h as f64).qhypot(w as f64)).round_ties_even().max(1.0) as usize;
    let (mi, mp) = (boxes(&g, r), boxes(&s, r));
    let cov = zip(&boxes(&zip(&g, &s, |a, b| a * b), r), &zip(&mi, &mp, |a, b| a * b), |a, b| a - b);
    let var = zip(&boxes(&zip(&g, &g, |a, b| a * b), r), &mi, |a, b| a - b * b);
    let a = zip(&cov, &var, |c, v| c / (v + eps));
    let b = zip(&mp, &zip(&a, &mi, |a, b| a * b), |a, b| a - b);
    let (a, b) = (ops::resize_linear(&boxes(&a, r), guide.h, guide.w), ops::resize_linear(&boxes(&b, r), guide.h, guide.w));
    zip(&zip(&a, guide, |a, g| a * g), &b, |a, b| a + b)
}

pub fn log_y(x: &Img, pivot: f64, floor: f64) -> Img {
    Img { h: x.h, w: x.w, c: 1, d: x.d.par_chunks_exact(3).with_min_len(1024).map(|p| (luma(px(p)).max(floor) / pivot).qlog2() as f32).collect() }
}

pub fn px(p: &[f32]) -> V3 { [p[0] as f64, p[1] as f64, p[2] as f64] }

/// The small nearness map at the photo's size, its edges following the photo's.
pub fn full_map(near: &Img, x: &Img) -> Img {
    let g = log_y(x, 0.18, 1e-6).map(|v| v.clamp(-10.0, 8.0));
    guided(&g, Some(near), 0.02, 0.02).map(|v| v.clamp(0.0, 1.0))
}

fn gains(x: &mut Img, g: impl Fn(usize) -> f64 + Sync) {
    x.d.par_chunks_exact_mut(3).enumerate().with_min_len(1024).for_each(|(i, p)| { let k = g(i); p.iter_mut().for_each(|v| *v = (*v as f64 * k) as f32) });
}

/// Exposure, white balance, black and white, contrast, zones and local contrast.
fn tone(x: &mut Img, p: &Params) {
    let k = p.slope.map(|s| s * p.exposure.qexp2());
    x.each_px(|q| {
        let mut v: V3 = std::array::from_fn(|i| q[i] as f64 * k[i]);
        if let Some(m) = p.mono { v = [(v[0] * m[0] + v[1] * m[1] + v[2] * m[2]).max(0.0); 3] }
        let g = if p.contrast == 1.0 { 1.0 } else { (luma(v).max(1e-9) / p.pivot).qpow(p.contrast - 1.0) };
        (0..3).for_each(|i| q[i] = (v[i] * g) as f32);
    });
    let (moved, local) = (p.shadows_ev != 0.0 || p.highlights_ev != 0.0, p.local_contrast != 1.0);
    if !moved && !local { return }
    let ly = log_y(x, p.pivot, 1e-9);
    let base = (local || p.local_tone > 0.0).then(|| guided(&ly, None, 0.03, 0.25));
    if moved {
        let (sh, hi) = (p.shadows_ev.clamp(-1.5, 1.5), p.highlights_ev.clamp(-1.5, 1.5));
        gains(x, |i| {
            let s = ly.d[i] as f64;
            let s = base.as_ref().map_or(s, |b| s + p.local_tone * (b.d[i] as f64 - s));
            (sh * smooth(-s / 4.0, 0.0, 1.0) + hi * smooth(s / 4.0, 0.0, 1.0)).qexp2()
        });
    }
    if local {
        let ly = if moved { log_y(x, p.pivot, 1e-9) } else { ly };
        let base = if moved { guided(&ly, None, 0.03, 0.25) } else { base.unwrap() };
        gains(x, |i| ((p.local_contrast - 1.0) * (ly.d[i] - base.d[i]) as f64).clamp(-1.5, 1.5).qexp2());
    }
}

/// Everything before the display, in scene light.
pub fn linear(x: &Img, p: &Params, near: Option<&Img>) -> Img {
    let mut x = x.clone();
    tone(&mut x, p);
    let near = near.filter(|_| !p.no_depth());
    if !p.no_colour() || near.is_some() {
        let c = Colour::new(p);
        x.d.par_chunks_exact_mut(3).enumerate().with_min_len(256).for_each(|(i, q)| q.copy_from_slice(&c.run(px(q), near.map(|n| n.d[i] as f64)).map(|v| v as f32)));
    }
    x
}

/// The display curve: the form of ACES 2.0 (Academy, Apache-2.0; flare 0.04), solved so that grey and white land where asked.
pub struct Curve2 {
    g: f64,
    peak: f64,
    s: f64,
    m: f64,
}

const FLARE: f64 = 0.04;

impl Curve2 {
    pub fn new(d: &Display) -> Curve2 {
        let m1 = 0.5 * (1.0 + (1.0 + 4.0 * FLARE).sqrt());
        let r = d.peak_in / m1;
        let at = |w: f64| { let c = Curve2 { g: d.contrast, peak: f64::INFINITY, s: w * m1, m: m1 / (r / (r + w)).qpow(d.contrast) }; (c.at(0.18), c) };
        let (mut lo, mut hi) = (1e-6f64, 1e4f64);
        for _ in 0..80 {
            let mid = (lo * hi).sqrt();
            if at(mid).0 > d.mid_out { lo = mid } else { hi = mid }
        }
        Curve2 { peak: d.peak_in, ..at((lo * hi).sqrt()).1 }
    }

    /// Scene luminance to display light 0..1.
    pub fn at(&self, x: f64) -> f64 {
        let x = x.max(0.0).min(self.peak);
        let f = self.m * (x / (x + self.s)).qpow(self.g);
        (f * f / (f + FLARE)).min(1.0)
    }
}

/// The photo's own white: its 99.5th percentile, so that the curve's shoulder fits what was recorded.
pub fn scene_white(x: &Img) -> f64 {
    let y: Vec<f64> = x.d.par_chunks_exact(3).with_min_len(1024).map(|p| luma(px(p))).collect();
    pct(y, 99.5).clamp(1.0, 64.0)
}

/// numpy.percentile.
pub fn pct(mut v: Vec<f64>, p: f64) -> f64 {
    let t = p / 100.0 * (v.len() - 1) as f64;
    let i = t as usize;
    let lo = *v.select_nth_unstable_by(i, f64::total_cmp).1;
    if t == i as f64 { return lo }
    lo + (t - i as f64) * (v[i + 1..].iter().copied().fold(f64::INFINITY, f64::min) - lo)
}

/// What a picture is made for. sRGB comes out display-coded, the other two linear with 1 = white.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Out { Srgb, P3, Hdr }

/// Brightest HDR light, in SDR whites (`assumption`: two stops, which today's phones and laptops can show).
const HEADROOM: f64 = 4.0;
/// Display light of a white surface; only what is brighter in the scene goes beyond SDR.
const SURFACE: f64 = 0.9;

/// Scene light to display-coded sRGB, in place.
pub fn display(x: &mut Img, d: &Display) { show(x, d, Out::Srgb) }

/// The brightest light of the HDR picture: never more than the scene had.
pub fn headroom(d: &Display) -> f64 { (d.peak_in * d.mid_out / 0.18).clamp(1.0, HEADROOM) }

pub fn show(x: &mut Img, d: &Display, out: Out) {
    let c = Curve2::new(d);
    let g = if out == Out::Srgb { &*SRGB } else { &*P3 };
    let top = if out == Out::Hdr { headroom(d) } else { 1.0 };
    let (from, range) = (SURFACE.qlog2(), (d.peak_in * d.mid_out / 0.18 / SURFACE).max(1.001).qlog2());
    x.d.par_chunks_exact_mut(3).with_min_len(256).for_each(|q| {
        let v = px(q);
        let y = luma(v).max(1e-9);
        let t = c.at(y);
        let glow = if top > 1.0 { (top - 1.0) * (((y.min(d.peak_in) * d.mid_out / 0.18).qlog2() - from) / range).clamp(0.0, 1.0).qpow(1.5) } else { 0.0 };
        let mut v = v.map(|v| v * (t + glow) / y);
        // brighter light needs less white to look bright
        let k = smooth(t, d.white_desat_start, 1.0) * if top > 1.0 { 0.6 } else { 1.0 };
        if k > 0.0 { let [l, a, b] = to_lab(v); v = from_lab([l, a * (1.0 - k), b * (1.0 - k)]) }
        if d.lift > 0.0 { v = v.map(|v| d.lift + (1.0 - d.lift) * v) }
        let v = cf_core::color::apply(&g.from, v).map(|v| v / top);
        let v = if d.ease > 0.0 { ease(g, v, d.ease) } else { fit(g, v) };
        q.copy_from_slice(&v.map(|v| if out == Out::Srgb { oetf(v) } else { v * top } as f32));
    });
}

pub fn render(x: &Img, p: &Params, near: Option<&Img>) -> Img {
    let mut o = linear(x, p, near);
    display(&mut o, &p.display);
    o
}

/// Display-coded 0..1 to 8 bits.
pub fn to8(x: &Img) -> Vec<u8> {
    x.d.par_iter().with_min_len(4096).map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// More dye: greys stay, colours deepen and gain colour, blue most and green least.
    #[test]
    fn dye() {
        for g in [0.01, 0.18, 0.9] { let v = to_lab([g; 3]); let (l, c) = deepen(v, 0.3); assert!((l - v[0]).abs() < 1e-6 && c < 1e-6) }
        let fall = |v: V3| { let a = to_lab(v); let (l, c) = deepen(a, 0.3); let d = 3.0 * (l / a[0]).qlog2(); println!("{v:?}: {d:.2} stops, chroma x{:.2}", c / a[1].qhypot(a[2])); assert!(c > a[1].qhypot(a[2])); d };
        let (r, g, b, skin) = (fall([0.4, 0.08, 0.05]), fall([0.08, 0.3, 0.06]), fall([0.04, 0.08, 0.4]), fall([0.5, 0.33, 0.24]));
        assert!(b < r && r < g && g < 0.05 && skin < 0.0 && skin > r);
    }
}
