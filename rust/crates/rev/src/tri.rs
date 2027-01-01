//! Camera densities to one exposure per film layer, the meter, and the tone curve.
use cf_core::fast::Fast;
use crate::film::{round, Inverter};
use crate::roll::{Grey, Kind};
use cf_core::ops::{gaussian, percentile, resize_area, Border};
use cf_core::table::Lut3;
use cf_core::Img;
use rayon::prelude::*;
use serde::Serialize;

pub const MID: f64 = 0.18;
const CONTRAST: f64 = 1.05;
/// percent of the frame allowed to reach black, and the most light the black point may take (assumptions)
const BLACK_PCT: f64 = 0.5;
const BLACK_MAX: f64 = 0.04;
const PER_CHANNEL: f32 = 0.6;
const SHADOW_GREY: f32 = 0.015;
/// Luminance of linear Display P3.
pub const LUM: [f32; 3] = [0.2290, 0.6917, 0.0793];
pub const SEPARATION: f64 = 0.80;

#[inline]
pub fn lum(p: &[f32]) -> f32 {
    p[0] * LUM[0] + p[1] * LUM[1] + p[2] * LUM[2]
}

pub fn lum_img(x: &Img) -> Img {
    Img { h: x.h, w: x.w, c: 1, d: x.d.par_chunks_exact(3).map(lum).collect() }
}

pub fn mean_img(x: &Img) -> Img {
    Img { h: x.h, w: x.w, c: 1, d: x.d.par_chunks_exact(3).map(|p| (p[0] + p[1] + p[2]) / 3.0).collect() }
}

/// From a layer's density back to the green density of the grey that has it.
struct Back {
    n: Vec<f64>,
    below: f64,
    step: f64,
}

impl Back {
    fn new(mut n: Vec<f64>, step: f64) -> Back {
        for i in 1..n.len() { n[i] = n[i].max(n[i - 1]) }
        Back { below: 8.0 * step / n[8].max(1e-6), n, step }
    }

    #[inline]
    fn at(&self, x: f32) -> f32 {
        let (n, x) = (&self.n, x as f64);
        let last = n.len() - 1;
        (if x < 0.0 { x * self.below } else if x < n[0] { 0.0 } else if x >= n[last] { last as f64 * self.step } else {
            let j = n.partition_point(|&v| v <= x) - 1;
            (j as f64 + (x - n[j]) / (n[j + 1] - n[j])) * self.step
        }) as f32
    }
}

pub struct Tri {
    pub kind: Kind,
    /// Green contrast of the film.
    pub gamma: f64,
    pub noise_sigma: f64,
    lut: Lut3,
    amplification: f64,
    layers: [Back; 3],
    plain: [Back; 3],
}

fn backs(v: &[[f64; 3]], step: f64) -> [Back; 3] {
    std::array::from_fn(|c| Back::new(v.iter().map(|p| p[c]).collect(), step))
}

impl Tri {
    pub fn new(kind: Kind, inv: &Inverter, grey: &Grey, gamma: f64, noise_sigma: f64) -> Tri {
        let n = if kind.is_colour() { 1200 } else { 2000 };
        let step = 4.0 / (n - 1) as f64;
        let line = grey.curve(&(0..n).map(|i| i as f64 * step).collect::<Vec<_>>());
        let lut = inv.inverse();
        let seen: Vec<[f64; 3]> = line.iter().map(|p| lut.at(p.map(|v| v as f32)).map(|v| v as f64)).collect();
        Tri { kind, gamma, noise_sigma, amplification: inv.amplification(), layers: backs(&seen, step), plain: backs(&line, step), lut }
    }

    /// Per layer, the green density of the grey with the same dye: a grey pixel gives three equal values at every exposure. In colour
    /// the separation fades out where the film holds only grain.
    pub fn separate(&self, d: &Img, strength: f64) -> Img {
        let mut o = d.clone();
        if !self.kind.is_colour() {
            o.each_px(|p| (0..3).for_each(|c| p[c] = self.plain[c].at(p[c])));
            return o;
        }
        let noise = ((self.noise_sigma * self.amplification * 1.1).max(0.015) as f32).powi(2);
        let strength = strength.clamp(0.0, 1.0) as f32;
        o.each_px(|p| {
            let e = self.lut.at([p[0], p[1], p[2]]);
            let g = p[1].max(0.0).powi(2);
            let w = strength * (g / (g + noise));
            (0..3).for_each(|c| p[c] = w * self.layers[c].at(e[c]) + (1.0 - w) * self.plain[c].at(p[c]));
        });
        o
    }

    /// Separated densities to exposure, in place.
    pub fn expose(&self, mut e: Img) -> Img {
        let k = std::f32::consts::LN_10 / self.gamma as f32;
        e.d.par_iter_mut().for_each(|v| *v = (v.min(4.0) * k).qexp() - 1.0);
        e
    }
}

/// Exposure headroom, thinness and light leaks of a frame.
#[derive(Clone, Debug, Serialize)]
pub struct Quality {
    pub median_g: f64,
    pub p05_g: f64,
    pub p95_g: f64,
    pub headroom: f64,
    pub leak_score: f64,
    pub quality: f64,
    pub is_thin: bool,
    pub has_leak: bool,
    pub recoverable: bool,
}

pub fn quality(d: &Img) -> Quality {
    let g: Vec<f32> = d.d.chunks_exact(3).filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[1]).collect();
    if g.len() < 100 {
        return Quality { median_g: 0.0, p05_g: 0.0, p95_g: 0.0, headroom: 0.0, leak_score: 0.0, quality: 0.0, is_thin: true, has_leak: false, recoverable: false };
    }
    let [a, m, b] = [5.0, 50.0, 95.0].map(|p| percentile(&g, p));
    let room = b - a;
    let s = resize_area(&d.map(|v| if v.is_finite() { v } else { 0.0 }), ((120.0 * d.h as f64 / d.w as f64) as usize).max(1), 120);
    let leak = [0, 2].map(|c| {
        let t = gaussian(&Img { c: 1, d: s.d.chunks_exact(3).map(|p| p[c] - p[1]).collect(), ..s }, 8.0, Border::Reflect101);
        percentile(&t.d, 95.0) - percentile(&t.d, 5.0)
    });
    let leak = round(leak[0].max(leak[1]), 3);
    let has_leak = leak > 0.30 && m < 0.18;
    let q = ((m - 0.04) / 0.22).clamp(0.0, 1.0) * (0.4 + 0.6 * ((room - 0.12) / 0.40).clamp(0.0, 1.0)) * if has_leak { (-2.5 * (leak - 0.18).max(0.0)).qexp() } else { 1.0 };
    Quality { median_g: round(m, 4), p05_g: round(a, 4), p95_g: round(b, 4), headroom: round(room, 4), leak_score: leak, quality: round(q.clamp(0.0, 1.0), 3), is_thin: m < 0.14 || room < 0.28, has_leak, recoverable: room >= 0.12 && b >= 0.21 && m >= 0.05 }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Meter {
    pub ev: f64,
    pub black: f64,
    pub contrast: f64,
}

impl Default for Meter {
    fn default() -> Meter {
        Meter { ev: 1.0, black: 0.0, contrast: CONTRAST }
    }
}

/// The rows (or columns) left when a share 1/k is cut from both ends, as Python's [n//k:-n//k] does it.
pub(crate) fn inside(n: usize, k: usize) -> (usize, usize) {
    (n / k, n - n.div_ceil(k))
}

/// Exposure, black point and contrast. Misty scenes get some depth back; very dark ones are held down a little.
pub fn meter(h: &Img) -> Meter {
    let l = gaussian(&Img { h: h.h, w: h.w, c: 1, d: h.d.par_chunks_exact(3).map(|p| lum(&[p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)])).collect() }, 1.5, Border::Reflect101);
    let c = if h.h > 40 && h.w > 40 { let ((a, b), (x, y)) = (inside(h.h, 20), inside(h.w, 20)); l.crop(a, x, b - a, y - x) } else { l }.d;
    let lc: Vec<f32> = c.iter().map(|v| v.max(1e-3).qlog10()).collect();
    let med = percentile(&lc, 50.0);
    let md = cf_core::fast::wide::exp10(0.5 * med + 0.5 * lc.iter().map(|&v| v as f64).sum::<f64>() / lc.len() as f64);
    let hi = percentile(&c, 99.3).max(1e-4);
    let (p05, p95, bp) = (percentile(&c, 5.0), percentile(&c, 95.0), percentile(&c, BLACK_PCT));
    let mut m = Meter { ev: (MID / md.max(1e-4)).max(1.5 / hi).min(2.2 / hi), black: 0.0, contrast: CONTRAST };
    m.black = (bp * m.ev).min(BLACK_MAX);
    let range = (p95.max(1e-4) / p05.max(1e-4)).qlog10();
    let mist = ((0.78 - range) / 0.35).clamp(0.0, 1.0) * ((bp * m.ev - 0.025) / 0.08).clamp(0.0, 1.0);
    if mist > 0.0 {
        m.black = (1.0 - mist) * m.black + mist * m.black.max((bp * m.ev * 0.72).min(0.14));
        m.contrast += 0.14 * mist;
    }
    let dark = c.iter().filter(|&&v| (v as f64) < 0.05 * hi).count() as f64 / c.len() as f64;
    if dark > 0.85 && med < -1.4 {
        m.ev *= 1.0 - 0.12 * ((dark - 0.85) / 0.15).clamp(0.0, 1.0);
        m.black = (bp * m.ev).min(0.015);
    }
    m
}

/// Scene exposure to a print: an S curve, partly on luminance and partly on each colour.
pub fn render(h: &Img, m: &Meter) -> Img {
    let p = (m.contrast / (1.0 - MID)) as f32;
    let s = ((1.0 / MID - 1.0) * MID.qpow(m.contrast / (1.0 - MID))) as f32;
    let (ev, black) = (m.ev as f32, m.black as f32);
    let tone = |x: f32| { let t = x.max(0.0).qpow(p); t / (t + s) };
    let mut o = h.clone();
    o.each_px(|q| {
        let x: [f32; 3] = std::array::from_fn(|c| ((q[c] * ev - black) / (1.0 - black)).max(0.0));
        let y = lum(&x).max(1e-6);
        let yt = tone(y);
        let l = x.map(|v| v * (yt / y));
        let top = l[0].max(l[1]).max(l[2]);
        let a = if top > 1.0 { (1.0 - yt) / (top - yt).max(1e-6) } else { 1.0 };
        let v: [f32; 3] = std::array::from_fn(|c| PER_CHANNEL * tone(x[c]) + (1.0 - PER_CHANNEL) * (yt + a * (l[c] - yt)));
        let y = lum(&v);
        let k = y / (y + SHADOW_GREY * 0.5);
        (0..3).for_each(|c| q[c] = (y + k * (v[c] - y)).clamp(0.0, 1.0));
    });
    o
}
