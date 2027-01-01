//! Negative to print: the enlarger's light, lens glare, timing, grading and the paper's own curves and dyes.
use crate::film::{Film, Printer, WAVES};
use cf_core::color::{apply, V3};
use cf_core::ops::{broad_gaussian, interp, percentile};
use cf_core::table::Lut3;
use cf_core::Img;
use rayon::prelude::*;
use serde_json::Value;

const STOP: f64 = std::f64::consts::LOG10_2;
pub const GLARE: f32 = 0.015;
const GLARE_RADIUS: f64 = 0.08;
const NA: usize = 24;
const NB: usize = 48;

/// Grading, where a printer grades: on the paper's log exposure, before its curve. Sliders run -100 to 100, brightness in stops.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Grade {
    pub brightness: f64,
    pub temp: f64,
    pub tint: f64,
    pub contrast: f64,
    /// highlights, midtones, shadows
    pub zones: [f64; 3],
    pub saturation: f64,
    /// hue in degrees and amount, for the same zones
    pub wheels: [(f64, f64); 3],
}

const ZONE_AT: [f64; 3] = [-0.55, 0.0, 0.55];

impl Grade {
    pub fn read(v: &Value) -> Grade {
        let n = |k: &str| v[k].as_f64().filter(|x| x.is_finite()).unwrap_or(0.0);
        Grade { brightness: n("brightness"), temp: n("temp"), tint: n("tint"), contrast: n("contrast"), zones: [n("highlights"), n("midtones"), n("shadows")], saturation: n("saturation"), wheels: [(n("hl_hue"), n("hl_amt")), (n("mid_hue"), n("mid_amt")), (n("sh_hue"), n("sh_amt"))] }
    }

    fn apply(&self, mut h: V3, aim: V3) -> V3 {
        let x = (0..3).map(|k| h[k] - aim[k]).sum::<f64>() / 3.0;
        let w = ZONE_AT.map(|c| (-0.5 * ((x - c) / 0.30).powi(2)).exp());
        h[0] -= 0.15 * self.temp / 100.0;
        h[2] += 0.15 * self.temp / 100.0;
        h[1] += 0.15 * self.tint / 100.0;
        for (w, (hue, amount)) in w.iter().zip(self.wheels) {
            (0..3).for_each(|k| h[k] -= w * 0.12 * amount / 100.0 * (hue - 120.0 * k as f64).to_radians().cos());
        }
        let m = h.iter().sum::<f64>() / 3.0;
        h = h.map(|v| m + (v - m) * (1.0 + self.saturation / 100.0));
        let less = (0..3).map(|z| w[z] * 0.25 * self.zones[z] / 100.0).sum::<f64>() + self.brightness * STOP;
        std::array::from_fn(|k| aim[k] + (h[k] - aim[k]) * (1.0 + 0.5 * self.contrast / 100.0) - less)
    }
}

/// Paper exposure from dye amounts.
pub fn exposure(film: &Film, pr: &Printer, dye: V3) -> V3 {
    let mut s = [0f64; 3];
    for l in 0..WAVES { let t = film.through(dye, l); (0..3).for_each(|k| s[k] += t * pr.light[l][k]) }
    s
}

/// Linear Display P3 of the print from log paper exposure.
pub fn paper(pr: &Printer, h: V3, g: &Grade) -> V3 {
    let b = apply(&pr.mix, h);
    let m = b.iter().sum::<f64>() / 3.0;
    let to = if pr.knee > 0.0 && m.abs() > 0.18 { (0.18 + pr.knee * ((m.abs() - 0.18) / (pr.knee * 1.35)).tanh()).copysign(m) } else { m };
    let c = apply(&pr.calib, b.map(|v| v - m + to));
    let h = g.apply(std::array::from_fn(|k| pr.aim[k] + c[k] + pr.shift[k]), pr.aim);
    let d: V3 = std::array::from_fn(|k| interp(h[k], &pr.loge, &pr.curves[k]));
    let mut s = [0f64; 3];
    for l in 0..WAVES { let t = pr.reflect(d, l); (0..3).for_each(|k| s[k] += t * pr.view[l][k]) }
    s
}

fn cube(n: usize, lo: V3, hi: V3, f: impl Fn(V3) -> V3 + Sync) -> Vec<[f32; 3]> {
    let at = |k: usize, i: usize| lo[k] + (hi[k] - lo[k]) * i as f64 / (n - 1) as f64;
    (0..n * n * n).into_par_iter().map(|i| f([at(0, i / (n * n)), at(1, i / n % n), at(2, i % n)]).map(|v| v as f32)).collect()
}

/// Dye amounts to log paper exposure, sampled over the picture's own range.
pub struct ToPaper {
    lo: [f32; 3],
    k: [f32; 3],
    lut: Lut3,
}

impl ToPaper {
    pub fn new(film: &Film, pr: &Printer, dye: &Img) -> ToPaper {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        dye.d.chunks_exact(3).for_each(|p| (0..3).for_each(|k| { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]) }));
        let (a, b) = (lo.map(|v| v as f64 - 0.05), hi.map(|v| v as f64 + 0.05));
        let v = cube(NA, a, b, |d| exposure(film, pr, d).map(|v| v.max(1e-12).log10()));
        ToPaper { lo: a.map(|v| v as f32), k: std::array::from_fn(|k| ((NA - 1) as f64 / (b[k] - a[k])) as f32), lut: Lut3 { lo: 0.0, hi: 1.0, n: NA, v } }
    }

    pub fn apply(&self, dye: &Img) -> Img {
        let mut o = dye.clone();
        o.each_px(|p| { let q = self.lut.at_grid(std::array::from_fn(|k| ((p[k] - self.lo[k]) * self.k[k]).clamp(0.0, (NA - 1) as f32))); p.copy_from_slice(&q) });
        o
    }
}

/// The veil of light the enlarger lens and paper spread over the whole picture, linear.
pub fn veil(log_h: &Img) -> Img {
    let lin = log_h.map(|v| 10f32.powf(v));
    broad_gaussian(&lin, log_h.h.max(log_h.w) as f64 * GLARE_RADIUS)
}

pub fn add_veil(log_h: &mut Img, veil: &Img) {
    log_h.d.par_iter_mut().zip(&veil.d).for_each(|(v, b)| *v = ((1.0 - GLARE) * 10f32.powf(*v) + GLARE * b).max(1e-12).log10());
}

/// Print exposure in stops and the three printer lights (0.025 log a point), as shifts of log exposure.
pub fn offsets(a: &Value) -> V3 {
    let n = |k: &str| a[k].as_f64().filter(|v| v.is_finite()).unwrap_or(0.0);
    ["red", "green", "blue"].map(|k| n("print_ev") * STOP + 0.025 * n(k))
}

/// Log paper exposure to the print, sampled over the range of the preview.
pub fn to_print(pr: &Printer, g: &Grade, small: &Img, off: V3) -> Lut3 {
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for k in 0..3 {
        let p = small.plane(k);
        lo = lo.min(percentile(&p.d, 0.01) + off[k]);
        hi = hi.max(percentile(&p.d, 99.99) + off[k]);
    }
    let (lo, hi) = (lo - 0.4, hi + 0.4);
    Lut3 { lo: lo as f32, hi: hi as f32, n: NB, v: cube(NB, [lo; 3], [hi; 3], |h| paper(pr, h, g)) }
}

pub fn print(log_h: &Img, lut: &Lut3, off: V3) -> Img {
    let off = off.map(|v| v as f32);
    let mut o = log_h.clone();
    o.each_px(|p| p.copy_from_slice(&lut.at([p[0] + off[0], p[1] + off[1], p[2] + off[2]]).map(|v| v.clamp(0.0, 1.0))));
    o
}
