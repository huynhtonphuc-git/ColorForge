//! Metering, and the scene's exposure of each film layer.
use crate::stock::{inverse, Stock};
use cf_core::{color::{apply32, to32, LUMA_2020}, ops::percentile, Img};

fn luma(p: &[f32]) -> f32 {
    p[0] * LUMA_2020[0] + p[1] * LUMA_2020[1] + p[2] * LUMA_2020[2]
}

fn sample(img: &Img, y: std::ops::Range<usize>, x: std::ops::Range<usize>, step: usize) -> Vec<f32> {
    let mut o = vec![];
    for y in y.step_by(step) {
        let r = img.row(y);
        o.extend(x.clone().step_by(step).map(|x| luma(&r[x * 3..])).filter(|&v| v > 1e-5));
    }
    o
}

fn mean_log(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64).ln()).sum::<f64>() / v.len() as f64
}

/// Exposure in EV, and what limited it.
pub struct Metered {
    pub ev: f64,
    pub key: Option<f64>,
    pub highlight: Option<f64>,
}

/// Average metering with the highlights protected, as a slide photographer would.
pub fn auto_exposure(img: &Img, st: &Stock) -> Metered {
    let y = sample(img, 0..img.h, 0..img.w, 8);
    if y.is_empty() {
        return Metered { ev: 0.0, key: None, highlight: None };
    }
    let key = (0.18 / mean_log(&y).exp()).log2() - 0.5;
    let lh = inverse(st.density[1].last().unwrap() + 0.03, &st.loge, &st.density[1]);
    let hi = (0.18 * 10f64.powf(lh - st.grey()) / percentile(&y, 98.0)).log2();
    Metered { ev: key.min(hi).max(key - 0.75).clamp(-6.0, 6.0), key: Some(key), highlight: Some(hi) }
}

/// A slide camera's centre-weighted meter, without highlight protection (Real Film Texture).
pub fn slide_meter(img: &Img) -> Metered {
    let (h, w) = (img.h, img.w);
    let (c, o) = (sample(img, h / 6..h - h / 6, w / 6..w - w / 6, 8), sample(img, 0..h, 0..w, 12));
    let ev = if c.is_empty() || o.is_empty() { -0.10 } else { ((0.18 / (0.65 * mean_log(&c) + 0.35 * mean_log(&o)).exp()).log2() - 0.10).clamp(-5.0, 5.0) };
    Metered { ev, key: None, highlight: None }
}

/// Scene BT.2020 to log10 exposure per layer, with the spectral correction fitted to natural reflectances.
pub fn spectral(img: &Img, st: &Stock, ev: f64) -> Img {
    const N: usize = 49;
    let off = (st.grey() + ev * 2f64.log10()) as f32;
    let mut o = img.clone();
    o.each_px(|p| {
        let v = [p[0], p[1], p[2]];
        let s = v[0].max(0.0) + v[1].max(0.0) + v[2].max(0.0);
        let u = |x: f32| (if s > 1e-6 { x.max(0.0) / s } else { 1.0 / 3.0 } * (N - 1) as f32).clamp(0.0, N as f32 - 1.0001);
        let (fx, fy) = (u(v[0]), u(v[1]));
        let (ix, iy) = ((fx as usize).min(N - 2), (fy as usize).min(N - 2));
        let (tx, ty) = (fx - ix as f32, fy - iy as f32);
        let q = &st.log_phi[ix * N + iy..];
        let e = apply32(&st.m32, v);
        for c in 0..3 {
            let d = (1.0 - tx) * (1.0 - ty) * q[0][c] + tx * (1.0 - ty) * q[N][c] + (1.0 - tx) * ty * q[1][c] + tx * ty * q[N + 1][c];
            p[c] = (e[c].max(1e-6) / 0.18).log10() + d + off;
        }
    });
    o
}

/// The same through the plain 3x3 matrix, which the graded cards were fitted with.
pub fn matrix(img: &Img, st: &Stock, ev: f64) -> Img {
    let (m, g, off) = (to32(&st.m), 2f64.powf(ev) as f32, st.grey() as f32);
    let mut o = img.clone();
    o.each_px(|p| p.copy_from_slice(&apply32(&m, [p[0] * g, p[1] * g, p[2] * g]).map(|e| (e.max(1e-6) / 0.18).log10() + off)));
    o
}
