//! Correlated grain fields and their exact 48 um aperture calibration (grain_field.py of ColorForge 2.0).
use crate::fast::Fast;
use crate::ops::{gaussian_kernel, sep_filter, Border};
use crate::{rng::Rng, Img};
use rayon::prelude::*;
use std::f64::consts::PI;

pub const APERTURE_UM: f64 = 48.0;
pub const CLUMP_UM: f64 = 15.0;
pub const CLUMP_WEIGHT: f64 = 0.5;
pub const CLUMP_CORR: f64 = 0.8;

fn kernel(sig_px: f64) -> Vec<f32> {
    if sig_px >= 0.30 {
        gaussian_kernel(sig_px)
    } else if sig_px >= 0.08 {
        let w = (-0.5 / (sig_px * sig_px)).qexp() as f32;
        let s = w + 1.0 + w;
        vec![w / s, 1.0 / s, w / s]
    } else {
        vec![1.0]
    }
}

pub fn std_dev(v: impl Iterator<Item = f32> + Clone) -> f64 {
    let (n, s) = v.clone().fold((0usize, 0f64), |(n, s), x| (n + 1, s + x as f64));
    let m = s / n as f64;
    (v.map(|x| (x as f64 - m).powi(2)).sum::<f64>() / n as f64).sqrt()
}

pub fn noise(h: usize, w: usize, rng: &mut Rng) -> Img {
    Img { h, w, c: 1, d: rng.normals(h * w) }
}

/// Zero-mean unit-variance correlated noise at any pixel pitch.
pub fn cloud_field(h: usize, w: usize, sig_px: f64, rng: &mut Rng) -> Img {
    let n = noise(h, w, rng);
    let k = kernel(sig_px);
    let mut n = if k.len() > 1 { sep_filter(&n, &k, Border::Reflect) } else { n };
    let step = if h >= 128 && w >= 128 { 4 } else { 1 };
    let sub: Vec<f32> = (0..h).step_by(step).flat_map(|y| n.row(y).iter().step_by(step).copied()).collect();
    let s = std_dev(sub.iter().copied()) as f32;
    if s > 1e-6 {
        n.d.par_iter_mut().for_each(|v| *v /= s);
    }
    n
}

/// Bessel function of the first kind, order 0 or 1, by its integral (the trapezoid rule converges exponentially here).
pub fn bessel(order: i32, x: f64) -> f64 {
    let n = 32 + (x.abs() * 1.5) as usize;
    (0..n).map(|i| { let t = PI * (i as f64 + 0.5) / n as f64; (order as f64 * t - x * t.sin()).cos() }).sum::<f64>() / n as f64
}

/// Variance of a unit-variance cloud field read through a circular aperture (discrete Parseval sum).
pub fn aperture_variance(cloud_um: f64, um_per_px: f64, aperture_um: f64) -> f64 {
    let s = cloud_um / um_per_px;
    let n = if s < 6.0 { 128 } else { 1usize << (s * 24.0).qlog2().ceil() as u32 };
    let k = kernel(s);
    let r = k.len() as isize / 2;
    let e: f64 = k.iter().map(|&v| (v as f64).powi(2)).sum();
    // the kernel is separable, so its power spectrum is too
    let h2: Vec<f64> = (0..n).map(|f| {
        let t: f64 = k.iter().enumerate().map(|(i, &v)| v as f64 * (2.0 * PI * f as f64 * (i as isize - r) as f64 / n as f64).cos()).sum();
        t * t / e
    }).collect();
    let freq = |i: usize| if i < n / 2 { i as f64 } else { i as f64 - n as f64 } / (n as f64 * um_per_px);
    (0..n).into_par_iter().map(|y| {
        (0..=n / 2).map(|x| {
            let fx = x as f64 / (n as f64 * um_per_px);
            let a = PI * aperture_um * freq(y).qhypot(fx);
            let m = if a > 1e-6 { 2.0 * bessel(1, a) / a } else { 1.0 };
            h2[y] * h2[x] * m * m * if x == 0 || x == n / 2 { 1.0 } else { 2.0 }
        }).sum::<f64>()
    }).sum::<f64>() / (n * n) as f64
}
