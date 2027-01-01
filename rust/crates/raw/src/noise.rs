//! Noise of a photo from its own mosaic: variance = a x + b on the green sites.
use cf_core::fast::Fast;
use cf_core::ops::{percentile, sep_filter, Border};
use cf_core::Img;
use rayon::prelude::*;

const B: usize = 8;
/// chi2.ppf(0.05, 63) / 63: the 5th percentile of the sample variance of pure noise in an 8 x 8 patch
const EXPECTED: f64 = 0.7260536006611165;

#[derive(Clone, Copy, Debug)]
pub struct Noise {
    pub a: f64,
    pub b: f64,
    pub points: usize,
}

fn blocks(f: impl Fn(usize) -> f32 + Sync, h: usize, w: usize) -> Vec<f32> {
    let idx = |p: usize, n: usize| if p < n { p } else { 2 * n - 2 - p };
    (0..(h + B / 2 - 1) / B).into_par_iter().flat_map_iter(|k| (0..(w + B / 2 - 1) / B).map(move |i| (k * B, i * B))).map(|(y, x)| {
        let mut s = 0f64;
        for j in 0..B { for i in 0..B { s += f(idx(y + j, h) * w + idx(x + i, w)) as f64 } }
        (s / (B * B) as f64) as f32
    }).collect()
}

/// Neighbouring greens see the same scene with independent noise, and the quietest patches at each level leave out texture.
pub fn estimate(cfa: &Img, pattern: [u8; 4]) -> Option<Noise> {
    let g: Vec<usize> = (0..4).filter(|&i| pattern[i] == 1).collect();
    if g.len() != 2 {
        return None;
    }
    let (h, w) = (cfa.h / 2, cfa.w / 2);
    if h < 64 || w < 64 {
        return None;
    }
    let sub = |i: usize| -> Vec<f32> { (0..h * w).into_par_iter().map(|k| cfa.at(k / w * 2 + i / 2, k % w * 2 + i % 2, 0)).collect() };
    let (g1, g2) = (sub(g[0]), sub(g[1]));
    let mut d = Img { h, w, c: 1, d: g1.par_iter().zip(&g2).map(|(a, b)| a - b).collect() };
    let low = sep_filter(&d, &[1.0 / 17.0; 17], Border::Reflect101);
    d.d.par_iter_mut().zip(&low.d).for_each(|(a, b)| *a -= b);
    let m = blocks(|i| 0.5 * (g1[i] + g2[i]), h, w);
    let (dm, dd) = (blocks(|i| d.d[i], h, w), blocks(|i| d.d[i] * d.d[i], h, w));
    let n = (B * B) as f32;
    let v: Vec<f32> = dd.iter().zip(&dm).map(|(a, b)| (a - b * b) * n / (n - 1.0)).collect();
    let (lo, hi) = (percentile(&m, 1.0).max(1e-4), percentile(&m, 99.0).max(2e-3));
    let edge = |i: usize| lo * (hi / lo).qpow(i as f64 / 17.0);
    let (mut xs, mut ys) = (vec![], vec![]);
    for i in 0..17 {
        let (a, b) = (edge(i) as f32, edge(i + 1) as f32);
        let s: Vec<usize> = (0..m.len()).filter(|&k| m[k] >= a && m[k] < b && m[k] < 0.9).collect();
        if s.len() >= 40 {
            xs.push(percentile(&s.iter().map(|&k| m[k]).collect::<Vec<_>>(), 50.0));
            ys.push(percentile(&s.iter().map(|&k| v[k]).collect::<Vec<_>>(), 5.0) / 2.0 / EXPECTED);
        }
    }
    if xs.len() < 4 {
        return None;
    }
    // weighted straight line, weights 1 / y as in numpy.polyfit
    let (mut s, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (x, y) in xs.iter().zip(&ys) {
        let w = (1.0 / y.max(1e-12)).powi(2);
        s += w;
        sx += w * x;
        sy += w * y;
        sxx += w * x * x;
        sxy += w * x * y;
    }
    let a = (s * sxy - sx * sy) / (s * sxx - sx * sx);
    Some(Noise { a: a.max(1e-7), b: ((sy - a * sx) / s).max(1e-9), points: xs.len() })
}
