//! Dust, hairs and scratches on the scan densities: found as small things that stand out of the film's grain, filled from around them.
//! Dust blocks light nearly equally in the three channels; dyes do not. Only pixels in the mask change. Thresholds are assumptions.
use cf_core::fast::Fast;
use crate::film::round;
use crate::tri::mean_img;
use cf_core::morph::{box_mean, box_total, dilate, erode, grow, Regions, Shape};
use cf_core::ops::{gaussian, gaussian_kernel, percentile, resize_area, Border};
use cf_core::Img;
use rayon::prelude::*;
use serde::Serialize;

const MIN_STEP: f32 = 0.05;
const MAX_AREA: f64 = 4e-4;
/// Shares of a speck's density step in the camera's R, G, B.
const DUST: [f64; 3] = [0.317, 0.314, 0.369];
const STRAIGHT: f64 = 0.04;
const LINE: f64 = 80.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pass {
    Dust,
    Hair,
    Scratch,
    /// Small faint specks on sky, walls and skin.
    Flat,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub specks: usize,
    pub flat_specks: usize,
    pub hairs: usize,
    pub scratches: usize,
    pub pixels_pct: f64,
}

fn grain(p: &Img) -> f64 {
    let b = gaussian(p, 2.0, Border::Reflect101);
    let step = (p.d.len() / 3_000_000).max(1) | 1;
    let d: Vec<f32> = p.d.iter().zip(&b.d).step_by(step).map(|(a, b)| a - b).collect();
    let m = percentile(&d, 50.0) as f32;
    1.4826 * percentile(&d.iter().map(|v| (v - m).abs()).collect::<Vec<_>>(), 50.0)
}

fn join(a: &Img, b: &Img, f: impl Fn(f32, f32) -> f32 + Sync) -> Img {
    Img { h: a.h, w: a.w, c: 1, d: a.d.par_iter().zip(&b.d).map(|(x, y)| f(*x, *y)).collect() }
}

/// Spread of a region along its long and short axis, and the covariance.
struct Axes { xx: f64, yy: f64, xy: f64, long: f64, short: f64 }

fn axes(r: &Regions, w: usize, mean: &[(f64, f64)], n: &[f64]) -> Vec<Axes> {
    let mut m = vec![[0f64; 3]; r.n];
    for (i, &l) in r.label.iter().enumerate().filter(|(_, l)| **l > 0) {
        let (y, x) = ((i / w) as f64 - mean[l as usize].1, (i % w) as f64 - mean[l as usize].0);
        let q = &mut m[l as usize];
        (q[0], q[1], q[2]) = (q[0] + x * x, q[1] + y * y, q[2] + x * y);
    }
    m.iter().zip(n).map(|(q, n)| {
        let [xx, yy, xy] = q.map(|v| v / n.max(1.0));
        let (t, d) = (xx + yy, xx * yy - xy * xy);
        let s = (t * t / 4.0 - d).max(0.0).sqrt();
        Axes { xx, yy, xy, long: t / 2.0 + s, short: (t / 2.0 - s).max(0.0) }
    }).collect()
}

fn find(d: &Img, scale: f64, passes: &[Pass]) -> (Vec<bool>, Report) {
    let (h, w) = (d.h, d.w);
    let r = ((7.0 * scale).round_ties_even() as usize).max(3);
    let (ker, big) = (Shape::round(r), Shape::round(3 * r));
    let p: [Img; 3] = std::array::from_fn(|c| d.plane(c));
    let sig: [f64; 3] = std::array::from_fn(|c| grain(&p[c]));
    let top = sig.iter().copied().fold(0.0, f64::max) as f32;
    let fold = |f: fn(f32, f32) -> f32| Img { h, w, c: 1, d: d.d.par_chunks_exact(3).map(|p| f(f(p[0], p[1]), p[2])).collect() };
    let (low, high) = (box_mean(&fold(f32::min), 15, Border::Reflect101), box_mean(&fold(f32::max), 15, Border::Reflect101));
    // not on film: holes and light past its edge, or the opaque holder
    let off: Vec<bool> = low.d.iter().zip(&high.d).map(|(a, b)| !(*a > -0.15 && *b < 3.0)).collect();
    let on_film: Vec<bool> = grow(&off, h, w, &Shape::rect(3 * r, 3 * r)).iter().map(|v| !v).collect();
    let mut mask = vec![false; h * w];
    let mut rep = Report::default();
    let dense = passes.iter().any(|p| *p != Pass::Scratch).then(|| std::array::from_fn::<Img, 3, _>(|c| join(&p[c], &dilate(&erode(&p[c], &ker), &ker), |a, b| a - b)));
    for &pass in passes {
        let clear;
        let s: &[Img; 3] = if pass == Pass::Scratch { clear = std::array::from_fn(|c| join(&erode(&dilate(&p[c], &ker), &ker), &p[c], |a, b| a - b)); &clear } else { dense.as_ref().unwrap() };
        // the busiest texture near a pixel: specks beside edges and detail are left alone
        let tex: [Img; 3] = std::array::from_fn(|c| {
            let base = join(&p[c], &s[c], |a, b| a - b);
            let g = |x: &Img| gaussian(x, 4.0 * scale, Border::Reflect101);
            dilate(&join(&g(&base.map(|v| v * v)), &g(&base), |q, m| (q - m * m).max(0.0).sqrt()), &big)
        });
        let t = sig.map(|s| match pass { Pass::Hair => 0.6 * (7.0 * s).max(MIN_STEP as f64), Pass::Flat => (4.0 * s).max(0.025), _ => (7.0 * s).max(MIN_STEP as f64) } as f32);
        let flat = |i: usize| tex[0].d[i].max(tex[1].d[i]).max(tex[2].d[i]) < 2.0 * top;
        let cand: Vec<bool> = (0..h * w).into_par_iter().map(|i| on_film[i] && (0..3).filter(|&c| s[c].d[i] > t[c] && s[c].d[i] > 4.0 * tex[c].d[i]).count() >= 2 && (pass != Pass::Flat || flat(i))).collect();
        let reg = Regions::new(&cand, h, w);
        if reg.n <= 1 { continue }
        let st = reg.stats(w);
        // the grain's own level around each place; grain grows with density
        let least = join(&join(&s[0], &s[1], f32::min), &s[2], f32::min);
        let mut lvl = box_mean(&least, 8 * r, Border::Reflect101);
        let half = 0.5 * percentile(&lvl.d, 50.0) as f32;
        lvl.d.par_iter_mut().for_each(|v| *v = v.max(half));
        let (mut peak, mut sums, mut ridge) = (vec![[f32::MIN; 3]; reg.n], vec![[0f64; 3]; reg.n], vec![f32::MIN; reg.n]);
        let mean = |i: usize| (s[0].d[i] + s[1].d[i] + s[2].d[i]) / 3.0;
        for (i, &l) in reg.label.iter().enumerate().filter(|(_, l)| **l > 0) {
            let (l, v) = (l as usize, [s[0].d[i], s[1].d[i], s[2].d[i]]);
            let k = ((v[0] + v[1] + v[2]).max(0.0) as f64).powi(2); // a speck's core counts most
            (0..3).for_each(|c| { peak[l][c] = peak[l][c].max(v[c]); sums[l][c] += k * v[c] as f64 });
            ridge[l] = ridge[l].max(mean(i));
        }
        let ax = axes(&reg, w, &st.iter().map(|r| (r.cx, r.cy)).collect::<Vec<_>>(), &st.iter().map(|r| r.area as f64).collect::<Vec<_>>());
        let at = |x: f64, y: f64| (y.round_ties_even().clamp(0.0, (h - 1) as f64) as usize) * w + x.round_ties_even().clamp(0.0, (w - 1) as f64) as usize;
        let mut ok: Vec<bool> = (0..reg.n).map(|l| {
            if l == 0 { return false }
            let (q, a) = (&st[l], &ax[l]);
            let here = at(q.cx, q.cy);
            let mut pk = peak[l];
            pk.sort_by(f32::total_cmp);
            let k = match pass { Pass::Flat => 5.0, Pass::Hair => 4.8, _ => 8.0 };
            if q.area < 3 || q.area as f64 > MAX_AREA * (h * w) as f64 || pk[1] < k * lvl.d[here] { return false }
            let straight = a.short / a.long.max(1e-9) < STRAIGHT && a.long > 9.0;
            let sum = sums[l].iter().sum::<f64>().max(1e-12);
            let share = sums[l].map(|v| v / sum);
            let away = (0..3).map(|c| (share[c] - DUST[c]).abs()).fold(0.0, f64::max);
            // a hair is bluer than a speck, but red stays close to green
            let hair = (share[0] - share[1]).abs() < 0.07 && share[2] >= share[0].max(share[1]) - 0.02;
            let len = (q.x1 - q.x0).max(q.y1 - q.y0) as f64;
            let thin = len * len / q.area as f64;
            match pass {
                Pass::Dust => away < 0.04 && !straight,
                Pass::Flat => (away < 0.08 || hair) && (!straight || len <= LINE * scale),
                Pass::Hair => (!straight || flat(here) && len <= LINE * scale) && len >= 24.0 * scale && thin >= 4.0 && hair,
                Pass::Scratch => len >= 40.0 * scale && thin >= 5.0,
            }
        }).collect();
        if matches!(pass, Pass::Flat | Pass::Hair) {
            // a straight piece whose ridge runs on past its ends is part of a line in the picture
            for l in 1..reg.n {
                let a = &ax[l];
                if !ok[l] || !(a.short / a.long.max(1e-9) < STRAIGHT && a.long > 9.0) || (a.xy == 0.0 && a.xx == a.yy) { continue }
                let v = if a.xy.abs() > 1e-9 { [a.xy, a.long - a.xx] } else if a.xx >= a.yy { [1.0, 0.0] } else { [0.0, 1.0] };
                let n = v[0].qhypot(v[1]).max(1e-9);
                let len = (12.0 * a.long).sqrt();
                let steps = (len + 1.0).ceil() as usize;
                for sign in [1.0, -1.0] {
                    let hit = (0..steps).filter(|&i| { let t = sign * (0.6 * len + i as f64) / n; mean(at(st[l].cx + t * v[0], st[l].cy + t * v[1])) > 0.3 * ridge[l] }).count();
                    if hit * 2 > steps { ok[l] = false; break }
                }
            }
        }
        if pass == Pass::Flat && ok.iter().any(|v| *v) {
            // dust is sparse; clusters are gravel or leaves
            let mut pts = Img::new(h, w, 1);
            (1..reg.n).filter(|&l| ok[l]).for_each(|l| pts.d[at(st[l].cx, st[l].cy)] = 1.0);
            let near = box_total(&pts, ((48.0 * scale) as usize).max(3), Border::Reflect101);
            (1..reg.n).for_each(|l| ok[l] &= near.d[at(st[l].cx, st[l].cy)].round() < 3.0);
        }
        let kept = ok.iter().filter(|v| **v).count();
        *match pass { Pass::Dust => &mut rep.specks, Pass::Hair => &mut rep.hairs, Pass::Scratch => &mut rep.scratches, Pass::Flat => &mut rep.flat_specks } = kept;
        // weaker pixels joined to a kept speck belong to it: a hair's tail, a soft rim
        let core: Vec<bool> = reg.label.par_iter().map(|&l| ok[l as usize]).collect();
        let reach = grow(&core, h, w, &big);
        let weak: Vec<bool> = (0..h * w).into_par_iter().map(|i| core[i] || on_film[i] && reach[i] && (0..3).filter(|&c| s[c].d[i] > 5.0 * lvl.d[i] && s[c].d[i] > MIN_STEP / 2.0).count() >= 2).collect();
        let grown = Regions::new(&weak, h, w);
        let mut hit = vec![false; grown.n];
        grown.label.iter().zip(&core).for_each(|(&l, &c)| if c { hit[l as usize] = true });
        if pass != Pass::Scratch {
            let g = grown.stats(w);
            let a = axes(&grown, w, &g.iter().map(|r| (r.cx, r.cy)).collect::<Vec<_>>(), &g.iter().map(|r| r.area as f64).collect::<Vec<_>>());
            hit.iter_mut().zip(&a).for_each(|(h, a)| *h &= !(a.short / a.long.max(1e-9) < STRAIGHT && (12.0 * a.long).sqrt() > LINE * scale));
        }
        mask.par_iter_mut().zip(&grown.label).for_each(|(m, &l)| *m |= hit[l as usize]);
    }
    (grow(&mask, h, w, &Shape::rect(2, 2)), rep)
}

/// Finds them on a half-size picture when the scan is large. Returns the mask at full size.
pub fn detect(d: &Img, passes: &[Pass]) -> (Vec<bool>, Report) {
    let (h, w) = (d.h, d.w);
    let (m, mut rep) = if h.max(w) < 2000 { find(d, 1.0, passes) } else {
        let (sh, sw) = (h / 2, w / 2);
        let (m, rep) = find(&resize_area(d, sh, sw), 0.5, passes);
        let m: Vec<bool> = (0..h * w).into_par_iter().map(|i| m[(i / w * sh / h) * sw + i % w * sw / w]).collect();
        (grow(&m, h, w, &Shape::rect(1, 1)), rep)
    };
    rep.pixels_pct = round(100.0 * m.iter().filter(|v| **v).count() as f64 / m.len() as f64, 4);
    (m, rep)
}

/// A fixed Gaussian number for a place.
fn speckle(i: u64) -> f32 {
    let mix = |mut z: u64| { z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb); z ^ (z >> 31) };
    let v = mix(i.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(0x9e3779b97f4a7c15));
    let (a, b) = (((v >> 32) as f32 + 1.0) / 4294967296.0, (v as u32) as f32 / 4294967296.0);
    (-2.0 * a.qln()).sqrt() * (std::f32::consts::TAU * b).cos()
}

/// Fills the masked pixels with the mean of the clean ones nearby and film grain of the picture's own strength.
pub fn repair(d: &mut Img, mask: &[bool]) {
    let at: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
    if at.is_empty() { return }
    let (h, w) = (d.h as isize, d.w as isize);
    let sig: [f32; 3] = std::array::from_fn(|c| grain(&d.plane(c)) as f32);
    let k = gaussian_kernel(0.8);
    let norm = k.iter().map(|v| v * v).sum::<f32>();
    let r = k.len() as isize / 2;
    let noise = |y: isize, x: isize, c: u64| {
        let mut s = 0.0;
        for j in -r..=r { for i in -r..=r { s += k[(j + r) as usize] * k[(i + r) as usize] * speckle((((y + j + r) * (w + 2 * r) + x + i + r) * 3) as u64 + c) } }
        s / norm
    };
    let wide: Vec<(isize, Vec<f32>)> = [2.0, 4.0, 8.0, 16.0, 32.0].iter().map(|&s| { let k = gaussian_kernel(s); (k.len() as isize / 2, k) }).collect();
    let fill: Vec<[f32; 3]> = at.par_iter().map(|&i| {
        let (y, x) = (i as isize / w, i as isize % w);
        let mut v = [0f32; 3];
        for (r, k) in &wide {
            let (mut s, mut n) = ([0f32; 3], 0f32);
            for yy in (y - r).max(0)..(y + r + 1).min(h) {
                let ky = k[(yy - y + r) as usize];
                for xx in (x - r).max(0)..(x + r + 1).min(w) {
                    let j = (yy * w + xx) as usize;
                    if mask[j] { continue }
                    let q = ky * k[(xx - x + r) as usize];
                    n += q;
                    (0..3).for_each(|c| s[c] += q * d.d[j * 3 + c]);
                }
            }
            if n > 0.0 { v = s.map(|v| v / n) }
            if n > 0.05 { break }
        }
        // grain is largely common to the three layers seen through broad camera channels
        let g: [f32; 3] = std::array::from_fn(|c| noise(y, x, c as u64));
        [v[0] + sig[0] * g[0], v[1] + sig[1] * (0.7 * g[0] + 0.497 * g[1]) / 0.8585, v[2] + sig[2] * (0.7 * g[0] + 0.497 * g[2]) / 0.8585]
    }).collect();
    at.iter().zip(&fill).for_each(|(&i, v)| d.d[i * 3..i * 3 + 3].copy_from_slice(v));
}

/// Puts back a share of the luminance texture that the noise reduction took from the scan.
pub fn give_back(d: &mut Img, noisy: &Img, share: f64) {
    let (a, b) = (mean_img(d), mean_img(noisy));
    d.d.par_chunks_exact_mut(3).zip(&a.d).zip(&b.d).for_each(|((p, a), b)| { let e = share as f32 * (b - a); if e.is_finite() { p.iter_mut().for_each(|v| *v += e) } });
}
