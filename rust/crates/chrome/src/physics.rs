//! Emulsion optics, then development: light spreads in the emulsion, the baked development simulation follows,
//! and Real Film Texture adds the lateral dye bleed.
use cf_core::fast::Fast;
use crate::stock::{inverse, Stock};
use cf_core::{fft::Plan, grain::bessel, ops::*, Img};
use rayon::prelude::*;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Params {
    pub k_um: [f64; 3],
    /// share of red light scattered into the halation ring
    pub halation: f64,
    pub ring_um: f64,
    /// adjacency; used for the film's resolution and for the edge strength
    pub a: f64,
    pub bleed_um: [f64; 3],
    pub colour: f64,
    pub edges: f64,
}

pub const S_DEV: f64 = 11.2;
pub const S_BR: f64 = 48.2;
pub const W_DEV: f64 = 0.68;
const RING_SIGMA: f64 = 42.0;

/// The card's fitted emulsion values (E-6 cards), from film_physics.json.
#[derive(Clone, Copy, Debug)]
pub struct Emulsion {
    pub a: f64,
    pub k_um: [f64; 3],
    pub interimage: f64,
}

pub fn params(st: &Stock, card: Option<Emulsion>, texture: bool, interimage: f64, micro: f64, camera_sharp: bool) -> Params {
    let base = [7.54 * 1.15, 7.54, 7.54 * 0.85];
    let (mut k_um, a, plain, default);
    if st.k14 {
        let speed = if st.name.contains("25") { 25 } else if st.name.contains("200") { 200 } else { 64 };
        k_um = if speed == 25 { base.map(|k| k * 1.037) } else { base };
        plain = if speed == 25 { 0.95 } else { 0.52 };
        a = if !texture { plain } else if speed == 25 { 1.040 } else { 0.580 };
        default = 0.6;
    } else {
        let c = card.unwrap_or(Emulsion { a: 0.72, k_um: [6.80, 5.95, 5.10], interimage: 1.0 });
        let (k, g) = if texture { (1.06, 0.92) } else { (1.0, 1.0) };
        k_um = c.k_um.map(|v| v * k);
        plain = c.a;
        a = c.a * g;
        default = c.interimage;
    }
    if camera_sharp {
        k_um = [0.0; 3];
    }
    let bleed_um = if !texture { [0.0; 3] } else if st.k14 { [2.4, 2.0, 1.6] } else { [3.8, 3.2, 2.6] };
    Params { k_um, halation: if st.k14 { 0.004 } else { 0.018 }, ring_um: if st.k14 { 244.4 } else { 230.0 }, a, bleed_um, colour: interimage / default, edges: micro * if plain != 0.0 { a / plain } else { 1.0 } }
}

/// Pixels along the frame's long side that the film resolves (twice the 10 % MTF frequency over 36 mm), and that frequency.
pub fn film_resolution(st: &Stock, p: &Params) -> (usize, f64) {
    let lh = inverse(1.0, &st.loge, &st.density[1]);
    let amax = st.amounts[1].iter().copied().fold(f64::MIN, f64::max);
    let s_ref = 1.0 - st.amount(lh, 1) / amax;
    let beta = p.a / s_ref.max(1e-3);
    let g = |s: f64, f2: f64| (-2.0 * PI * PI * s * s * f2).qexp();
    let mtf = |f: f64| {
        let f2 = (f / 1000.0).powi(2);
        let b = W_DEV * g(S_DEV, f2) + (1.0 - W_DEV) * g(S_BR, f2);
        (1.0 + beta * s_ref * (1.0 - b)) * g(p.bleed_um[1], f2) / (1.0 + (2.0 * PI * p.k_um[1]).powi(2) * f2)
    };
    let f10 = (0..3951).map(|i| 5.0 + i as f64 * 0.1).find(|&f| mtf(f) < 0.10).unwrap_or(400.0);
    ((2.0 * f10 * 36.0).round_ties_even() as usize, f10)
}

/// Transfer of the halation ring (total internal reflection in the film base) plus near scatter, tabulated over frequency.
fn ring_transfer(fmax: f64, r0: f64) -> (f64, Vec<f64>) {
    const N: usize = 256;
    let (rmax, top) = (r0 + 4.0 * RING_SIGMA, fmax * 1.01);
    let dr = rmax / (N - 1) as f64;
    let w: Vec<(f64, f64)> = (0..N).map(|i| {
        let r = i as f64 * dr;
        (r, ((-0.5 * ((r - r0) / RING_SIGMA).powi(2)).qexp() + 0.25 * (-0.5 * (r / (0.35 * r0)).powi(2)).qexp()) * (r + 0.5 * dr))
    }).collect();
    let s: f64 = w.iter().map(|v| v.1).sum();
    let step = top / (N - 1) as f64;
    let h = (0..N).into_par_iter().map(|i| if i == 0 { 1.0 } else { w.iter().map(|(r, v)| v / s * bessel(0, 2.0 * PI * i as f64 * step * r)).sum() }).collect();
    (step, h)
}

/// Developed-silver share per layer: 1 = clear film, 0 = full dye.
fn share(st: &Stock, lh: &Img) -> Img {
    let n = st.loge.len();
    let (x0, step) = (st.loge[0], (st.loge[n - 1] - st.loge[0]) / (n - 1) as f64);
    let r: [(f64, f64); 3] = std::array::from_fn(|c| (st.amounts[c].iter().copied().fold(f64::MAX, f64::min), st.amounts[c].iter().copied().fold(f64::MIN, f64::max)));
    lh.map3(|p| {
        std::array::from_fn(|c| {
            let a = &st.amounts[c];
            let t = ((p[c] as f64 - x0) / step).clamp(0.0, (n - 1) as f64);
            let i = (t as usize).min(n - 2);
            let v = a[i] + (t - i as f64) * (a[i + 1] - a[i]);
            (1.0 - (v - r[c].0) / (r[c].1 - r[c].0)) as f32
        })
    })
}

/// Gaussian blur; wide ones run on a reduced image.
fn blur(s: &Img, sigma: f64) -> Img {
    let r = ((sigma / 4.0).floor() as usize).max(1);
    if r > 1 && s.h.min(s.w) > 8 * r {
        let q = resize_area(s, s.h.div_ceil(r), s.w.div_ceil(r));
        let g = gaussian(&q, (sigma * sigma - (r * r) as f64 / 6.0).max(1e-3).sqrt() / r as f64, Border::Reflect);
        return resize_linear(&g, s.h, s.w);
    }
    if sigma > 0.2 { gaussian(s, sigma, Border::Reflect) } else { s.clone() }
}

/// Development: log exposures after the optics, to the exposures at which the sheet's film shows the developed dyes.
fn develop(st: &Stock, lh: Img, pitch: f64, colour: f32, edges: f32) -> Img {
    let (t, d) = (&st.dev.table, &st.dev);
    let (x0, k, n) = (t.lo as f64, (t.n - 1) as f64 / (t.hi as f64 - t.lo as f64), t.n);
    let step = |mut p: [f32; 3]| {
        // tetrahedral, so equal exposures read only grey nodes
        let mut i = [0usize; 3];
        let mut f = [0f64; 3];
        for c in 0..3 {
            let v = ((p[c] as f64 - x0) * k).clamp(0.0, (n - 1) as f64);
            i[c] = (v as usize).min(n - 2);
            f[c] = v - i[c] as f64;
        }
        let (mut a, mut b, mut c) = (0, 1, 2);
        if f[a] < f[b] { std::mem::swap(&mut a, &mut b) }
        if f[b] < f[c] { std::mem::swap(&mut b, &mut c) }
        if f[a] < f[b] { std::mem::swap(&mut a, &mut b) }
        let w = [1.0 - f[a], f[a] - f[b], f[b] - f[c], f[c]];
        let mut s = [0f64; 3];
        for (j, w) in w.iter().enumerate() {
            if j > 0 { i[[a, b, c][j - 1]] += 1 }
            let q = &t.v[(i[0] * n + i[1]) * n + i[2]];
            for e in 0..3 { s[e] += w * q[e] as f64 }
        }
        for e in 0..3 { p[e] += colour * s[e] as f32 }
        p
    };
    if edges == 0.0 { return lh.change3(step) }
    let s = share(st, &lh);
    let mut out = lh.change3(step);
    {
        for (j, v) in d.sigmas_um.iter().enumerate() {
            let b = blur(&s, v / pitch);
            let w: Vec<f32> = d.weights[j * 27..(j + 1) * 27].iter().map(|v| v * edges).collect();
            let row = s.stride();
            out.d.par_chunks_mut(row).zip(s.d.par_chunks(row)).zip(b.d.par_chunks(row)).for_each(|((o, s), b)| {
                for ((o, s), b) in o.chunks_exact_mut(3).zip(s.chunks_exact(3)).zip(b.chunks_exact(3)) {
                    for r in 0..3 {
                        for k in 0..3 {
                            o[r] += (s[k] - b[k]) * (w[k * 9 + r] + s[r] * (w[k * 9 + 3 + r] + s[r] * w[k * 9 + 6 + r]));
                        }
                    }
                }
            });
        }
    }
    out
}

pub fn apply(st: &Stock, mut lh: Img, p: &Params, pitch: f64) -> Img {
    let (h, w) = (lh.h, lh.w);
    let pad = ((S_BR * 2.5).max(p.ring_um + 2.0 * RING_SIGMA) / pitch).min(h.max(w) as f64 * 0.25).ceil() as usize;
    let plan = Plan::new(h, w, pad, pitch);
    let fmax = plan.freq.par_iter().copied().reduce(|| 0.0, f32::max);
    let (step, ring) = ring_transfer(fmax as f64, p.ring_um);
    for c in 0..3 {
        let hal = if c == 0 { p.halation } else { 0.0 };
        if p.k_um[c] <= 0.0 && hal <= 0.0 {
            continue;
        }
        let k2 = ((2.0 * PI * p.k_um[c]).powi(2)) as f32;
        let t = plan.transfer(|f| {
            let t = 1.0 / (1.0 + k2 * f * f);
            if hal <= 0.0 { return t }
            let u = f as f64 / step;
            let i = (u as usize).min(ring.len() - 2);
            (1.0 - hal as f32) * t + hal as f32 * (ring[i] + (u - i as f64) * (ring[i + 1] - ring[i])) as f32
        });
        let e = lh.plane(c).change(|v| (v * std::f32::consts::LN_10).qexp());
        lh.set_plane(c, &plan.filter(&e, &t).change(|v| v.max(1e-8).qlog10()));
    }
    let mut out = develop(st, lh, pitch, p.colour as f32, p.edges as f32);
    for c in 0..3 {
        if p.bleed_um[c] > 0.0 {
            let (cv, amax) = (&st.curves, st.curves.amax[c]);
            let k = (-2.0 * PI * PI * p.bleed_um[c] * p.bleed_um[c]) as f32;
            let a = out.plane(c).change(|v| cv.fwd[c].at(v));
            let b = plan.filter(&a, &plan.transfer(|f| (k * f * f).qexp()));
            out.set_plane(c, &b.change(|v| cv.inv[c].at(v.clamp(0.0, amax))));
        }
    }
    out
}
