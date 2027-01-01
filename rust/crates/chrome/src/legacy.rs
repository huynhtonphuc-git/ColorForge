//! The physics the graded cards (Legacy, Digital) were fitted with: interimage, Nelson adjacency and one-scale grain.
use cf_core::fast::Fast;
use crate::physics::{S_BR, S_DEV, W_DEV};
use crate::stock::{inverse, Stock};
use cf_core::{fft::Plan, grain::{noise, std_dev, APERTURE_UM}, ops::*, rng::Rng, Img};
use rayon::prelude::*;
use std::f64::consts::PI;

const HALATION_UM: f64 = 150.0;

pub fn interimage(st: &Stock, lh: &Img, strength: f64, pitch: f64) -> Img {
    let cv = &st.curves;
    let target = [0.30, 0.35, 0.30];
    let silver = |x: f64, k: usize| (1.0 - st.amount(x, k) / st.amounts[k].iter().copied().fold(f64::MIN, f64::max)).clamp(0.0, 1.0).powi(4);
    let c: [[f32; 3]; 3] = std::array::from_fn(|r| {
        let x = inverse(0.5, &st.loge, &st.amounts[r]);
        std::array::from_fn(|k| if k == r { 0.0 } else { (target[r] / (2.0 * silver(x, k)) * strength) as f32 })
    });
    let tab: Vec<_> = (0..3).map(|k| { let mut t = cv.fwd[k].clone(); t.v.iter_mut().for_each(|v| *v = (1.0 - *v / cv.amax[k]).clamp(0.0, 1.0).powi(4)); t }).collect();
    let g: Vec<Img> = (0..3).map(|k| gaussian(&lh.plane(k).map(|v| tab[k].at(v)), 20.0 / pitch, Border::Reflect)).collect();
    let mut o = lh.clone();
    let w = lh.w;
    o.d.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for (x, p) in row.chunks_exact_mut(3).enumerate() {
            for r in 0..3 {
                let v = p[r];
                for k in 0..3 {
                    if k != r { p[r] += c[r][k] * (tab[k].at(v) - g[k].d[y * w + x]) }
                }
            }
        }
    });
    o
}

pub fn acutance(st: &Stock, lh: &Img, a: f64, k_um: [f64; 3], strength: f64, pitch: f64) -> Img {
    let plan = Plan::new(lh.h, lh.w, (3.0 * HALATION_UM.max(S_BR) / pitch).ceil() as usize, pitch);
    let g = |s: f64| (-2.0 * PI * PI * s * s) as f32;
    let (gd, gb, gh) = (g(S_DEV), g(S_BR), g(HALATION_UM));
    let b = plan.transfer(|f| W_DEV as f32 * (gd * f * f).qexp() + (1.0 - W_DEV) as f32 * (gb * f * f).qexp());
    let x = inverse(1.0, &st.loge, &st.density[1]);
    let mut o = lh.clone();
    for c in 0..3 {
        let (k2, hal) = (((2.0 * PI * k_um[c]).powi(2)) as f32, if c == 0 { 0.01f32 } else { 0.0 });
        let t = plan.transfer(|f| { let t = 1.0 / (1.0 + k2 * f * f); if hal > 0.0 { (1.0 - hal) * t + hal * (gh * f * f).qexp() } else { t } });
        let e = plan.filter(&lh.plane(c).map(|v| (v * std::f32::consts::LN_10).qexp()), &t);
        let (fwd, inv, amax) = (&st.curves.fwd[c], &st.curves.inv[c], st.curves.amax[c]);
        let s = e.map(|v| 1.0 - fwd.at(v.max(1e-8).qlog10()) / amax);
        let beta = (a / (1.0 - st.amount(x, c) / amax as f64).max(1e-3) * strength) as f32;
        let mut f = plan.filter(&s, &b);
        f.d.par_iter_mut().zip(&s.d).for_each(|(f, &s)| *f = inv.at(amax * (1.0 - (s + beta * s * (s - *f)).clamp(0.0, 1.0))));
        o.set_plane(c, &f);
    }
    o
}

fn field(h: usize, w: usize, sig: f64, rng: &mut Rng) -> Img {
    let n = noise(h, w, rng);
    if sig >= 0.3 { gaussian(&n, sig, Border::Reflect) } else { n }
}

/// What makes a unit field read 1 through the aperture, measured on a 1024 px patch.
fn aperture_gain(sig: f64, pitch: f64) -> f64 {
    let n = 1024;
    let g = field(n, n, sig, &mut Rng::new(1));
    let s = std_dev(g.d.iter().copied());
    let r = APERTURE_UM / 2.0 / pitch;
    let big = r.ceil() as isize + 1;
    let sub: Vec<f64> = (0..5).map(|i| -0.45 + 0.225 * i as f64).collect();
    let mut disc = vec![];
    for y in -big..=big {
        for x in -big..=big {
            let c = sub.iter().flat_map(|a| sub.iter().map(move |b| (a, b))).filter(|(a, b)| (x as f64 + **a).powi(2) + (y as f64 + **b).powi(2) <= r * r).count();
            if c > 0 { disc.push((y, x, c as f64)) }
        }
    }
    let t: f64 = disc.iter().map(|d| d.2).sum();
    let b = big as usize;
    let v: Vec<f32> = (b..n - b).into_par_iter().flat_map_iter(|y| {
        let (g, disc) = (&g, &disc);
        (b..n - b).map(move |x| (disc.iter().map(|(dy, dx, w)| w * g.d[(y as isize + dy) as usize * n + (x as isize + dx) as usize] as f64).sum::<f64>() / t / s) as f32)
    }).collect();
    1.0 / std_dev(v.iter().copied())
}

/// E-6 graded cards: compound-Poisson dye clouds.
pub fn dye_clouds(st: &Stock, lh: &Img, pitch: f64, cloud_um: f64, strength: f64) -> Img {
    let mut rng = Rng::new(0);
    let (sig, x) = (cloud_um / pitch, inverse(1.0, &st.loge, &st.density[1]));
    // as in 2.0: dye amounts where the green curve reads 1.0
    let a_ref: [f64; 3] = std::array::from_fn(|c| st.amount(x, c));
    let mean = a_ref.iter().sum::<f64>() / 3.0;
    let vis = ((0..3).map(|c| st.v_k[c].powi(2) * a_ref[c]).sum::<f64>() / mean).sqrt();
    let k0 = st.rms / 1000.0 / vis * aperture_gain(sig, pitch) * strength / mean.sqrt();
    let mut o = lh.clone();
    for c in 0..3 {
        let mut n = field(lh.h, lh.w, sig, &mut rng);
        let s = std_dev(n.d.iter().copied()) as f32;
        let (fwd, inv, ar, sr) = (&st.curves.fwd[c], &st.curves.inv[c], a_ref[c] as f32, (k0 * a_ref[c].sqrt()) as f32);
        n.d.par_iter_mut().enumerate().for_each(|(i, n)| {
            let a = fwd.at(lh.d[i * 3 + c]).max(1e-4);
            let sg = sr * (a / ar).sqrt();
            let w = (sg / a / 3.0).min(0.6);
            let w2 = w * w;
            let z = if w < 1e-3 { 0.0 } else { ((w * *n / s).qexp() - (w2 / 2.0).qexp()) / ((w2.qexp() - 1.0) * w2.qexp()).sqrt().max(1e-4) };
            *n = inv.at((a + sg * z).max(0.0));
        });
        o.set_plane(c, &n);
    }
    o
}

/// Kodachrome graded cards: independent layers, grain proportional to dye.
pub fn k14_grain(st: &Stock, lh: &Img, pitch: f64, strength: f64) -> Img {
    let sig_px = st.rms / 1000.0 * (PI * (APERTURE_UM / 2.0).powi(2)).sqrt() / pitch;
    let unit = (sig_px / st.v_k.iter().map(|v| v * v).sum::<f64>().sqrt() * strength) as f32;
    let c_px = 3.0 / pitch;
    let mut rng = Rng::new(0);
    let mut o = lh.clone();
    for c in 0..3 {
        let mut n = noise(lh.h, lh.w, &mut rng);
        if c_px >= 0.5 {
            let r = (4.0 * c_px + 0.5) as isize;
            let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / c_px).powi(2)).qexp()).collect();
            let s: f64 = k.iter().sum();
            n = sep_filter(&n, &k.iter().map(|v| (v / s) as f32).collect::<Vec<_>>(), Border::Reflect);
            let g = ((4.0 * PI).sqrt() * c_px) as f32;
            n.d.par_iter_mut().for_each(|v| *v *= g);
        }
        let (fwd, inv) = (&st.curves.fwd[c], &st.curves.inv[c]);
        n.d.par_iter_mut().enumerate().for_each(|(i, n)| {
            let a = fwd.at(lh.d[i * 3 + c]);
            *n = inv.at(a + unit * a.max(0.0) * *n);
        });
        o.set_plane(c, &n);
    }
    o
}
