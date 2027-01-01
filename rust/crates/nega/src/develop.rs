//! Scene to developed negative: spectral exposure, halation, film curves, interlayer inhibition, grain.
use cf_core::fast::Fast;
use crate::film::{Data, Film, Interlayer, WAVES};
use crate::light::spectrum;
use cf_core::color::{apply, inv, M3, V3};
use cf_core::grain::{aperture_variance, cloud_field, APERTURE_UM, CLUMP_CORR, CLUMP_UM, CLUMP_WEIGHT};
use cf_core::ops::{broad_gaussian, gaussian, gaussian_kernel, interp_many, sep_filter_to, Border};
use cf_core::table::{Lut3, Table};
use cf_core::{rng::Rng, Img};
use rayon::prelude::*;

const LIFT: usize = 24;
/// Dye-cloud size (`assumption`, as in ColorForge 2.0) and how alike the layers' fine grain is.
const CLOUD_UM: f64 = 4.5;
const LAYER_CORR: f64 = 0.15;
const HALATION_UM: f64 = 85.0;
const HALATION: [f32; 3] = [0.08, 0.025, 0.005];
const INHIBITOR_UM: f64 = 30.0;

#[derive(Clone, Debug)]
pub struct Settings {
    pub cct: f64,
    pub duv: f64,
    /// true: the film sees the scene light as it is; false: adapted to it.
    pub native_white: bool,
    /// true: the film's own latitude; false: the photo's range is kept.
    pub native_stops: bool,
    pub density_ev: f64,
    pub dye_sep: f64,
    pub grain: bool,
    pub halation: bool,
    /// µm on the film per pixel
    pub pitch: f64,
}

/// Bridge-camera raw to the exposure of the film's three layers.
pub fn expose(d: &Data, film: &Film, raw: Img, s: &Settings) -> Img {
    let scene = spectrum(d, s.cct, s.duv);
    let mut light: Vec<f64> = if s.native_white { scene.iter().map(|v| v.max(1e-8)).collect() } else { film.reference.iter().map(|v| v.max(1e-8)).collect() };
    let mean = light.iter().sum::<f64>() / WAVES as f64;
    light.iter_mut().for_each(|v| *v /= mean);
    let poly: Vec<V3> = d.wl.iter().map(|w| { let x = (w - 580.0) / 200.0; [x * x, x, 1.0] }).collect();
    let mut v: Vec<[f32; 3]> = d.lift.par_iter().map(|c| {
        let mut h = [0f64; 3];
        for l in 0..WAVES {
            let z = c[0] * poly[l][0] + c[1] * poly[l][1] + c[2] * poly[l][2];
            let r = (0.5 + 0.5 * z / (1.0 + z * z).sqrt()) * light[l];
            (0..3).for_each(|k| h[k] += r * film.sens[l][k]);
        }
        h.map(|x| x as f32)
    }).collect();
    v[0] = [0.0; 3];
    let table = Lut3 { lo: 0.0, hi: 1.0, n: LIFT, v };
    let wb: [f32; 3] = std::array::from_fn(|k| (d.bridge.iter().map(|c| c[k]).sum::<f64>() / d.bridge.iter().zip(&scene).map(|(c, i)| c[k] * i).sum::<f64>()) as f32);
    let gain = cf_core::fast::wide::exp2(s.density_ev) as f32;
    raw.change3(|p| {
        let v: [f32; 3] = std::array::from_fn(|k| p[k].max(0.0) * wb[k]);
        let t = v[0].max(v[1]).max(v[2]).max(1.0);
        table.at(v.map(|x| x / t)).map(|h| t * gain * h.max(1e-10))
    })
}

/// Light that bounces off the film base three times, mostly into the red layer. (Scatter inside the emulsion is far below a pixel here.)
pub fn halate(mut h: Img, pitch: f64) -> Img {
    let w = [1.0, 0.45, 0.45 * 0.45].map(|v: f64| v / (1.0 + 0.45 + 0.45 * 0.45));
    let mut acc = Img::new(h.h, h.w, 3);
    for (b, w) in w.into_iter().enumerate() {
        let g = broad_gaussian(&h, HALATION_UM / pitch * (b + 1) as f64);
        acc.d.par_iter_mut().zip(&g.d).for_each(|(a, v)| *a += w as f32 * v);
    }
    h.d.par_chunks_exact_mut(3).zip(acc.d.par_chunks_exact(3)).for_each(|(p, a)| (0..3).for_each(|k| p[k] = ((1.0 - HALATION[k]) * p[k] + HALATION[k] * a[k]).max(1e-10)));
    h
}

/// Layer exposure to log exposure about mid grey, mapped into the film's range.
fn log_exposure(mut h: Img, film: &Film, native: bool) -> Img {
    const STOP: f64 = std::f64::consts::LOG10_2;
    let grey = -(0.18f64.qlog10());
    let (lo, hi) = if native { film.native } else { film.original };
    let map = move |ev: f64| -> f64 {
        if native {
            const W: f64 = 0.45;
            let (a, b) = (lo + W, hi - W);
            if ev < a { a - W * ((a - ev) / W).qtanh() } else if ev > b { b + W * ((ev - b) / W).qtanh() } else { ev }
        } else {
            const CORE: f64 = 2.5;
            if lo <= -6.6 && hi >= 6.6 { return ev }
            let side = |x: f64, end: f64| { let s = (end - CORE).max(1.5); CORE + s * ((x - CORE) / (s * 1.35)).qtanh() };
            if ev < -CORE && lo > -6.6 { -side(-ev, -lo) } else if ev > CORE && hi < 6.6 { side(ev, hi) } else { ev }
        }
    };
    h.each_px(|p| p.iter_mut().for_each(|v| *v = (map(((v.max(1e-10) as f64).qlog10() + grey) / STOP) * STOP) as f32));
    h
}

fn table(x: &[f64], y: &[f64]) -> Table {
    const N: usize = 4096;
    let (a, b) = (x[0], x[x.len() - 1]);
    let step = (b - a) / (N - 1) as f64;
    Table { x0: a, step, v: interp_many((0..N).map(|i| if i == N - 1 { b } else { a + i as f64 * step }), x, y).into_iter().map(|v| v as f32).collect() }
}

fn lookup(h: &Img, t: &[Table; 3]) -> Img {
    h.map3(|p| std::array::from_fn(|k| t[k].at(p[k])))
}

/// Each layer's developing dye releases an inhibitor that spreads and lowers the effective exposure of every layer. The curves before inhibition
/// are solved so that neutral greys end exactly on the data sheet.
fn inhibit(h: &Img, film: &Film, m: &M3, pitch: f64) -> Img {
    let n = film.loge.len();
    let floor: V3 = std::array::from_fn(|k| film.curves[k].iter().copied().fold(f64::MAX, f64::min));
    let before: [Table; 3] = std::array::from_fn(|c| {
        let mut top = f64::MIN;
        let x: Vec<f64> = (0..n).map(|i| { top = top.max(film.loge[i] - (0..3).map(|k| (film.curves[k][i] - floor[k]) * m[k][c]).sum::<f64>()); top }).collect();
        table(&x, &film.curves[c].iter().map(|v| v - floor[c]).collect::<Vec<_>>())
    });
    let (sig, m) = (INHIBITOR_UM / pitch, cf_core::color::to32(m));
    let mut d = lookup(h, &before);
    let (spread, mut b) = (gaussian_kernel(sig), Img::new(h.h, h.w, 3));
    for _ in 0..6 {
        if sig > 0.3 { sep_filter_to(&d, &spread, Border::Reflect, &mut b); std::mem::swap(&mut d, &mut b) }
        d.d.par_chunks_exact_mut(3).zip(h.d.par_chunks_exact(3)).for_each(|(p, h)| {
            let b = [p[0], p[1], p[2]];
            (0..3).for_each(|c| p[c] = before[c].at(h[c] - (b[0] * m[0][c] + b[1] * m[1][c] + b[2] * m[2][c])));
        });
    }
    d
}

/// The engine's own step: the spread-out dye pattern, compared with its neutral, pushes the layers apart; greys do not move.
fn inhibit_density(mut d: Img, m: &M3, pitch: f64) -> Img {
    let b = gaussian(&d, INHIBITOR_UM / pitch, Border::Reflect);
    let m = cf_core::color::to32(m);
    d.d.par_chunks_exact_mut(3).zip(b.d.par_chunks_exact(3)).for_each(|(p, b)| {
        let mean = (b[0] + b[1] + b[2]) / 3.0;
        let q = cf_core::color::apply32(&m, [b[0] - mean, b[1] - mean, b[2] - mean]);
        (0..3).for_each(|k| p[k] = (p[k] - q[k] - (b[k] - p[k]) * m[k][k]).max(0.0));
    });
    d
}

/// Status M densities of the negative, and their slopes per dye.
fn status_m(d: &Data, film: &Film, dye: V3) -> (V3, M3) {
    let read = |x: V3| -> V3 {
        let mut s = [0f64; 3];
        for l in 0..WAVES { let t = film.through(x, l); (0..3).for_each(|k| s[k] += t * d.status_m[l][k]) }
        s.map(|v| -v.max(1e-12).qlog10())
    };
    let at = read(dye);
    let cols: [V3; 3] = std::array::from_fn(|k| { let mut x = dye; x[k] += 1e-4; let r = read(x); std::array::from_fn(|i| (r[i] - at[i]) / 1e-4) });
    (at, std::array::from_fn(|i| std::array::from_fn(|k| cols[k][i])))
}

/// Dye clouds and clumps, scaled so a neutral of density 1 reads the film's RMS granularity in each layer through a 48 µm aperture.
fn grain(data: &Data, film: &Film, mut dye: Img, pitch: f64, seed: u32) -> Img {
    let clear = status_m(data, film, [0.0; 3]).0;
    let mut x = [1f64; 3];
    for _ in 0..3 {
        let (m, j) = status_m(data, film, x);
        let step = apply(&inv(&j), std::array::from_fn(|k| 1.0 - (m[k] - clear[k])));
        x = std::array::from_fn(|k| (x[k] + step[k]).max(0.05));
    }
    let j = status_m(data, film, x).1;
    let (vf, vc, wc) = (aperture_variance(CLOUD_UM, pitch, APERTURE_UM), aperture_variance(CLUMP_UM, pitch, APERTURE_UM), CLUMP_WEIGHT);
    let var = ((1.0 - wc) * vf + wc * vc).max(1e-12);
    let rho = ((1.0 - wc) * vf * LAYER_CORR + wc * vc * CLUMP_CORR) / var;
    let mut s: V3 = std::array::from_fn(|k| film.rms[k] / j[k][k]);
    for _ in 0..20 {
        let c: V3 = std::array::from_fn(|i| (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).map(|(a, b)| j[i][a] * s[a] * j[i][b] * s[b] * if a == b { 1.0 } else { rho }).sum());
        s = std::array::from_fn(|k| s[k] * film.rms[k] / c[k].sqrt());
    }
    let (h, w) = (dye.h, dye.w);
    let (fine_px, clump_px) = (CLOUD_UM / pitch, CLUMP_UM / pitch);
    let mut rng = Rng::new(seed);
    let shared = cloud_field(h, w, fine_px, &mut rng);
    let shared_clump = cloud_field(h, w, clump_px, &mut rng);
    let f = |v: f64| v.sqrt() as f32;
    let (c0, c1, m0, m1, n0, n1) = (f(LAYER_CORR), f(1.0 - LAYER_CORR), f(CLUMP_CORR), f(1.0 - CLUMP_CORR), f(1.0 - wc), f(wc));
    for k in 0..3 {
        let (fine, clump) = (cloud_field(h, w, fine_px, &mut rng), cloud_field(h, w, clump_px, &mut rng));
        let (gain, t) = ((s[k] / var.sqrt()) as f32, table(&film.net, &film.rms_shape[k]));
        let slope = j[k][k] as f32;
        dye.d.par_chunks_exact_mut(3).enumerate().for_each(|(i, p)| {
            let n = n0 * (c0 * shared.d[i] + c1 * fine.d[i]) + n1 * (m0 * shared_clump.d[i] + m1 * clump.d[i]);
            p[k] = (p[k] + gain * t.at(p[k] * slope) * n).max(0.0);
        });
    }
    dye
}

/// Bridge-camera raw to the negative's dye amounts (cyan, magenta, yellow).
pub fn develop(d: &Data, film: &Film, raw: Img, s: &Settings) -> Img {
    let h = expose(d, film, raw, s);
    let h = if s.halation { halate(h, s.pitch) } else { h };
    let h = log_exposure(h, film, s.native_stops);
    let eta = 0.85 * s.dye_sep;
    let scaled = |m: &M3| m.map(|r| r.map(|v| v * eta));
    let plain = |h: &Img| lookup(h, &std::array::from_fn(|k| table(&film.loge, &film.curves[k])));
    let dye = match &film.interlayer {
        _ if eta <= 0.0 => plain(&h),
        Interlayer::Measured(m) => inhibit(&h, film, &scaled(m), s.pitch),
        Interlayer::Engine(m) => inhibit_density(plain(&h), &scaled(m), s.pitch),
    };
    if s.grain { grain(d, film, dye, s.pitch, 42) } else { dye }
}

/// The negative on a light table, linear sRGB.
pub fn light_table(d: &Data, film: &Film, dye: &Img) -> Img {
    dye.map3(|p| {
        let x = p.map(|v| v as f64);
        let mut s = [0f64; 3];
        for l in 0..WAVES { let t = film.through(x, l); (0..3).for_each(|k| s[k] += t * d.lighttable[l][k]) }
        s.map(|v| v.clamp(0.0, 1.0) as f32)
    })
}
