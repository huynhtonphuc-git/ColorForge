//! Adaptive Tri-Chrome: what is measured on one frame, in scene exposure. Veil, frame light, grey ridge, colour noise, print contrast.
//! Measured once on the preview, then applied at any size. Values stay signed (grain around black) up to the colour noise filter.
use cf_core::fast::Fast;
use crate::film::round;
use crate::tri::{lum, lum_img, meter, Meter, LUM};
use cf_core::morph::{box_mean, dilate, Shape};
use cf_core::ops::{border_index, gaussian, gaussian_kernel, interp, percentile, resize_area, resize_linear, Border};
use cf_core::solve::{lstsq, median, percentile as pct64};
use cf_core::Img;
use rayon::prelude::*;
use serde::Serialize;

// all numbers below are assumptions
const TILES: f64 = 14.0;
const TILE_PCT: f64 = 1.0;
const TAU: f64 = 0.03;
const DARK_TILE: f64 = 3.0;
const RIDGE: f64 = 4.0;
const VEIL_KEEP: f32 = 0.15;
const WB_ALONG: f64 = 0.20;
const WB_ACROSS: f64 = 0.08;
const WB_PX: f64 = 320.0;
const NEAR: f64 = 0.04;
const NEAR_LO: f64 = 0.05;
const NEAR_SPAN: f64 = 0.15;
const WB_MAX: f64 = 0.50;
pub const CHROMA_UM: f64 = 90.0;
const CHROMA_FLOOR: f64 = 0.03;
const CHROMA_K: f64 = 2.5;
const CHROMA_GRAIN: f64 = 3.0;
const BINS: usize = 10;
const NULL: f64 = 0.02;
const PEAKS: usize = 4;
const TOE: usize = 3;
const TOE_KEEP: f32 = 0.35;
const BLACK_MASS: f64 = 0.30;
const CAST_MAD: f64 = 0.60;
pub const DETAIL_UM: [f64; 3] = [60.0, 180.0, 720.0];
const DETAIL_GAIN: [f32; 2] = [1.18, 1.25];
const RANGE_FLOOR: f64 = 0.005;
const RANGE_MIN: f64 = 1.2;

/// Where an array lies in its frame: first row and column, and the frame's size.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub y0: usize,
    pub x0: usize,
    pub h: usize,
    pub w: usize,
}

const TERMS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)];

fn legendre(x: f64) -> [f64; 3] {
    [1.0, x, 1.5 * x * x - 0.5]
}

fn unit(i: usize, n: usize) -> f64 {
    i as f64 / (n.max(2) - 1) as f64 * 2.0 - 1.0
}

/// The exposure that made no image: a low smooth surface under the frame's darkest places, and the tint of its blacks.
pub struct Veil {
    /// per channel, the terms P_i(x) P_j(y)
    coef: [Vec<f64>; 3],
    cap: Img,
    tint: Img,
    trust: f64,
}

fn surface(z: &[f64], basis: &[[f64; 6]], wt: &[f64]) -> Vec<f64> {
    let mut w = vec![0.5; z.len()];
    let pull = RIDGE * z.len() as f64 * TAU * 0.05;
    let mut c = vec![0.0; 6];
    for _ in 0..40 {
        let (mut a, mut b) = (vec![vec![0.0; 6]; 6], vec![0.0; 6]);
        for ((z, p), k) in z.iter().zip(basis).zip(w.iter().zip(wt).map(|(a, b)| a * b)) {
            for i in 0..6 {
                b[i] += k * p[i] * z;
                (0..6).for_each(|j| a[i][j] += k * p[i] * p[j]);
            }
        }
        (0..6).for_each(|i| a[i][i] += if i == 0 { 1e-9 } else { pull });
        c = lstsq(a, &b);
        for ((w, z), p) in w.iter_mut().zip(z).zip(basis) {
            *w = if z - p.iter().zip(&c).map(|(a, b)| a * b).sum::<f64>() > 0.0 { TAU } else { 1.0 - TAU };
        }
    }
    c
}

impl Veil {
    pub fn new(x: &Img) -> Veil {
        let (h, w, long) = (x.h, x.w, x.h.max(x.w) as f64);
        let n = |s: usize| ((TILES * s as f64 / long).round_ties_even() as usize).max(3);
        let (ty, tx) = (n(h), n(w));
        let edge = |i: usize, s: usize, t: usize| (i as f64 * (s as f64 / t as f64)) as usize;
        let floors: Vec<[f64; 3]> = (0..ty * tx).into_par_iter().map(|i| {
            let (y, j) = (i / tx, i % tx);
            let (y0, x0) = (edge(y, h, ty), edge(j, w, tx));
            let t = x.crop(y0, x0, edge(y + 1, h, ty) - y0, edge(j + 1, w, tx) - x0);
            std::array::from_fn(|c| percentile(&t.d.iter().skip(c).step_by(3).copied().collect::<Vec<_>>(), TILE_PCT))
        }).collect();
        let mut cap = Img::new(ty, tx, 3);
        for y in 0..ty { for j in 0..tx { for c in 0..3 {
            let at = |p: isize, n: usize| p.clamp(0, n as isize - 1) as usize;
            cap.d[(y * tx + j) * 3 + c] = (0..9).map(|k| floors[at(y as isize + k / 3 - 1, ty) * tx + at(j as isize + k % 3 - 1, tx)][c] as f32).fold(f32::MAX, f32::min);
        } } }
        let basis: Vec<[f64; 6]> = (0..ty * tx).map(|i| { let (px, py) = (legendre(unit(i % tx, tx)), legendre(unit(i / tx, ty))); TERMS.map(|(i, j)| px[i] * py[j]) }).collect();
        let yf: Vec<f64> = floors.iter().map(|f| (0..3).map(|c| f[c] * LUM[c] as f64).sum()).collect();
        let q = pct64(&yf, 25.0);
        // a tile whose darkest pixels are still bright shows the scene, not the veil
        let wt: Vec<f64> = yf.iter().map(|&y| if y < DARK_TILE * q { 1.0 } else { 0.05 }).collect();
        let coef = std::array::from_fn(|c| surface(&floors.iter().map(|f| f[c]).collect::<Vec<_>>(), &basis, &wt));
        // the tint at the black of every dark tile, spread to the tiles that hold no black
        let trust: Vec<f64> = yf.iter().map(|y| ((DARK_TILE * q - y) / ((DARK_TILE - 1.5) * q).max(1e-6)).clamp(0.0, 1.0)).collect();
        let mut e = Img::new(ty, tx, 3);
        for (i, f) in floors.iter().enumerate() {
            let low = f[0].min(f[1]).min(f[2]);
            (0..3).for_each(|c| e.d[i * 3 + c] = ((f[c] - low) * trust[i]) as f32);
        }
        let all = trust.iter().sum::<f64>();
        let fall: [f32; 3] = std::array::from_fn(|c| (e.d.iter().skip(c).step_by(3).map(|&v| v as f64).sum::<f64>() / all.max(1e-6)) as f32);
        let mut tint = gaussian(&e, 1.0, Border::Replicate);
        let den = gaussian(&Img { h: ty, w: tx, c: 1, d: trust.iter().map(|&v| v as f32).collect() }, 1.0, Border::Replicate);
        tint.d.chunks_exact_mut(3).zip(&den.d).for_each(|(p, &n)| (0..3).for_each(|c| p[c] = if n > 0.05 { p[c] / n } else { fall[c] }));
        Veil { coef, cap, tint, trust: all / trust.len() as f64 }
    }

    /// What to subtract from an array of size h x w: the grey part of the veil, less a share that keeps a toe, and the blacks' tint.
    pub fn at<'a>(&'a self, h: usize, w: usize, place: Option<Place>) -> impl Fn(usize, usize) -> [f32; 3] + Sync + 'a {
        let p = place.unwrap_or(Place { y0: 0, x0: 0, h, w });
        let direct = place.is_none() && h.max(w) <= 1600;
        let (cap, tint) = (Field::new(&self.cap, p, direct), Field::new(&self.tint, p, direct));
        let px: Vec<[f64; 3]> = (0..w).map(|x| legendre(unit(p.x0 + x, p.w))).collect();
        let rows: Vec<[[f64; 3]; 3]> = (0..h).map(|y| {
            let py = legendre(unit(p.y0 + y, p.h));
            std::array::from_fn(|c| { let mut r = [0.0; 3]; TERMS.iter().zip(&self.coef[c]).for_each(|(&(i, j), k)| r[i] += k * py[j]); r })
        }).collect();
        move |y, x| {
            let (a, t, b) = (cap.at(y, x), tint.at(y, x), &px[x]);
            let grey = (0..3).map(|c| { let r = &rows[y][c]; ((r[0] + r[1] * b[1] + r[2] * b[2]).max(0.0) as f32).min(a[c].max(0.0)) }).fold(f32::MAX, f32::min);
            t.map(|v| (1.0 - VEIL_KEEP) * grey + v.max(0.0))
        }
    }
}

/// A tile grid as a smooth picture over the frame.
struct Field {
    small: Img,
    /// For each row and column: the first sample and the share of the next one.
    y: Vec<(usize, f32)>,
    x: Vec<(usize, f32)>,
}

/// One axis: a linear enlargement followed by a Gaussian, as weights of the tiles.
fn smooth_axis(n: usize, t: usize, sigma: f64) -> Vec<Vec<f64>> {
    let mut eye = Img::new(t, t, 1);
    (0..t).for_each(|i| eye.d[i * (t + 1)] = 1.0);
    let (u, k) = (resize_linear(&eye, n, t), gaussian_kernel(sigma));
    let r = k.len() as isize / 2;
    (0..n as isize).into_par_iter().map(|i| {
        let mut o = vec![0f64; t];
        for (j, k) in k.iter().enumerate() {
            let s = border_index(i + j as isize - r, n, Border::Reflect101).unwrap();
            o.iter_mut().zip(u.row(s)).for_each(|(a, b)| *a += (*k * *b) as f64);
        }
        o
    }).collect()
}

fn smooth(t: &Img, h: usize, w: usize) -> Img {
    let sigma = 0.5 * h.max(w) as f64 / t.h.max(t.w) as f64;
    let (ay, ax) = (smooth_axis(h, t.h, sigma), smooth_axis(w, t.w, sigma));
    let mut o = Img::new(h, w, 3);
    o.d.par_chunks_mut(w * 3).zip(&ay).for_each(|(o, ky)| {
        let mut line = vec![[0f64; 3]; t.w];
        for (y, k) in ky.iter().enumerate() { line.iter_mut().zip(t.row(y).chunks_exact(3)).for_each(|(a, b)| (0..3).for_each(|c| a[c] += k * b[c] as f64)) }
        o.chunks_exact_mut(3).zip(&ax).for_each(|(p, kx)| (0..3).for_each(|c| p[c] = kx.iter().zip(&line).map(|(k, v)| k * v[c]).sum::<f64>() as f32));
    });
    o
}

impl Field {
    fn new(t: &Img, p: Place, direct: bool) -> Field {
        if direct {
            return Field { small: smooth(t, p.h, p.w), y: (0..p.h).map(|i| (i, 0.0)).collect(), x: (0..p.w).map(|i| (i, 0.0)).collect() };
        }
        // large frames and parts of them are sampled from one field, so a part equals the same pixels of the export
        let k = (1024.0 / p.h.max(p.w) as f64).min(1.0);
        let n = |s: usize| ((s as f64 * k).round_ties_even() as usize).max(1);
        let (h, w) = (n(p.h), n(p.w));
        let at = |from: usize, full: usize, n: usize| (from..full).map(|i| {
            let v = ((i as f64 + 0.5) * n as f64 / full as f64 - 0.5).clamp(0.0, (n - 1) as f64);
            let j = (v as usize).min(n.saturating_sub(2));
            (j, (v - j as f64) as f32)
        }).collect();
        Field { small: smooth(t, h, w), y: at(p.y0, p.h, h), x: at(p.x0, p.w, w) }
    }

    #[inline]
    fn at(&self, y: usize, x: usize) -> [f32; 3] {
        let ((y, fy), (x, fx)) = (self.y[y], self.x[x]);
        let (s, i) = (&self.small.d, (y * self.small.w + x) * 3);
        if fy == 0.0 && fx == 0.0 { return [s[i], s[i + 1], s[i + 2]] }
        let j = if fx > 0.0 { 3 } else { 0 };
        let d = if fy > 0.0 { self.small.w * 3 } else { 0 };
        std::array::from_fn(|c| (s[i + c] * (1.0 - fx) + s[i + j + c] * fx) * (1.0 - fy) + (s[i + d + c] * (1.0 - fx) + s[i + d + j + c] * fx) * fy)
    }
}

fn small(s: &Img) -> Img {
    let f = WB_PX / s.h.max(s.w) as f64;
    if f < 1.0 { resize_area(s, (s.h as f64 * f) as usize, (s.w as f64 * f) as usize) } else { s.clone() }
}

/// Counts of (u, v) over -r..r in n x n cells, blurred. u runs over rows.
fn map2(uv: &[[f32; 2]], r: f64, n: usize, sigma: f64) -> Img {
    let mut h = Img::new(n, n, 1);
    for p in uv {
        if let (Some(i), Some(j)) = (crate::roll::bin(p[0] as f64, -r, r, n), crate::roll::bin(p[1] as f64, -r, r, n)) { h.d[i * n + j] += 1.0 }
    }
    gaussian(&h, sigma, Border::Reflect101)
}

fn centre(i: usize, r: f64, n: usize) -> f64 {
    -r + (i as f64 + 0.5) * 2.0 * r / n as f64
}

fn near(p: &[f32; 2], q: [f64; 2]) -> bool {
    (p[0] as f64 - q[0]).powi(2) + (p[1] as f64 - q[1]).powi(2) < NEAR * NEAR
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Light {
    pub conf: f64,
    pub near: f64,
    pub peak: [f64; 2],
    pub log_gain: [f64; 3],
}

/// The colour of the light on the frame: where its greys crowd, expected near the roll's grey and along the line of daylight and lamps.
fn frame_light(s: &Img, axis: [f64; 2]) -> Light {
    let s = small(s);
    let y = lum_img(&s);
    let hi = percentile(&y.d, 98.0);
    let uv: Vec<[f32; 2]> = s.d.chunks_exact(3).zip(&y.d).filter(|(p, y)| { let y = **y as f64; y > (0.03 * hi).max(1e-4) && y < 0.9 * hi && p.iter().all(|v| *v > 0.0) }).map(|(p, _)| [(p[0] / p[1]).qlog10(), (p[2] / p[1]).qlog10()]).collect();
    if uv.len() < 300 { return Light::default() }
    let (r, n) = (0.5, 100);
    let h = map2(&uv, r, n, 2.0);
    let len = axis[0].qhypot(axis[1]);
    let a = axis.map(|v| v / len);
    let (mut best, mut peak) = (f64::MIN, [0.0; 2]);
    for (i, v) in h.d.iter().enumerate() {
        let (u, w) = (centre(i / n, r, n), centre(i % n, r, n));
        let (along, across) = (u * a[0] + w * a[1], w * a[0] - u * a[1]);
        let p = *v as f64 * (-0.5 * ((along / WB_ALONG).powi(2) + (across / WB_ACROSS).powi(2))).qexp();
        if p > best { (best, peak) = (p, [u, w]) }
    }
    let share = uv.iter().filter(|p| near(p, peak)).count() as f64 / uv.len() as f64;
    let conf = ((share - NEAR_LO) / NEAR_SPAN).clamp(0.0, 1.0);
    let k = conf * (WB_MAX / (conf * peak[0].qhypot(peak[1])).max(1e-9)).min(1.0);
    Light { conf: round(conf, 3), near: round(share, 3), peak: peak.map(|v| round(v, 4)), log_gain: [-k * peak[0], 0.0, -k * peak[1]] }
}

/// Where the frame's greys sit, band by band of luminance: log10 R/G and B/G.
#[derive(Clone, Debug, Serialize)]
pub struct Ridge {
    #[serde(rename = "L")]
    l: Vec<f64>,
    grey: Vec<[f64; 2]>,
    conf: Vec<f64>,
    cast: [f64; 2],
    cast_w: f64,
    toe: Option<[f64; 2]>,
}

impl Ridge {
    /// The greys are followed through the bands by the path that is best in total (mass, closeness to the roll's grey, small steps), so a
    /// big coloured object is not taken for grey.
    pub fn new(s: &Img) -> Ridge {
        let px: Vec<(f32, [f32; 2])> = small(s).d.chunks_exact(3).filter(|p| p.iter().all(|v| *v > 1e-4)).map(|p| (lum(p).qlog10(), [(p[0] / p[1]).qlog10(), (p[2] / p[1]).qlog10()])).collect();
        if px.len() < 300 { return Ridge { l: vec![-6.0, 0.0], grey: vec![[0.0; 2]; 2], conf: vec![0.0; 2], cast: [0.0; 2], cast_w: 0.0, toe: None } }
        let l: Vec<f32> = px.iter().map(|p| p.0).collect();
        let q: Vec<f64> = (0..=BINS).map(|i| percentile(&l, 1.0 + i as f64 * 98.5 / BINS as f64)).collect();
        let bands: Vec<Vec<[f32; 2]>> = q.windows(2).map(|e| px.iter().filter(|p| p.0 as f64 >= e[0] && p.0 as f64 <= e[1]).map(|p| p.1).collect()).collect();
        let (r, n) = (0.9, 90);
        let mut cand: Vec<Vec<([f64; 2], f64)>> = bands.par_iter().enumerate().map(|(b, uv)| {
            let h = map2(uv, r, n, 1.2);
            let top = dilate(&h, &Shape::rect(2, 2));
            let mut at: Vec<usize> = (0..n * n).filter(|&i| h.d[i] >= top.d[i] && h.d[i] > 0.0).collect();
            at.sort_by(|&a, &b| h.d[b].total_cmp(&h.d[a]));
            let mut o: Vec<([f64; 2], f64)> = at.iter().take(PEAKS).map(|&i| { let p = [centre(i / n, r, n), centre(i % n, r, n)]; (p, uv.iter().filter(|v| near(v, p)).count() as f64 / uv.len() as f64) }).collect();
            if b < TOE && uv.len() > 50 { o.push(([0, 1].map(|k| percentile(&uv.iter().map(|v| v[k]).collect::<Vec<_>>(), 50.0)), BLACK_MASS)) }
            o
        }).collect();
        // every band's main colour agreeing is a cast over the whole frame; then greys are looked for around it
        let main: Vec<[f64; 2]> = cand.iter().map(|c| { let mut m = ([0.0; 2], f64::MIN); c.iter().for_each(|p| if p.1 > m.1 { m = *p }); m.0 }).collect();
        let cen = [0, 1].map(|k| median(&main.iter().map(|p| p[k]).collect::<Vec<_>>()));
        let mad = median(&main.iter().map(|p| (p[0] - cen[0]).qhypot(p[1] - cen[1])).collect::<Vec<_>>());
        let wc = (1.0 - mad / CAST_MAD).clamp(0.0, 1.0) * ((cen[0].qhypot(cen[1]) - 0.08) / 0.15).clamp(0.0, 1.0);
        let cast = cen.map(|v| wc * v);
        cand.iter_mut().for_each(|c| c.push((cast, NULL)));
        let d2 = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
        let cost = |b: usize| -> Vec<f64> { let s: f64 = if b < TOE { 0.35 } else { 0.15 }; cand[b].iter().map(|(p, m)| -m.max(1e-4).qln() + d2(*p, cast) / (2.0 * s * s)).collect() };
        let (mut acc, mut back) = (cost(0), vec![]);
        for b in 1..BINS {
            let s: f64 = if b <= TOE { 0.20 } else { 0.06 };
            let (next, from): (Vec<f64>, Vec<usize>) = cand[b].iter().zip(cost(b)).map(|((p, _), c)| {
                let (mut m, mut k) = (f64::MAX, 0);
                for (i, ((o, _), a)) in cand[b - 1].iter().zip(&acc).enumerate() { let t = d2(*p, *o) / (2.0 * s * s) + a; if t < m { (m, k) = (t, i) } }
                (c + m, k)
            }).unzip();
            acc = next;
            back.push(from);
        }
        let mut k = (0..acc.len()).fold(0, |a, i| if acc[i] < acc[a] { i } else { a });
        let mut path = vec![k];
        for b in back.iter().rev() { k = b[k]; path.push(k) }
        path.reverse();
        let mut conf = vec![];
        let g: Vec<[f64; 2]> = path.iter().enumerate().map(|(b, &k)| {
            let (mut g, m) = cand[b][k];
            if k + 1 < cand[b].len() {
                for _ in 0..3 {
                    let (mut s, mut c) = ([0f64; 2], 0);
                    for p in bands[b].iter().filter(|p| near(p, g)) { s[0] += p[0] as f64; s[1] += p[1] as f64; c += 1 }
                    if c < 20 { break }
                    g = s.map(|v| v / c as f64);
                }
            }
            let w = ((m - NULL) / (NEAR_SPAN - NULL)).clamp(0.0, 1.0);
            conf.push(round(w, 3));
            [0, 1].map(|k| cast[k] + (g[k] - cast[k]) * w)
        }).collect();
        let grey = (0..BINS).map(|i| [0, 1].map(|k| round(0.25 * g[i.saturating_sub(1)][k] + 0.5 * g[i][k] + 0.25 * g[(i + 1).min(BINS - 1)][k], 4))).collect();
        Ridge { l: q.windows(2).map(|e| round(0.5 * (e[0] + e[1]), 4)).collect(), grey, conf, cast: cast.map(|v| round(v, 4)), cast_w: round(wc, 3), toe: Some([round(percentile(&l, 1.0), 4), round(percentile(&l, 15.0), 4)]) }
    }

    /// Takes the band's tint off a pixel by its luminance alone; luminance kept. Near the film's toe the colour fades.
    fn take(&self) -> impl Fn(&mut [f32]) + Sync + '_ {
        let col = |k: usize| self.grey.iter().map(|g| g[k]).collect::<Vec<_>>();
        let (u, v) = (col(0), col(1));
        move |p| {
            let ys = lum(p);
            let l = ys.max(1e-6).qlog10();
            p[0] *= cf_core::fast::exp10(-interp(l as f64, &self.l, &u) as f32);
            p[2] *= cf_core::fast::exp10(-interp(l as f64, &self.l, &v) as f32);
            let off = ys - lum(p);
            let k = self.toe.map_or(1.0, |t| { let k = ((l - t[0] as f32) / (t[1] - t[0]).max(1e-3) as f32).clamp(0.0, 1.0); TOE_KEEP + (1.0 - TOE_KEEP) * k * k * (3.0 - 2.0 * k) });
            p.iter_mut().for_each(|v| *v = ys + k * (*v + off - ys));
        }
    }
}

/// Everything measured on one frame.
pub struct Model {
    pub veil: Veil,
    pub light: Light,
    pub ridge: Ridge,
    pub meter: Meter,
}

impl Model {
    /// h: the preview in scene exposure.
    pub fn new(h: &Img, axis: [f64; 2]) -> Model {
        let veil = Veil::new(h);
        let mut s = h.clone();
        subtract(&mut s, &veil, None, |_| ());
        let light = frame_light(&s.map(|v| v.max(0.0)), axis);
        let g = gains(&light);
        s.each_px(|p| (0..3).for_each(|c| p[c] = (p[c] * g[c]).max(0.0)));
        let ridge = Ridge::new(&s);
        s.each_px(ridge.take());
        Model { meter: meter(&s), veil, light, ridge }
    }

    /// Scene exposure without veil and casts. place: where a part lies in its frame; None for a whole frame.
    pub fn scene(&self, mut h: Img, place: Option<Place>) -> Img {
        let (g, take) = (gains(&self.light), self.ridge.take());
        subtract(&mut h, &self.veil, place, |p| { (0..3).for_each(|c| p[c] *= g[c]); take(p) });
        h
    }

    pub fn report(&self) -> serde_json::Value {
        serde_json::json!({"veil": {"trust_mean": round(self.veil.trust, 3)}, "light": self.light, "ridge": self.ridge, "meter": self.meter})
    }
}

fn gains(l: &Light) -> [f32; 3] {
    l.log_gain.map(|v| cf_core::fast::wide::exp10(v) as f32)
}

fn subtract(x: &mut Img, veil: &Veil, place: Option<Place>, then: impl Fn(&mut [f32]) + Sync) {
    let at = veil.at(x.h, x.w, place);
    let w = x.w * 3;
    x.d.par_chunks_mut(w).enumerate().for_each(|(y, r)| r.chunks_exact_mut(3).enumerate().for_each(|(i, p)| {
        let v = at(y, i);
        (0..3).for_each(|c| p[c] -= v[c]);
        then(p);
    }));
}

/// The frame's luminance levels the colour filter works from, read once on the preview.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Levels {
    pub y10: f64,
    pub y50: f64,
}

pub fn levels(s: &Img) -> Levels {
    let y = lum_img(s).d;
    Levels { y10: percentile(&y, 10.0), y50: percentile(&y, 50.0).max(1e-5) }
}

/// The colour filter's strength: the offset before the logs and the noise of each colour plane.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Noise {
    pub e: f64,
    pub n: [f64; 2],
}

fn planes(s: &Img, e: f32) -> [Img; 2] {
    [0, 2].map(|c| Img { h: s.h, w: s.w, c: 1, d: s.d.par_chunks_exact(3).map(|p| (p[c] + e).max(0.05 * e).qlog10() - (p[1] + e).max(0.05 * e).qlog10()).collect() })
}

fn radius(um: f64, px_per_um: f64) -> usize {
    ((um * px_per_um).round_ties_even() as usize).max(1)
}

/// 1.4826 x the median distance from a blur, over the chosen pixels.
fn spread(p: &Img, sigma: f64, on: &[bool]) -> f64 {
    let b = gaussian(p, sigma, Border::Reflect101);
    1.4826 * percentile(&p.d.iter().zip(&b.d).zip(on).filter(|(_, o)| **o).map(|((a, b), _)| (a - b).abs()).collect::<Vec<_>>(), 50.0)
}

pub fn chroma_noise(s: &Img, px_per_um: f64, lv: Levels) -> Noise {
    let y = lum_img(s);
    let count = |m: &[bool]| m.iter().filter(|v| **v).count();
    let mut dark: Vec<bool> = y.d.iter().map(|&v| (v as f64) < lv.y10).collect();
    if count(&dark) < 100 { let t = percentile(&y.d, 10.0); dark = y.d.iter().map(|&v| v as f64 <= t).collect() }
    let grain = (0..3).map(|c| spread(&s.plane(c), 1.0, &dark)).fold(0.0, f64::max);
    let e = (CHROMA_FLOOR * lv.y50).max(CHROMA_GRAIN * grain).max(1e-6);
    let mut on: Vec<bool> = y.d.iter().map(|&v| v.max(1e-5) as f64 > lv.y50).collect();
    if count(&on) < 100 { on.fill(true) }
    // the flat half of it: what differs there is grain, not detail
    let g = gaussian(&y.map(|v| v.max(1e-5).qlog10()), 1.0, Border::Reflect101);
    let (h, w) = (g.h, g.w);
    let at = |y: isize, x: isize| g.d[border_index(y, h, Border::Reflect101).unwrap() * w + border_index(x, w, Border::Reflect101).unwrap()];
    let steep: Vec<f32> = (0..h * w).into_par_iter().map(|i| {
        let (y, x) = ((i / w) as isize, (i % w) as isize);
        let d = |a: [f32; 3], b: [f32; 3]| b[0] - a[0] + 2.0 * (b[1] - a[1]) + b[2] - a[2];
        let gx = d([-1, 0, 1].map(|k| at(y + k, x - 1)), [-1, 0, 1].map(|k| at(y + k, x + 1)));
        let gy = d([-1, 0, 1].map(|k| at(y - 1, x + k)), [-1, 0, 1].map(|k| at(y + 1, x + k)));
        gx.qhypot(gy)
    }).collect();
    let t = percentile(&steep.iter().zip(&on).filter(|(_, o)| **o).map(|(v, _)| *v).collect::<Vec<_>>(), 50.0);
    on.iter_mut().zip(&steep).for_each(|(o, v)| *o &= *v as f64 <= t);
    let r = radius(CHROMA_UM, px_per_um) as f64;
    Noise { e, n: planes(s, e as f32).map(|p| spread(&p, r, &on)) }
}

/// Guided filter of a plane by itself: smooth below eps, edges kept.
fn self_guided(p: &Img, r: usize, eps: f32) -> Img {
    let mut a = box_mean(p, r, Border::Reflect);
    let mut b = box_mean(&p.map(|v| v * v), r, Border::Reflect);
    b.d.par_iter_mut().zip(&mut a.d).for_each(|(s, m)| {
        let v = (*s - *m * *m).max(0.0);
        let k = v / (v + eps);
        *s = *m - k * *m;
        *m = k;
    });
    let mut a = box_mean(&a, r, Border::Reflect);
    let b = box_mean(&b, r, Border::Reflect);
    a.d.par_iter_mut().zip(&b.d).zip(&p.d).for_each(|((a, b), p)| *a = *a * p + b);
    a
}

/// Takes the colour noise off; luminance is kept. Deep shadows use a wider filter.
pub fn chroma_denoise(mut s: Img, px_per_um: f64, lv: Levels, nz: Noise) -> Img {
    let (r, e, y50) = (radius(CHROMA_UM, px_per_um), nz.e as f32, lv.y50 as f32);
    let p = planes(&s, e);
    let out: Vec<Img> = p.iter().zip(nz.n).map(|(p, n)| {
        let mut a = self_guided(p, r, (CHROMA_K * n).powi(2).max(1e-8) as f32);
        let b = self_guided(p, 2 * r, (1.5 * CHROMA_K * n).powi(2).max(1e-8) as f32);
        a.d.par_iter_mut().zip(&b.d).zip(s.d.par_chunks_exact(3)).for_each(|((a, b), p)| { let w = ((lum(p).max(1e-5) / y50).qlog10() + 1.0).clamp(0.0, 1.0); *a = w * *a + (1.0 - w) * b });
        a
    }).collect();
    s.d.par_chunks_exact_mut(3).zip(&out[0].d).zip(&out[1].d).for_each(|((p, u), v)| {
        let (kr, kb) = (cf_core::fast::exp10(*u), cf_core::fast::exp10(*v));
        let g = (lum(p) + e) / (LUM[0] * kr + LUM[1] + LUM[2] * kb);
        p.copy_from_slice(&[(g * kr - e).max(0.0), (g - e).max(0.0), (g * kb - e).max(0.0)]);
    });
    s
}

/// The frame's range of scene light, log10, and the floor below which it is grain.
pub fn contrast_range(s: &Img) -> [f64; 3] {
    let y = lum_img(s);
    let fl = (RANGE_FLOOR * percentile(&y.d, 50.0)).max(1e-6);
    let (my, mx) = (y.h / 10, y.w / 10);
    let l = y.crop(my, mx, y.h - 2 * my, y.w - 2 * mx).map(|v| (v as f64).max(fl).qlog10() as f32);
    [percentile(&l.d, 1.0), percentile(&l.d, 99.0), fl]
}

fn soft(x: f32) -> f32 {
    let (hi, lo) = (0.94, 0.02);
    (if x > hi { hi + (1.0 - hi) * ((x - hi) / (1.0 - hi)).qtanh() } else if x < lo { lo + lo * ((x - lo) / lo).qtanh() } else { x }).clamp(0.0, 1.0)
}

/// Contrast on lightness only: the frame's own range printed on the full scale, then a little texture and clarity, without halos.
pub fn print_contrast(mut p3: Img, s: &Img, px_per_um: f64, range: [f64; 3]) -> Img {
    let (lo, span, fl) = (range[0] as f32, (range[1] - range[0]).max(RANGE_MIN) as f32, range[2].max(1e-6) as f32);
    let l = lum_img(s).map(|y| soft((y.max(fl).qlog10() - lo) / span));
    let [a, b, c] = [(0, 0.004), (1, 0.010), (2, 0.025)].map(|(i, eps)| self_guided(&l, radius(DETAIL_UM[i], px_per_um), eps));
    p3.d.par_chunks_exact_mut(3).enumerate().for_each(|(i, p)| {
        let (g2, g6, g24) = (a.d[i], b.d[i], c.d[i]);
        let gate = ((g24 - 0.015) / 0.035).clamp(0.0, 1.0);
        let l = (l.d[i] + gate * ((DETAIL_GAIN[1] - 1.0) * (g6 - g24) + (DETAIL_GAIN[0] - 1.0) * (g2 - g6))).clamp(0.0, 1.0);
        let to = if l > 0.08 { ((l + 0.16) / 1.16).powi(3) } else { l / 9.033 };
        let y = lum(p).max(0.0);
        let k = if y > 1e-6 { to / y } else { 0.0 };
        let top = (p[0].max(p[1]).max(p[2]) * k).max(1.0);
        p.iter_mut().for_each(|v| *v = (*v * k / top).clamp(0.0, 1.0));
    });
    p3
}
