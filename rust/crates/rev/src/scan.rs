//! A camera photo of film as a densitometer: what the light, its unevenness and the blank film read, so that every pixel becomes a
//! density above film base. The roll is the reference: a frame of blank film, frames of the bare light, or its sprocket holes.
use cf_core::fast::Fast;
use crate::frame;
use cf_core::cfb::{self, Cfb};
use cf_core::color::V3;
use cf_core::morph::{erode, grow, rotate, shift_x, Regions, Shape};
use cf_core::ops::{fit_side, gaussian, percentile, resize_area, resize_linear, Border};
use cf_core::solve::{line, lstsq, median};
use cf_core::Img;
use cf_raw::camera::native;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

// tolerances, log10 unless said otherwise; all assumptions, set on the rolls 2.0 was made with
const LIGHT_TOL: f64 = 0.2;
const LIGHT_HP: f64 = 0.012;
const LIGHT_HUE: f64 = 0.02;
const LIGHT_AGREE: f64 = 0.03;
const FLAT_SIGMA: f64 = 0.02;
const FLAT_SIDE: usize = 192;
const BASE_RANK: usize = 80;
const BASE_HP: f64 = 0.012;
const BASE_AGREE: f64 = 0.06;
const BASE_SIDE: usize = 800;
const BASE_TRIM: f64 = 0.03;
const FIELD_FRAMES: usize = 8;
const ROLL_MAX: usize = 40;
pub const SIDE: usize = 900;

pub type Status<'a> = &'a (dyn Fn(&str, &str) + Sync);

/// How to even out the light.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fix {
    Auto,
    On,
    Off,
}

impl Fix {
    pub fn read(v: &Value) -> Fix {
        match v["light_fix"].as_str() { Some("off") => Fix::Off, Some("on") => Fix::On, _ => Fix::Auto }
    }
}

fn green(x: &Img) -> Img {
    x.plane(1)
}

fn logs(x: &Img) -> Img {
    x.map(|v| v.max(1e-6).qlog10())
}

fn std(v: &[f32]) -> f64 {
    let n = v.len() as f64;
    let m = v.iter().map(|&v| v as f64).sum::<f64>() / n;
    (v.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n).sqrt()
}

/// The middle of a picture, 1/k cut from each side.
fn middle(x: &Img, k: usize) -> Img {
    let ((a, b), (c, d)) = (crate::tri::inside(x.h, k), crate::tri::inside(x.w, k));
    x.crop(a, c, b - a, d - c)
}

fn med3(px: &[[f32; 3]]) -> V3 {
    std::array::from_fn(|c| percentile(&px.iter().map(|p| p[c]).collect::<Vec<_>>(), 50.0))
}

fn pick(x: &Img, on: impl Fn(usize) -> bool) -> Vec<[f32; 3]> {
    x.d.chunks_exact(3).enumerate().filter(|(i, _)| on(*i)).map(|(_, p)| [p[0], p[1], p[2]]).collect()
}

/// A sprocket hole: the bare light's colour there and its place, -1..1 both ways.
#[derive(Clone, Debug)]
struct Hole {
    rgb: V3,
    x: f64,
    y: f64,
}

/// Bright compact places well above the film; none when there are fewer than four.
fn find_holes(s: &Img) -> Vec<Hole> {
    let g = green(s);
    let top = percentile(&g.d, 99.95);
    if top < 3.0 * percentile(&g.d, 50.0) { return vec![] }
    let m = erode(&g.map(|v| (v as f64 > 0.6 * top) as u8 as f32), &Shape::rect(2, 2));
    let r = Regions::new(&m.d.iter().map(|&v| v > 0.5).collect::<Vec<_>>(), s.h, s.w);
    let px = (s.h * s.w) as f64;
    let mut sum = vec![[0f64; 3]; r.n];
    r.label.iter().zip(s.d.chunks_exact(3)).for_each(|(&l, p)| (0..3).for_each(|c| sum[l as usize][c] += p[c] as f64));
    let o: Vec<Hole> = r.stats(s.w).iter().zip(&sum).skip(1).filter(|(a, _)| (a.area as f64) > px * 2e-5 && (a.area as f64) < px * 4e-3).map(|(a, t)| Hole { rgb: t.map(|v| v / a.area as f64), x: a.cx / (s.w - 1) as f64 * 2.0 - 1.0, y: a.cy / (s.h - 1) as f64 * 2.0 - 1.0 }).collect();
    if o.len() >= 4 { o } else { vec![] }
}

fn terms(x: f64, y: f64) -> [f64; 4] {
    [x, y, x * x, x * y]
}

fn unit(i: usize, n: usize) -> f64 {
    i as f64 / (n.max(2) - 1) as f64 * 2.0 - 1.0
}

/// The light over the frame against its centre: a smooth polynomial, or a small measured picture of it.
#[derive(Clone, Debug)]
pub enum Field {
    Poly([f64; 4]),
    Flat(Img),
}

impl Field {
    fn rows(&self, h: usize, w: usize) -> Box<dyn Fn(usize) -> Vec<[f32; 3]> + Sync + '_> {
        match self {
            Field::Poly(k) => Box::new(move |y| (0..w).map(|x| [terms(unit(x, w), unit(y, h)).iter().zip(k).map(|(a, b)| a * b).sum::<f64>().qexp() as f32; 3]).collect()),
            Field::Flat(f) => {
                let at = move |i: usize, n: usize, t: usize| { let v = ((i as f64 + 0.5) * n as f64 / t as f64 - 0.5).clamp(0.0, (n - 1) as f64); let j = (v as usize).min(n.saturating_sub(2)); (j, (j + 1).min(n - 1), (v - j as f64) as f32) };
                let xs: Vec<_> = (0..w).map(|x| at(x, f.w, w)).collect();
                let c = f.c;
                Box::new(move |y| {
                    let (a, b, t) = at(y, f.h, h);
                    let (p, q) = (f.row(a), f.row(b));
                    xs.iter().map(|&(i, j, u)| std::array::from_fn(|k| { let k = k.min(c - 1); (p[i * c + k] * (1.0 - u) + p[j * c + k] * u) * (1.0 - t) + (q[i * c + k] * (1.0 - u) + q[j * c + k] * u) * t })).collect()
                })
            }
        }
    }
}

/// How to read one frame.
#[derive(Clone, Debug)]
pub struct Cal {
    pub light: V3,
    /// Blank film against the light.
    pub base_t: V3,
    pub field: Field,
    /// From the roll's own blank film.
    pub measured: bool,
    /// Tilt of the film on the sensor, degrees.
    pub skew: f64,
    pub source: String,
}

impl Cal {
    /// Density above film base, per camera channel.
    pub fn density(&self, rgb: &Img) -> Img {
        let b: [f32; 3] = std::array::from_fn(|c| self.light[c] as f32 * self.base_t[c] as f32);
        let mut o = rgb.clone();
        let (rows, w) = (self.field.rows(rgb.h, rgb.w), rgb.w * 3);
        o.d.par_chunks_mut(w).enumerate().for_each(|(y, r)| r.chunks_exact_mut(3).zip(rows(y)).for_each(|(p, f)| (0..3).for_each(|c| p[c] = -(p[c].max(1e-6) / (b[c] * f[c])).qlog10())));
        o
    }
}

/// Share of light through the film at each pixel of a small picture.
fn through(s: &Img, light: V3, field: &Field) -> Img {
    let mut o = s.clone();
    let (rows, w) = (field.rows(s.h, s.w), s.w * 3);
    o.d.par_chunks_mut(w).enumerate().for_each(|(y, r)| r.chunks_exact_mut(3).zip(rows(y)).for_each(|(p, f)| (0..3).for_each(|c| p[c] /= light[c] as f32 * f[c])));
    o
}

/// A frame read by its own sprocket holes.
#[derive(Clone, Debug)]
struct ByHoles {
    light: V3,
    field: [f64; 4],
    base_t: Option<V3>,
    rms: f64,
}

fn by_holes(s: &Img, holes: &[Hole]) -> ByHoles {
    let n = holes.len();
    let span = |f: fn(&Hole) -> f64| { let v: Vec<f64> = holes.iter().map(f).collect(); v.iter().copied().fold(f64::MIN, f64::max) - v.iter().copied().fold(f64::MAX, f64::min) > 0.2 };
    let (sx, sy) = (span(|h| h.x), span(|h| h.y));
    let used: Vec<usize> = [sx, sy, sx, sx && sy].iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i).collect();
    let b: Vec<f64> = (0..3 * n).map(|i| holes[i % n].rgb[i / n].max(1e-12).qln()).collect();
    let mut a: Vec<Vec<f64>> = (0..3).map(|c| (0..3 * n).map(|i| (i / n == c) as u8 as f64).collect()).collect();
    a.extend(used.iter().map(|&j| (0..3 * n).map(|i| terms(holes[i % n].x, holes[i % n].y)[j]).collect::<Vec<_>>()));
    let x = lstsq(a.clone(), &b);
    let rms = ((0..3 * n).map(|i| (a.iter().zip(&x).map(|(c, k)| c[i] * k).sum::<f64>() - b[i]).powi(2)).sum::<f64>() / (3 * n) as f64).sqrt();
    let mut field = [0.0; 4];
    used.iter().zip(&x[3..]).for_each(|(&j, v)| field[j] = *v);
    let light = [x[0].qexp(), x[1].qexp(), x[2].qexp()];
    // base and fog: the never exposed film in a ring around the holes
    let t = through(s, light, &Field::Poly(field));
    let m = ((s.h.max(s.w) as f64 * 0.012) as usize).max(3);
    let hole: Vec<bool> = t.d.chunks_exact(3).map(|p| p[1] >= 0.6).collect();
    let (near, far) = (grow(&hole, s.h, s.w, &Shape::rect(m, m)), grow(&hole, s.h, s.w, &Shape::rect(3 * m, 3 * m)));
    let ring = pick(&t, |i| far[i] && !near[i]);
    ByHoles { light, field, base_t: (ring.len() > 100).then(|| med3(&ring)), rms }
}

/// Base and fog as the clearest film of a picture; what is brighter than film does not count.
fn clearest(t: &Img) -> Option<V3> {
    let m = ((t.h.max(t.w) as f64 * 0.012) as usize).max(3);
    let near = grow(&t.d.chunks_exact(3).map(|p| p[1] >= 0.6).collect::<Vec<_>>(), t.h, t.w, &Shape::rect(m, m));
    let s: Vec<f32> = t.d.chunks_exact(3).map(|p| p.iter().map(|v| v.max(1e-6).qlog10()).sum()).collect();
    let mut film: Vec<bool> = near.iter().map(|v| !v).collect();
    let mut b = None;
    for _ in 0..2 {
        let v: Vec<f32> = s.iter().zip(&film).filter(|(_, f)| **f).map(|(v, _)| *v).collect();
        if (v.len() as f64) < 0.2 * film.len() as f64 { return None }
        let top = percentile(&v, 99.7) as f32;
        let q = med3(&pick(t, |i| film[i] && s[i] >= top));
        film.iter_mut().zip(t.d.chunks_exact(3)).for_each(|(f, p)| *f &= (p[1] as f64) < 1.4 * q[1]);
        b = Some(q);
    }
    b
}

/// No picture, one colour: the bare light.
fn is_light(s: &Img) -> bool {
    let l = logs(s);
    let g = green(&l);
    let b = gaussian(&g, l.h.max(l.w) as f64 * 0.04, Border::Reflect101);
    let hp = Img { h: g.h, w: g.w, c: 1, d: g.d.iter().zip(&b.d).map(|(a, b)| a - b).collect() };
    let hue = |c: usize| std(&middle(&l, 6).d.chunks_exact(3).map(|p| p[c] - p[1]).collect::<Vec<_>>());
    std(&middle(&hp, 6).d) < LIGHT_HP && hue(0) < LIGHT_HUE && hue(2) < LIGHT_HUE
}

/// First column of film past the opaque holder at the left, or 0.
fn holder_left(s: &Img) -> usize {
    let m: Vec<f32> = (0..s.w).map(|x| percentile(&(s.h * 3 / 8..s.h * 5 / 8).map(|y| s.at(y, x, 1)).collect::<Vec<_>>(), 50.0) as f32).collect();
    let t = 0.03 * percentile(&m, 90.0);
    m.iter().position(|&v| v as f64 > t).unwrap_or(0)
}

fn hole_mask(s: &Img, reach: f64) -> Vec<bool> {
    let g = green(s);
    let t = 0.4 * percentile(&g.d, 99.5);
    let r = (reach * g.h.max(g.w) as f64).round_ties_even() as usize;
    grow(&g.d.iter().map(|&v| v as f64 > t).collect::<Vec<_>>(), g.h, g.w, &Shape::rect(r, r))
}

/// Blank film: sprocket holes, no picture, as clear as its rebate.
fn is_blank(s: &Img) -> bool {
    if find_holes(s).is_empty() { return false }
    let l = logs(s);
    let g = green(&l);
    let b = gaussian(&g, s.w as f64 * 0.04, Border::Reflect101);
    let hp = Img { h: g.h, w: g.w, c: 1, d: g.d.iter().zip(&b.d).map(|(a, b)| a - b).collect() };
    if std(&middle(&hp, 4).d) > BASE_HP { return false }
    let (far, near) = (hole_mask(s, 0.02), hole_mask(s, 0.008));
    let (a, z) = crate::tri::inside(s.w, 4);
    let ring = pick(&l, |i| far[i] && !near[i] && (a..z).contains(&(i % s.w)));
    if ring.len() <= 50 { return false }
    let (r, c) = (med3(&ring), med3(&pick(&middle(&l, 4), |_| true)));
    (0..3).all(|k| (r[k] - c[k]).abs() < BASE_AGREE)
}

/// How strongly the measured unevenness of the light shows on a film frame: 1 as on the bare light, 0 not at all.
fn flat_strength(s: &Img, flat: &Img) -> f64 {
    let s = fit_side(s, 300);
    let px = s.d.chunks_exact(3);
    let ok: Vec<bool> = px.clone().map(|p| p.iter().all(|v| *v > 1e-5)).collect();
    let g: Vec<f32> = px.map(|p| p.iter().map(|v| v.max(1e-6).qlog10()).sum::<f32>() / 3.0).collect();
    let m = if ok.iter().any(|v| *v) { percentile(&g.iter().zip(&ok).filter(|(_, o)| **o).map(|(v, _)| *v).collect::<Vec<_>>(), 50.0) as f32 } else { 0.0 };
    let g = Img { h: s.h, w: s.w, c: 1, d: g.iter().zip(&ok).map(|(v, o)| if *o { *v } else { m }).collect() };
    let sigma = 25.0 / 300.0 * s.h.max(s.w) as f64;
    let hp = |x: &Img| { let b = gaussian(x, sigma, Border::Reflect101); x.d.iter().zip(&b.d).map(|(a, b)| (a - b) as f64).collect::<Vec<_>>() };
    let (f, g) = (hp(&logs(&resize_area(flat, s.h, s.w))), hp(&g));
    let (mut a, mut b, mut n) = (0.0, 0.0, 0);
    for ((f, g), o) in f.iter().zip(&g).zip(&ok) { if *o && f.abs() > 0.01 { a += g * f; b += f * f; n += 1 } }
    if n < 50 { 0.0 } else { (a / b).clamp(0.0, 1.25) }
}

/// The roll's frames of the bare light.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Lights {
    /// every such frame, and those that agree and were used
    all: Vec<String>,
    used: Vec<String>,
    per_s: V3,
    base_t: V3,
    strength: f64,
    bases: usize,
    #[serde(skip)]
    flat: Img,
}

/// The roll's frame of blank film, with what is under its holes filled in and its right side continued.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Blank {
    name: String,
    x0: usize,
    exposure: f64,
    light: V3,
    #[serde(skip)]
    log_b: Img,
}

/// What the frames of one camera setting say where the roll has no better reference.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Setting {
    iso: Option<u32>,
    exposure: f64,
    light: V3,
    base_t: V3,
    frames: Vec<String>,
    field: Option<[f64; 4]>,
    field_frames: usize,
}

/// Everything the roll says about its light and film base.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Reference {
    lights: Option<Lights>,
    blank: Option<Blank>,
    settings: Vec<Setting>,
    light_names: Vec<String>,
}

/// One frame of the roll, small.
struct Look {
    name: String,
    model: String,
    iso: Option<u32>,
    exposure: f64,
    light: bool,
    s400: Img,
    /// kept for frames of the bare light and of blank film
    s800: Option<Img>,
    s192: Option<Img>,
    holes: Option<ByHoles>,
    mid: Option<Img>,
}

/// The scans beside this one: the same kind of raw file in the same folder.
pub fn roll_files(path: &Path) -> Vec<PathBuf> {
    let ext = path.extension().map(|e| e.to_ascii_lowercase());
    let mut v: Vec<PathBuf> = path.parent().and_then(|p| std::fs::read_dir(p).ok()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e.to_ascii_lowercase()) == ext && p.is_file()).collect();
    v.sort();
    v
}

fn digits(name: &str) -> f64 {
    let stem = name.rsplit_once('.').map_or(name, |p| p.0);
    stem.chars().filter(char::is_ascii_digit).collect::<String>().parse().unwrap_or(0.0)
}

/// Reads every frame of the roll once. Unreadable files are left out.
fn look(files: &[PathBuf], status: Status) -> Vec<Look> {
    let (done, every) = (AtomicUsize::new(0), files.len().div_ceil(80).max(1));
    files.chunks(4).enumerate().flat_map(|(c, part)| part.par_iter().enumerate().filter_map(|(k, f)| {
        let r = native(f, None).ok();
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        status("input", &format!("Reading the roll's light and film base ({n}/{})", files.len()));
        let r = r?;
        let s400 = fit_side(&r.rgb, 400);
        let light = is_light(&s400);
        let keep = light || is_blank(&s400);
        let s1600 = fit_side(&r.rgb, 1600);
        let holes = find_holes(&s1600);
        Some(Look { name: f.file_name()?.to_string_lossy().into_owned(), model: r.model.clone(), iso: r.iso, exposure: r.exposure_s.unwrap_or(1.0), light, s800: keep.then(|| fit_side(&r.rgb, BASE_SIDE)), s192: light.then(|| fit_side(&r.rgb, FLAT_SIDE)), holes: (!holes.is_empty()).then(|| by_holes(&s1600, &holes)), mid: ((c * 4 + k) % every == 0).then(|| fit_side(&r.rgb, SIDE)), s400 })
    }).collect::<Vec<_>>()).collect()
}

fn lights(all: &[Look]) -> Option<Lights> {
    let (on, films): (Vec<&Look>, Vec<&Look>) = all.iter().partition(|l| l.light);
    if on.is_empty() { return None }
    let shape: Vec<Vec<f64>> = on.iter().map(|l| {
        let m = crate::tri::mean_img(&l.s400).map(|v| v.max(1e-6).qlog10());
        let v: Vec<f64> = middle(&gaussian(&m, m.h.max(m.w) as f64 * FLAT_SIGMA, Border::Reflect101), 6).d.iter().map(|&v| v as f64).collect();
        let a = v.iter().sum::<f64>() / v.len() as f64;
        v.iter().map(|v| v - a).collect()
    }).collect();
    let level: Vec<V3> = on.iter().map(|l| { let p = pick(&l.s400.crop(l.s400.h / 2 - 10, l.s400.w / 2 - 10, 20, 20), |_| true); std::array::from_fn(|c| (p.iter().map(|p| p[c] as f64).sum::<f64>() / p.len() as f64 / l.exposure).max(1e-12).qlog10()) }).collect();
    let n = on.len();
    let same = |i: usize, j: usize| i == j || shape[i].len() == shape[j].len() && percentile(&shape[i].iter().zip(&shape[j]).map(|(a, b)| (a - b).abs() as f32).collect::<Vec<_>>(), 99.0) < LIGHT_AGREE && (0..3).all(|c| (level[i][c] - level[j][c]).abs() < LIGHT_AGREE);
    // the largest group that agrees, nearest to the pictures in the order of shooting
    let mid = if films.is_empty() { 0.0 } else { median(&films.iter().map(|f| digits(&f.name)).collect::<Vec<_>>()) };
    let score = |i: usize| ((0..n).filter(|&j| same(i, j)).count(), -(digits(&on[i].name) - mid).abs());
    let best = (1..n).fold(0, |b, i| if score(i) > score(b) { i } else { b });
    let group: Vec<&Look> = (0..n).filter(|&i| same(best, i)).map(|i| on[i]).collect();
    let first = group[0].s192.as_ref()?;
    let mut acc = Img::new(first.h, first.w, 3);
    let mut count = 0.0;
    for l in &group { let s = l.s192.as_ref()?; if (s.h, s.w) == (acc.h, acc.w) { acc.d.iter_mut().zip(&s.d).for_each(|(a, v)| *a += v / l.exposure as f32); count += 1.0 } }
    let sm = gaussian(&acc.map(|v| v / count), FLAT_SIGMA * FLAT_SIDE as f64, Border::Reflect);
    let p = pick(&sm.crop(sm.h / 2 - 2, sm.w / 2 - 2, 5, 5), |_| true);
    let per_s: V3 = std::array::from_fn(|c| p.iter().map(|p| p[c] as f64).sum::<f64>() / p.len() as f64);
    let centre = (per_s.iter().sum::<f64>() / 3.0) as f32;
    let flat = crate::tri::mean_img(&sm).map(|v| v / centre);
    let strength = if films.is_empty() { 1.0 } else { crate::film::round(median(&films.iter().map(|f| flat_strength(&f.s400, &flat)).collect::<Vec<_>>()), 3) };
    let field = Field::Flat(flat.clone());
    let mut bases: Vec<V3> = films.par_iter().filter_map(|f| clearest(&through(&f.s400, per_s.map(|v| v * f.exposure), &field))).filter(|b| b.iter().all(|v| *v < 1.2)).collect();
    if bases.is_empty() { return None }
    bases.sort_by(|a, b| a.iter().product::<f64>().total_cmp(&b.iter().product()));
    let base_t = bases[(bases.len() * BASE_RANK / 100).min(bases.len() - 1)];
    Some(Lights { all: on.iter().map(|l| l.name.clone()).collect(), used: group.iter().map(|l| l.name.clone()).collect(), per_s, base_t, strength, bases: bases.len(), flat })
}

fn blank(all: &[Look], lt: Option<&Lights>) -> Option<Blank> {
    let clear = |l: &Look| { let s = l.s800.as_ref().unwrap(); percentile(&middle(&green(s), 3).d, 50.0) / l.exposure };
    let l = all.iter().filter(|l| !l.light && l.s800.is_some()).fold(None, |b: Option<&Look>, l| if b.is_none_or(|b| clear(l) > clear(b)) { Some(l) } else { b })?;
    let s = l.s800.as_ref()?;
    let (h, w) = (s.h, s.w);
    let x0 = holder_left(s);
    let a = logs(s);
    let holes = hole_mask(s, 0.012);
    let on = Img { h, w, c: 1, d: (0..h * w).map(|i| (!holes[i] && i % w >= x0 + 6) as u8 as f32).collect() };
    let blur = |sigma: f64| {
        let d = gaussian(&on, sigma, Border::Reflect101);
        let mut v = a.clone();
        v.d.chunks_exact_mut(3).zip(&on.d).for_each(|(p, k)| p.iter_mut().for_each(|v| *v *= k));
        let mut v = gaussian(&v, sigma, Border::Reflect101);
        v.d.chunks_exact_mut(3).zip(&d.d).for_each(|(p, k)| p.iter_mut().for_each(|v| *v /= k.max(1e-6)));
        (v, d)
    };
    let ((mut b, d), (wide, _)) = (blur(5.0), blur(25.0));
    b.d.chunks_exact_mut(3).zip(wide.d.chunks_exact(3)).zip(&d.d).for_each(|((p, q), d)| { let m = (d * 4.0).clamp(0.0, 1.0); (0..3).for_each(|c| p[c] = m * p[c] + (1.0 - m) * q[c]) });
    let full = w + w / 5;
    let mut out = shift_x(&b, 0, full);
    // past the blank frame's right border: the bare light's shape, as strongly as it shows through film, joined at the seam
    if let Some(ls) = lt.and_then(|t| all.iter().find(|l| Some(&l.name) == t.used.first())).and_then(|l| l.s800.as_ref()).filter(|s| s.h == h) {
        let m = crate::tri::mean_img(&logs(ls));
        let e = shift_x(&gaussian(&m, 3.0, Border::Reflect101), x0 as isize - holder_left(ls) as isize, full);
        let (r0, r1) = crate::tri::inside(h, 6);
        let c0 = (w as f64 * 0.6) as usize;
        let reg = |x: &dyn Fn(usize, usize) -> f64| -> Vec<f64> { (r0..r1).flat_map(|y| (c0..w - 2).map(move |c| (y, c))).map(|(y, c)| x(y, c)).collect() };
        let (x, y) = (reg(&|y, c| e.at(y, c, 0) as f64), reg(&|y, c| (0..3).map(|k| b.at(y, c, k) as f64).sum::<f64>() / 3.0));
        let mx = x.iter().sum::<f64>() / x.len() as f64;
        let lobe = line(&x, &y).0.clamp(0.0, 1.0) as f32;
        let (q0, q1) = crate::tri::inside(h, 4);
        let edge = (w / 2..full).find(|&c| (q0..q1).map(|y| e.at(y, c, 0) as f64).fold(f64::MAX, f64::min) < mx - 0.3).unwrap_or(w / 2);
        let last = if edge > w / 2 { edge - 6 } else { full - 1 };
        for y in 0..h {
            let seam = |x: &Img, k: usize| (w - 6..w - 2).map(|c| x.at(y, c, k)).sum::<f32>() / 4.0;
            let (s, es) = ([0, 1, 2].map(|k| seam(&b, k)), (w - 6..w - 2).map(|c| e.at(y, c.min(last), 0)).sum::<f32>() / 4.0);
            for c in w - 2..full { for k in 0..3 { out.d[(y * full + c) * 3 + k] = s[k] + lobe * (e.at(y, c.min(last), 0) - es) } }
        }
    }
    let found = find_holes(s);
    let mut mid: Vec<&Hole> = found.iter().filter(|h| h.x.abs() < 0.5).collect();
    if mid.is_empty() { mid = found.iter().collect() }
    if mid.is_empty() { return None }
    Some(Blank { name: l.name.clone(), x0, exposure: l.exposure, light: std::array::from_fn(|c| median(&mid.iter().map(|h| h.rgb[c]).collect::<Vec<_>>())), log_b: out })
}

fn settings(all: &[Look]) -> Vec<Setting> {
    let mut o: Vec<Setting> = vec![];
    for l in all {
        if o.iter().any(|s| (s.iso, s.exposure) == (l.iso, l.exposure)) { continue }
        let same = || all.iter().filter(|k| (k.iso, k.exposure) == (l.iso, l.exposure));
        let cals: Vec<(&Look, &ByHoles, V3)> = same().filter_map(|k| { let c = k.holes.as_ref()?; Some((k, c, c.base_t.filter(|_| c.rms < 0.05)?)) }).take(5).collect();
        if cals.is_empty() { continue }
        let plain: Vec<&Look> = same().filter(|k| !k.light && find_holes(&k.s400).is_empty()).collect();
        let mut field = None;
        if plain.len() >= FIELD_FRAMES && plain.iter().all(|k| (k.s400.h, k.s400.w) == (plain[0].s400.h, plain[0].s400.w)) {
            // scenes change and the light stays: the median over the roll is the light. Only its lopsided part is used, since the lens's
            // own fall-off belongs to the pictures
            let (h, w) = (plain[0].s400.h, plain[0].s400.w);
            let m: Vec<Img> = plain.iter().map(|k| crate::tri::mean_img(&k.s400).map(|v| v.max(1e-6).qln())).collect();
            let med: Vec<f64> = (0..h * w).into_par_iter().map(|i| median(&m.iter().map(|m| m.d[i] as f64).collect::<Vec<_>>())).collect();
            let at = |i: usize| terms(unit(i % w, w), unit(i / w, h));
            let mut a = vec![vec![1.0; h * w]];
            a.extend((0..4).map(|j| (0..h * w).map(|i| at(i)[j]).collect::<Vec<_>>()));
            let k = lstsq(a, &med);
            field = Some([k[1], k[2], 0.0, k[4]]);
        }
        o.push(Setting { iso: l.iso, exposure: l.exposure, light: std::array::from_fn(|c| median(&cals.iter().map(|k| k.1.light[c]).collect::<Vec<_>>())), base_t: std::array::from_fn(|c| median(&cals.iter().map(|k| k.2[c]).collect::<Vec<_>>())), frames: cals.iter().map(|k| k.0.name.clone()).collect(), field, field_frames: plain.len() });
    }
    o
}

impl Reference {
    fn new(all: &[Look]) -> Reference {
        let lt = lights(all);
        Reference { blank: blank(all, lt.as_ref()), lights: lt, settings: settings(all), light_names: all.iter().filter(|l| l.light).map(|l| l.name.clone()).collect() }
    }

    /// Frames without a picture.
    fn skips(&self, name: &str) -> bool {
        self.light_names.iter().any(|n| n == name) || self.blank.as_ref().is_some_and(|b| b.name == name)
    }

    fn save(&self, file: &Path, key: &Value) -> std::io::Result<()> {
        let mut a = vec![];
        if let Some(l) = &self.lights { a.push(("flat", &l.flat)) }
        if let Some(b) = &self.blank { a.push(("blank", &b.log_b)) }
        cfb::write(file, &json!({"key": key, "reference": self}), &a)
    }

    fn load(file: &Path, key: &Value) -> Option<Reference> {
        let c = Cfb::open(file).ok().filter(|c| &c.meta["key"] == key)?;
        let mut r: Reference = serde_json::from_value(c.meta["reference"].clone()).ok()?;
        if let Some(l) = &mut r.lights { l.flat = c.img("flat").ok()? }
        if let Some(b) = &mut r.blank { b.log_b = c.img("blank").ok()? }
        Some(r)
    }

    /// From the roll's blank film: moved to this frame's holder edge, scaled by shutter time, trimmed on the frame's own rebate.
    fn from_blank(&self, b: &Blank, s: &Img, exposure: f64) -> Cal {
        let (h, w) = (s.h, s.w);
        let left = holder_left(s);
        let sh = if left > 0 && b.x0 > 0 { left as isize - b.x0 as isize } else { 0 };
        let t = (exposure / b.exposure).qlog10() as f32;
        let mut m = shift_x(&b.log_b, sh, w).map(|v| v + t);
        if m.h != h { m = resize_linear(&m, h, w) }
        let (far, near) = (hole_mask(s, 0.022), hole_mask(s, 0.008));
        let mut off = logs(s);
        off.d.iter_mut().zip(&m.d).for_each(|(a, b)| *a -= b);
        let ring = pick(&off, |i| far[i] && !near[i] && i % w >= left + 12);
        let trim = Some(med3(&ring)).filter(|t| ring.len() > 200 && t.iter().all(|v| v.abs() < BASE_TRIM)).unwrap_or_default();
        m.each_px(|p| (0..3).for_each(|c| p[c] = cf_core::fast::exp10(p[c] + trim[c] as f32)));
        let c = pick(&m.crop(h / 2 - 4, w / 2 - 4, 9, 9), |_| true);
        let c: V3 = std::array::from_fn(|k| c.iter().map(|p| p[k] as f64).sum::<f64>() / c.len() as f64);
        let light = b.light.map(|v| v * exposure / b.exposure);
        m.each_px(|p| (0..3).for_each(|k| p[k] /= c[k] as f32));
        // tilt of the rows of holes, seen with the picture's true proportions
        let holes = find_holes(s);
        let (mut sum, mut n) = (0.0, 0.0);
        for top in [true, false] {
            let p: Vec<&Hole> = holes.iter().filter(|q| if top { q.y < 0.0 } else { q.y > 0.0 }).collect();
            let x: Vec<f64> = p.iter().map(|q| q.x * w as f64 / h as f64).collect();
            if p.len() >= 3 && x.iter().copied().fold(f64::MIN, f64::max) - x.iter().copied().fold(f64::MAX, f64::min) > 0.5 {
                sum += line(&x, &p.iter().map(|q| q.y).collect::<Vec<_>>()).0.atan().to_degrees() * p.len() as f64;
                n += p.len() as f64;
            }
        }
        let skew = if n > 0.0 { crate::film::round(sum / n, 3) } else { 0.0 };
        Cal { light, base_t: std::array::from_fn(|k| c[k] / light[k]), field: Field::Flat(m), measured: true, skew, source: format!("measured: the roll's blank film frame {} (light, unevenness and mask in one), moved with the film holder, trimmed on this frame's rebate", b.name) }
    }

    /// The best reading of a frame that the roll allows. rgb may be a smaller copy.
    pub fn frame(&self, rgb: &Img, iso: Option<u32>, exposure: f64, fix: Fix) -> Result<Cal, String> {
        if let Some(b) = self.blank.as_ref().filter(|_| fix != Fix::Off) {
            return Ok(self.from_blank(b, &resize_to(rgb, BASE_SIDE), exposure));
        }
        let s = fit_side(rgb, 1600);
        let holes = find_holes(&s);
        let own = (!holes.is_empty()).then(|| by_holes(&s, &holes));
        self.by_roll(&s, own.as_ref(), iso, exposure, fix)
    }

    fn by_roll(&self, s: &Img, own: Option<&ByHoles>, iso: Option<u32>, exposure: f64, fix: Fix) -> Result<Cal, String> {
        let set = self.settings.iter().find(|s| (s.iso, s.exposure) == (iso, exposure));
        let cal = |light, base_t, field, source| Cal { light, base_t, field, measured: false, skew: 0.0, source };
        if let Some((o, base)) = own.and_then(|o| Some((o, o.base_t?))) {
            // what looks like holes can be bright picture: then the light read from them is far from the roll's
            let want = self.lights.as_ref().map(|l| l.per_s.map(|v| v * exposure)).or(set.map(|s| s.light));
            if want.is_none_or(|w| (0..3).all(|c| (o.light[c] / w[c]).qlog10().abs() < LIGHT_TOL)) {
                return Ok(cal(o.light, base, Field::Poly(o.field), "this frame's sprocket holes and rebate".into()));
            }
        }
        if let Some(l) = &self.lights {
            let k = match fix { Fix::On => 1.0, Fix::Auto => l.strength, Fix::Off => 0.0 };
            let field = if k > 0.0 { Field::Flat(l.flat.map(|v| v.qpow(k as f32))) } else { Field::Poly([0.0; 4]) };
            return Ok(cal(l.per_s.map(|v| v * exposure), l.base_t, field, format!("roll light frames ({}), scaled by shutter time {exposure} s (assumption: shutter times exact), flat at strength {k:.2}; base: clearest film over {} frames (assumption)", l.used.join(", "), l.bases)));
        }
        if let Some(s) = set {
            let f = s.field.filter(|_| fix == Fix::On);
            let how = if f.is_some() { format!("light field from the median of {} frames without holes", s.field_frames) } else { "flat light field".into() };
            return Ok(cal(s.light, s.base_t, Field::Poly(f.unwrap_or_default()), format!("roll calibration ({}), {how}", s.frames.join(", "))));
        }
        let light: V3 = std::array::from_fn(|c| percentile(&s.d.iter().skip(c).step_by(3).copied().collect::<Vec<_>>(), 99.95).max(1e-6));
        let field = Field::Poly([0.0; 4]);
        let base_t = clearest(&through(s, light, &field)).ok_or("No film could be recognised in this picture")?;
        Ok(cal(light, base_t, field, "this frame's clearest film (no sprocket holes on the roll): assumption".into()))
    }
}

fn resize_to(x: &Img, side: usize) -> Img {
    let long = x.h.max(x.w);
    if long <= side { return x.clone() }
    fit_side(x, side)
}

/// Turned level and cut to its picture.
pub fn level(x: &Img, skew: f64) -> Option<Img> {
    (skew.abs() > 0.1 && skew.abs() < 5.0).then(|| rotate(x, skew, false))
}

fn small_density(r: &Reference, l: &Look, fix: Fix) -> Option<crate::roll::Small> {
    let s = l.mid.as_ref()?;
    let cal = match &r.blank { Some(b) if fix != Fix::Off => r.from_blank(b, &resize_to(s, BASE_SIDE), l.exposure), _ => r.by_roll(s, l.holes.as_ref(), l.iso, l.exposure, fix).ok()? };
    let d = cal.density(s);
    let d = level(&d, cal.skew).unwrap_or(d);
    let d = frame::find(&d, cal.measured).cut(&d);
    let h = ((SIDE * d.h / d.w).max(1), SIDE);
    Some(crate::roll::Small { d: resize_area(&d, h.0, h.1), base_t: cal.base_t, measured: cal.measured })
}

/// What was learnt from a roll's folder: kept in memory by the app and as a small file in the user's cache folder.
pub struct RollData {
    pub key: Value,
    pub reference: Reference,
    pub roll: crate::roll::Roll,
}

/// The folder's state: any change to the scans in it means a new reading.
pub fn roll_key(path: &Path, fix: Fix) -> Value {
    let files: Vec<Value> = roll_files(path).iter().map(|f| { let m = f.metadata().ok(); json!([f.file_name().map(|n| n.to_string_lossy()), m.as_ref().map(|m| m.len()), m.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|t| t.as_secs())]) }).collect();
    json!({"version": 1, "folder": path.parent().map(|p| p.to_string_lossy()), "files": files, "fix": format!("{fix:?}")})
}

fn cache_file(dir: &Path, key: &Value) -> PathBuf {
    // FNV-1a
    let h = key.to_string().bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    dir.join(format!("{h:016x}.cfb"))
}

/// Reads the roll that `path` belongs to, or takes it from the cache folder.
pub fn read_roll(data: &crate::film::Data, path: &Path, fix: Fix, cache: Option<&Path>, status: Status) -> Result<RollData, String> {
    let key = roll_key(path, fix);
    let file = cache.map(|d| cache_file(d, &key));
    if let Some(f) = &file {
        if let (Some(reference), Ok(c)) = (Reference::load(f, &key), Cfb::open(f.with_extension("roll"))) {
            if let Ok(roll) = serde_json::from_value(c.meta["roll"].clone()) { return Ok(RollData { key, reference, roll }) }
        }
    }
    let files = roll_files(path);
    let all = look(&files, status);
    if all.is_empty() { return Err("No scan of this roll could be read".into()) }
    status("input", "Measuring the light and the film base");
    let reference = Reference::new(&all);
    let pics: Vec<&Look> = all.iter().filter(|l| l.mid.is_some() && !reference.skips(&l.name)).collect();
    let pics = if pics.is_empty() { all.iter().filter(|l| l.mid.is_some()).collect() } else { pics };
    let n = pics.len().min(ROLL_MAX);
    let mut at: Vec<usize> = (0..n).map(|i| if n < 2 { 0 } else { (i as f64 * (pics.len() - 1) as f64 / (n - 1) as f64).round_ties_even() as usize }).collect();
    at.dedup();
    status("physics", "Reading the roll's greys");
    let small: Vec<_> = at.par_iter().filter_map(|&i| small_density(&reference, pics[i], fix)).collect();
    if small.is_empty() { return Err("No film could be recognised on this roll".into()) }
    // the light and the camera as in 2.0: those of the roll's first picture
    let first = pics[0];
    let cal = match &reference.blank { Some(b) if fix != Fix::Off => reference.from_blank(b, &resize_to(first.mid.as_ref().unwrap(), BASE_SIDE), first.exposure), _ => reference.by_roll(first.mid.as_ref().unwrap(), first.holes.as_ref(), first.iso, first.exposure, fix)? };
    let roll = crate::roll::analyse(data, small, &first.model, cal.light)?;
    if let (Some(f), Some(d)) = (&file, cache) {
        // a cache that cannot be written costs time, not results
        let _ = std::fs::create_dir_all(d).and_then(|_| reference.save(f, &key)).and_then(|_| cfb::write(&f.with_extension("roll"), &json!({"roll": roll}), &[]));
    }
    Ok(RollData { key, reference, roll })
}
