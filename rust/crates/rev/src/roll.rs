//! What a roll tells about itself: the kind of film, where its greys lie at every density, and which film it is.
use cf_core::fast::Fast;
use crate::film::{self, round, Data, FilmId, FALLBACK};
use cf_core::color::V3;
use cf_core::ops;
use cf_core::solve::{fit2, line, median, percentile, Pchip};
use cf_core::Img;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MASK_RATIO: f64 = 0.6;
const BW_RESIDUAL: f64 = 0.05;
const SLIDE_BELOW: f64 = 0.3;
const GREY_SHARE: f64 = 0.8;
/// Green-density bands the greys are read in.
const BANDS: [f64; 19] = [0.02, 0.045, 0.07, 0.1, 0.13, 0.17, 0.21, 0.26, 0.32, 0.39, 0.47, 0.56, 0.66, 0.78, 0.92, 1.08, 1.26, 1.46, 1.7];
const SUN_DEFAULT: V3 = [0.73, 1.0, 1.30];
const VOTE_CAP: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    ColourNegative,
    ClearNegative,
    BwNegative,
    Slide,
}

impl Kind {
    pub fn id(self) -> &'static str {
        match self { Kind::ColourNegative => "colour_negative", Kind::ClearNegative => "clear_negative", Kind::BwNegative => "bw_negative", Kind::Slide => "slide" }
    }

    pub fn parse(s: &str) -> Option<Kind> {
        [Kind::ColourNegative, Kind::ClearNegative, Kind::BwNegative, Kind::Slide].into_iter().find(|k| k.id() == s)
    }

    pub fn is_colour(self) -> bool {
        matches!(self, Kind::ColourNegative | Kind::ClearNegative)
    }
}

/// One frame of the roll, small: densities above its base, and what the base was.
pub struct Small {
    pub d: Img,
    pub base_t: V3,
    pub measured: bool,
}

/// One frame's commonest colour in each density band.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Band {
    pub g: Vec<f64>,
    pub rb: Vec<[f64; 2]>,
    pub n: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Roll {
    pub kind: Kind,
    pub frames: usize,
    pub base_t: V3,
    pub base_measured: bool,
    /// Film base and fog below the measured rebate, for rolls without a blank frame.
    pub d_min: V3,
    pub slide_clear: V3,
    pub base_blue_red: f64,
    pub below_base: f64,
    pub channel_residual: f64,
    pub g: Vec<f64>,
    pub rb: Vec<[f64; 2]>,
    pub bands: Vec<Band>,
    pub sun: V3,
    pub sun_measured: bool,
    pub film: FilmId,
    pub axis: [f64; 2],
}

/// The roll's grey: green density to red and blue density.
#[derive(Clone, Debug, Default)]
pub struct Grey {
    pub gamma: V3,
    pub speed: V3,
    pub rms: f64,
    pub confidence: f64,
    pub coverage: usize,
    pub light_spread: f64,
    pub kink: f64,
    /// green, red, blue
    spline: Option<[Vec<f64>; 3]>,
}

fn pixels(d: &Img, step: usize) -> Vec<[f32; 3]> {
    (0..d.h).step_by(step).flat_map(|y| d.row(y).chunks_exact(3).step_by(step).map(|p| [p[0], p[1], p[2]])).filter(|p| p.iter().all(|v| v.is_finite())).collect()
}

fn inner(d: &Img) -> Img {
    let (a, b) = ((d.h as f64 * 0.03) as usize, (d.w as f64 * 0.03) as usize);
    d.crop(a, b, d.h - 2 * a, d.w - 2 * b)
}

fn col(p: &[[f32; 3]], c: usize) -> Vec<f32> {
    p.iter().map(|p| p[c]).collect()
}

const HIST: usize = 120;

/// Bin of v among n equal bins over lo..hi, as numpy places it.
pub(crate) fn bin(v: f64, lo: f64, hi: f64, n: usize) -> Option<usize> {
    if !(v >= lo && v <= hi) { return None }
    let w = (hi - lo) / n as f64;
    let mut i = (((v - lo) / w) as usize).min(n - 1);
    let edge = |i: usize| lo + i as f64 * w;
    if v < edge(i) && i > 0 { i -= 1 } else if i + 1 < n && v >= edge(i + 1) { i += 1 }
    Some(i)
}

fn hist(v: impl Iterator<Item = f32>, h: &mut [f64; HIST], w: f64) {
    v.for_each(|x| if let Some(i) = bin(x as f64, -0.4, 0.6, HIST) { h[i] += w });
}

/// The middle of the tallest place of a smoothed histogram.
fn peak(h: &[f64; HIST]) -> f64 {
    let at = |i: usize| (i.saturating_sub(4)..(i + 5).min(HIST)).map(|j| h[j] * (1.0 / 9.0)).sum::<f64>();
    let (mut best, mut k) = (f64::MIN, 0);
    for i in 0..HIST { let s = at(i); if s > best + 1e-9 * best.abs() { (best, k) = (s, i) } }
    -0.4 + (k as f64 + 0.5) / 120.0
}

/// The roll's commonest colour in each band; a frame with a lot of one colour has a limited vote.
fn grey_points(px: &[Vec<[f32; 3]>], min: usize) -> (Vec<f64>, Vec<[f64; 2]>, Vec<usize>) {
    let (mut g, mut rb, mut votes) = (vec![], vec![], vec![]);
    for b in BANDS.windows(2) {
        let (lo, hi) = (b[0] as f32, b[1] as f32);
        let ys: Vec<Vec<[f32; 3]>> = px.iter().map(|x| x.iter().filter(|p| p[1] >= lo && p[1] < hi).copied().collect::<Vec<_>>()).filter(|y| y.len() > min).collect();
        if ys.is_empty() { continue }
        let cap = VOTE_CAP * median(&ys.iter().map(|y| y.len() as f64).collect::<Vec<_>>());
        let (mut hr, mut hb, mut s, mut n) = ([0.0; HIST], [0.0; HIST], 0.0, 0.0);
        for y in &ys {
            let w = (y.len() as f64).min(cap) / y.len() as f64;
            hist(y.iter().map(|p| p[0] - p[1]), &mut hr, w);
            hist(y.iter().map(|p| p[2] - p[1]), &mut hb, w);
            s += w * y.iter().map(|p| p[1] as f64).sum::<f64>();
            n += w * y.len() as f64;
        }
        g.push(s / n);
        rb.push([peak(&hr) + s / n, peak(&hb) + s / n]);
        votes.push(ys.len());
    }
    (g, rb, votes)
}

fn frame_bands(px: &[Vec<[f32; 3]>], min: usize) -> Vec<Band> {
    px.par_iter().map(|x| {
        let mut o = Band { g: vec![], rb: vec![], n: vec![] };
        for b in BANDS.windows(2) {
            let y: Vec<_> = x.iter().filter(|p| p[1] >= b[0] as f32 && p[1] < b[1] as f32).collect();
            if y.len() < min { continue }
            let g = ops::percentile(&y.iter().map(|p| p[1]).collect::<Vec<_>>(), 50.0);
            let (mut hr, mut hb) = ([0.0; HIST], [0.0; HIST]);
            hist(y.iter().map(|p| p[0] - p[1]), &mut hr, 1.0);
            hist(y.iter().map(|p| p[2] - p[1]), &mut hb, 1.0);
            o.g.push(round(g, 4));
            o.rb.push([round(peak(&hr) + g, 4), round(peak(&hb) + g, 4)]);
            o.n.push(y.len() as f64);
        }
        o
    }).filter(|b| !b.g.is_empty()).collect()
}

/// How far the film's clearest parts lie below the rebate reading, over the roll.
fn roll_d_min(frames: &[Img]) -> V3 {
    let p: Vec<V3> = frames.iter().filter_map(|d| {
        let (my, mx) = ((d.h / 12).max(1), (d.w / 12).max(1));
        let v = if d.h > 24 && d.w > 24 { pixels(&d.crop(my, mx, d.h - 2 * my, d.w - 2 * mx), 1) } else { pixels(d, 1) };
        (v.len() > 300).then(|| std::array::from_fn(|c| ops::percentile(&col(&v, c), 1.0)))
    }).collect();
    if p.len() < 3 { return [0.0; 3] }
    std::array::from_fn(|c| percentile(&p.iter().map(|v| v[c]).collect::<Vec<_>>(), 20.0).clamp(-0.25, 0.05))
}

/// A frame's densities moved from its own base reading to the roll's.
pub fn reanchor(d: &mut Img, from: V3, to: V3) {
    let k: [f32; 3] = std::array::from_fn(|c| ((to[c] as f32).max(1e-6) / (from[c] as f32).max(1e-6)).qlog10());
    add(d, k);
}

pub fn add(d: &mut Img, k: [f32; 3]) {
    d.each_px(|p| (0..3).for_each(|c| p[c] += k[c]));
}

fn kind_of(frames: &[Img], base: V3) -> (Kind, f64, f64, f64) {
    let (mut below, mut resid) = (vec![], vec![]);
    for d in frames {
        let x = pixels(&inner(d), 3);
        let g: Vec<f64> = x.iter().map(|p| p[1] as f64).collect();
        below.push(g.iter().filter(|&&v| v < -0.05).count() as f64 / g.len() as f64);
        let e: f64 = [0, 2].map(|c| { let y: Vec<f64> = x.iter().map(|p| p[c] as f64).collect(); let (k, b) = line(&g, &y); g.iter().zip(&y).map(|(g, y)| (y - k * g - b).powi(2)).sum::<f64>() }).iter().sum();
        let (n, m) = (g.len() as f64, g.iter().sum::<f64>() / g.len() as f64);
        resid.push((e / (2.0 * n)).sqrt() / (g.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-3));
    }
    let (ratio, below, resid) = (round(base[2] / base[0].max(1e-6), 3), round(median(&below), 4), round(median(&resid), 3));
    let k = if below > SLIDE_BELOW { Kind::Slide } else if resid < BW_RESIDUAL { Kind::BwNegative } else if ratio < MASK_RATIO { Kind::ColourNegative } else { Kind::ClearNegative };
    (k, ratio, below, resid)
}

/// Red and blue density of sunlit white against green, from the roll's densest well-filled bands.
fn sun_ratio(g: &[f64], rb: &[[f64; 2]], votes: &[usize], frames: usize) -> Option<V3> {
    let n = frames as f64;
    let ok: Vec<usize> = (0..g.len()).filter(|&i| { let v = votes[i] as f64; (v >= (0.25 * n).max(3.0) && g[i] > 0.3) || (v >= (0.06 * n).max(2.0) && g[i] > 0.65) }).collect();
    if ok.len() < 2 { return None }
    let top = &ok[ok.len().saturating_sub(3)..];
    let m = |k: usize| median(&top.iter().map(|&i| rb[i][k] / g[i]).collect::<Vec<_>>());
    Some([m(0), 1.0, m(1)])
}

/// Reads the whole roll. light: the bare light as the camera saw it.
pub fn analyse(data: &Data, small: Vec<Small>, model: &str, light: V3) -> Result<Roll, String> {
    let base: V3 = std::array::from_fn(|c| median(&small.iter().map(|s| s.base_t[c]).collect::<Vec<_>>()));
    let n = small.len();
    let base_measured = small.iter().filter(|s| s.measured).count() * 2 > n;
    let mut frames: Vec<Img> = small.into_par_iter().map(|s| { let mut d = inner(&s.d); if !s.measured { reanchor(&mut d, s.base_t, base) } d }).collect();
    let (kind, ratio, below, resid) = kind_of(&frames, base);
    let mut d_min = [0.0; 3];
    if !base_measured && kind.is_colour() {
        d_min = roll_d_min(&frames);
        frames.par_iter_mut().for_each(|d| add(d, d_min.map(|v| -v as f32)));
    }
    let mut clear = [0.0; 3];
    if kind == Kind::Slide {
        let off = base.map(|v| -v.max(1e-6).qlog10() as f32);
        frames.par_iter_mut().for_each(|d| add(d, off));
        let all: Vec<[f32; 3]> = frames.iter().flat_map(|d| pixels(d, 3)).collect();
        clear = std::array::from_fn(|c| ops::percentile(&col(&all, c), 0.1));
        frames.par_iter_mut().for_each(|d| add(d, clear.map(|v| -v as f32)));
    }
    let px: Vec<_> = frames.par_iter().map(|d| pixels(d, 3)).collect();
    drop(frames);
    let (g, rb, votes) = grey_points(&px, 300);
    let bands = if kind.is_colour() { frame_bands(&px, 150) } else { vec![] };
    let sun = sun_ratio(&g, &rb, &votes, n);
    let mid: Vec<usize> = (0..g.len()).filter(|&i| (0.15..=1.25).contains(&g[i])).collect();
    let slopes = (mid.len() >= 3).then(|| [0, 1].map(|k| line(&mid.iter().map(|&i| g[i]).collect::<Vec<_>>(), &mid.iter().map(|&i| rb[i][k]).collect::<Vec<_>>()).0));
    let film = if kind == Kind::ColourNegative {
        let ssf = data.camera(model).0;
        film::identify(data, base, ssf, &data.scan_light(ssf, light), slopes)
    } else {
        FilmId { film_id: FALLBACK.into(), confidence: 0.5, fallback: true, ..Default::default() }
    };
    let axis = data.locus(&film.film_id)?.map(|v| round(v, 4));
    Ok(Roll { kind, frames: n, base_t: base.map(|v| round(v, 4)), base_measured, d_min: d_min.map(|v| round(v, 5)), slide_clear: clear.map(|v| round(v, 4)), base_blue_red: ratio, below_base: below, channel_residual: resid,
        g: g.iter().map(|&v| round(v, 4)).collect(), rb: rb.iter().map(|p| p.map(|v| round(v, 4))).collect(), bands, sun: sun.unwrap_or(SUN_DEFAULT), sun_measured: sun.is_some(), film, axis })
}

fn light_of(g: f64, gamma: f64) -> f64 {
    cf_core::fast::wide::exp10(g / gamma) - 1.0
}

/// A grey curve through the pooled band points.
fn fit_line(r: &Roll, gamma: f64) -> Grey {
    let n2 = [r.sun[0], r.sun[2]];
    let mut g = r.g.clone();
    let mut rb: Vec<[f64; 2]> = g.iter().zip(&r.rb).map(|(g, p)| [0, 1].map(|k| n2[k] * g + GREY_SHARE * (p[k] - n2[k] * g))).collect();
    let top = g.iter().copied().fold(0.5, f64::max);
    for i in 0..5 { let v = top + i as f64 * 0.15; g.push(v); rb.push(n2.map(|n| n * v)) }
    let h: Vec<f64> = g.iter().map(|&g| light_of(g, gamma)).collect();
    let err = |p: [f64; 2], k: usize| h.iter().zip(&rb).map(|(h, r)| p[0].qexp() * (1.0 + p[1].qexp() * h).qlog10() - r[k]).collect::<Vec<_>>();
    let fit = [0, 1].map(|k| fit2(|p| err(p, k), [(gamma * n2[k]).max(0.05).qln(), 0.0], [-30.0; 2], [30.0; 2], Some(0.02)));
    let all: Vec<f64> = [0, 1].iter().flat_map(|&k| err(fit[k], k)).collect();
    let rms = (all.iter().map(|v| v * v).sum::<f64>() / all.len() as f64).sqrt();
    Grey { gamma: [fit[0][0].qexp(), gamma, fit[1][0].qexp()], speed: [fit[0][1].qexp(), 1.0, fit[1][1].qexp()], rms, confidence: round((-0.5 * (rms / 0.045).powi(2)).qexp(), 3), ..Default::default() }
}

/// The film's own grey curve and each frame's light, told apart: the light moves along the line of daylight and lamps, the curve is shared.
fn fit_joint(r: &Roll, gamma: f64) -> Grey {
    let len = r.axis[0].qhypot(r.axis[1]).max(1e-8);
    let axis = r.axis.map(|v| v / len);
    let across = [-axis[1], axis[0]];
    let n2 = [r.sun[0], r.sun[2]];
    let b = &r.bands;
    let all_g: Vec<f64> = b.iter().flat_map(|p| p.g.clone()).collect();
    let top = percentile(&all_g, 95.0).max(0.5);
    let anchors: Vec<f64> = (0..5).map(|i| top + i as f64 * 0.15).collect();
    let mut shift = vec![[0f64; 2]; b.len()];
    let mut out = n2.map(|n| [gamma * n, 1.0]);
    let (mut rb, mut w) = (vec![], vec![]);
    let curve = |o: [f64; 2], h: f64| o[0] * (1.0 + o[1] * h).qlog10();
    for _ in 0..3 {
        (rb, w) = (vec![], vec![]);
        for (p, s) in b.iter().zip(&shift) {
            let q: Vec<f64> = p.n.iter().map(|n| n.min(4000.0).sqrt()).collect();
            let sum = q.iter().sum::<f64>().max(1e-6);
            for i in 0..p.g.len() {
                let fade = p.g[i] / (p.g[i] + 0.04);
                rb.push([0, 1].map(|k| p.rb[i][k] - s[k] * fade));
                w.push(q[i] / sum);
            }
        }
        let mean = (w.iter().sum::<f64>() / w.len() as f64).max(1e-6);
        w.iter_mut().for_each(|v| *v /= mean);
        let pull = 0.75 * (all_g.len() as f64 / 25.0).max(0.5);
        let pts: Vec<(f64, [f64; 2], f64)> = all_g.iter().zip(&rb).zip(&w).map(|((g, r), w)| (light_of(*g, gamma).max(0.0), *r, w.sqrt())).chain(anchors.iter().map(|&g| (light_of(g, gamma), n2.map(|n| n * g), pull.sqrt()))).collect();
        for k in 0..2 {
            let p = fit2(|p| { let o = p.map(f64::exp); pts.iter().map(|(h, r, w)| w * (curve(o, *h) - r[k])).collect() }, out[k].map(|v| v.max(0.05).qln()), [0.10f64.qln(), 0.15f64.qln()], [1.8f64.qln(), 6f64.qln()], Some(0.025));
            out[k] = p.map(f64::exp);
        }
        let raw: Vec<[f64; 2]> = b.iter().map(|p| {
            let d = [0, 1].map(|k| median(&p.g.iter().zip(&p.rb).map(|(g, r)| r[k] - curve(out[k], light_of(*g, gamma).max(0.0))).collect::<Vec<_>>()));
            let (a, o) = ((d[0] * axis[0] + d[1] * axis[1]) * 0.72, (d[0] * across[0] + d[1] * across[1]) * 0.25);
            let (a, o) = (a.clamp(-0.18, 0.18), o.clamp(-0.05, 0.05));
            [0, 1].map(|k| a * axis[k] + o * across[k])
        }).collect();
        let mid = [0, 1].map(|k| median(&raw.iter().map(|v| v[k]).collect::<Vec<_>>()));
        shift = raw.iter().map(|v| [v[0] - mid[0], v[1] - mid[1]]).collect();
    }
    let sq: f64 = all_g.iter().zip(&rb).map(|(g, r)| { let h = light_of(*g, gamma).max(0.0); (0..2).map(|k| (curve(out[k], h) - r[k]).powi(2)).sum::<f64>() }).sum();
    let rms = (sq / (2 * all_g.len()) as f64).sqrt();
    let digit = |g: f64| BANDS.partition_point(|&b| b <= g);
    let mut seen: Vec<usize> = all_g.iter().map(|&g| digit(g)).collect();
    seen.sort_unstable();
    seen.dedup();
    let along: Vec<f64> = shift.iter().map(|s| s[0] * axis[0] + s[1] * axis[1]).collect();
    let m = along.iter().sum::<f64>() / along.len() as f64;
    let spread = (along.iter().map(|v| (v - m).powi(2)).sum::<f64>() / along.len() as f64).sqrt();
    let cover = ((seen.len() as f64 - 2.0) / 8.0).clamp(0.1, 1.0);
    let many = (b.len() as f64 / 10.0).clamp(0.2, 1.0);
    let mut o = Grey { gamma: [out[0][0], gamma, out[1][0]], speed: [out[0][1], 1.0, out[1][1]], rms, confidence: round((-0.5 * (rms / 0.045).powi(2)).qexp() * (0.4 + 0.6 * cover) * (0.5 + 0.5 * many), 3), coverage: seen.len(), light_spread: round(spread, 4), ..Default::default() };

    // a curve with a kink, as cinema film in the wrong process has, needs more than two numbers: a monotone spline through the bands
    let mut k: Vec<V3> = vec![[0.0; 3]];
    for &d in &seen {
        let i: Vec<usize> = (0..all_g.len()).filter(|&i| digit(all_g[i]) == d).collect();
        if i.len() < 2 { continue }
        let g = median(&i.iter().map(|&i| all_g[i]).collect::<Vec<_>>());
        let last = *k.last().unwrap();
        if g <= last[0] + 0.015 { continue }
        let sw = i.iter().map(|&i| w[i]).sum::<f64>();
        let avg = |c: usize| i.iter().map(|&i| rb[i][c] * w[i]).sum::<f64>() / sw;
        k.push([g, avg(0).max(last[1] + 0.004), avg(1).max(last[2] + 0.004)]);
    }
    if k.len() < 5 { return o }
    let n = k.len();
    let mut s = k.clone();
    for i in 1..n - 1 { for c in 1..3 { s[i][c] = 0.25 * k[i - 1][c] + 0.5 * k[i][c] + 0.25 * k[i + 1][c] } }
    for c in 1..3 {
        for i in 1..n { s[i][c] = s[i][c].max(s[i - 1][c]) }
        let t: Vec<f64> = s.iter().map(|v| v[c]).collect();
        for i in 1..n { s[i][c] = t[i].max(t[i - 1] + 0.003) }
    }
    let kink = (s[1..].iter().map(|p| { let h = light_of(p[0], gamma).max(0.0); (0..2).map(|c| (p[c + 1] - curve(out[c], h)).powi(2)).sum::<f64>() }).sum::<f64>() / (2 * (n - 1)) as f64).sqrt();
    o.kink = round(kink, 4);
    if kink > 0.012 {
        let (t, q) = (s[n - 1], s[n - 3]);
        let slope = |c: usize, lo: f64, hi: f64| ((t[c] - q[c]) / (t[0] - q[0]).max(1e-4)).clamp(lo, hi);
        let (r, b) = (slope(1, 0.35, 1.25), slope(2, 0.70, 1.75));
        for d in [0.4, 1.0, 2.5] { s.push([t[0] + d, t[1] + r * d, t[2] + b * d]) }
        o.spline = Some(std::array::from_fn(|c| s.iter().map(|v| round(v[c], 5)).collect()));
    }
    o
}

/// The roll's grey line for a film whose green contrast is gamma.
pub fn grey_line(r: &Roll, gamma: f64) -> Grey {
    if r.kind == Kind::BwNegative || r.g.len() < 3 {
        return Grey { gamma: [gamma; 3], speed: [1.0; 3], confidence: if r.g.len() < 3 { 0.0 } else { 1.0 }, ..Default::default() };
    }
    if r.bands.len() >= 3 { fit_joint(r, gamma) } else { fit_line(r, gamma) }
}

impl Grey {
    /// Red, green and blue density of the grey at each green density.
    pub fn curve(&self, g: &[f64]) -> Vec<V3> {
        if let Some([x, r, b]) = &self.spline {
            let (r, b) = (Pchip::new(x, r), Pchip::new(x, b));
            return g.iter().map(|&g| [r.at(g).max(0.0), g, b.at(g).max(0.0)]).collect();
        }
        g.iter().map(|&g| { let h = light_of(g, self.gamma[1]).max(0.0); std::array::from_fn(|c| self.gamma[c] * (1.0 + self.speed[c] * h).qlog10()) }).collect()
    }
}
