//! Measurements: the tone and colour a photo already has, and what a grade did to it. Tone in stops about 18 % grey, colour in Oklch.
use cf_core::fast::Fast;
use crate::color::*;
use crate::grade::{pct, px, size, skin_like, skin_not_light, zones, SKIN};
use cf_core::{color::V3, ops, solve::median, Img};
use serde::Serialize;

pub fn proxy(x: &Img, side: f64) -> Img {
    let (h, w) = size(x.h, x.w, side);
    ops::resize_area(x, h, w)
}

pub const BINS: usize = 36;
const SKY: std::ops::Range<f64> = 215.0..275.0;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Stats {
    pub p5: f64,
    pub p95: f64,
    pub p99: f64,
    pub median: f64,
    pub spread: f64,
    pub dark_frac: f64,
    pub bright_frac: f64,
    /// mean Oklab a, b in shadows, mids and highlights
    pub zone_ab: [(f64, f64); 3],
    pub local_contrast: f64,
    pub haze: f64,
    pub mean_chroma: f64,
    pub chroma_p95: f64,
    pub neutral_frac: f64,
    /// chroma-weighted, sums to 1 or is all 0
    pub hue_hist: Vec<f64>,
    pub hue_conc: f64,
    pub warm_frac: f64,
    pub cool_frac: f64,
    /// mean of the near-greys, luminance 1: the photo's cast
    pub neutral_rgb: Option<V3>,
    pub sky_frac: f64,
    pub skin_frac: f64,
    /// mean hue of what looks like skin
    #[serde(skip)]
    pub skin_hue: f64,
    pub light_frac: f64,
    /// tone of what the frame is about
    pub subject_key: f64,
    pub subject_warmth: f64,
    pub light_variety: f64,
    /// empty without light sources
    pub light_hue_hist: Vec<f64>,
}

fn blur(h: usize, w: usize, v: impl Iterator<Item = f64>, k: f64) -> Img {
    ops::gaussian(&Img { h, w, c: 1, d: v.map(|v| v as f32).collect() }, h.max(w) as f64 / k, ops::Border::Reflect101)
}

/// Where the interest is: local tonal contrast and colour, favouring the centre.
pub fn interest(h: usize, w: usize, st: &[f64], c: &[f64], colour: f64) -> Vec<f64> {
    let soft = blur(h, w, st.iter().copied(), 25.0);
    let detail = blur(h, w, st.iter().zip(&soft.d).map(|(a, b)| (a - *b as f64).abs()), 40.0);
    let at = |i: usize, n: usize| (i as f64 / n as f64 - 0.5) / 0.38;
    (0..h * w).map(|i| (detail.d[i] as f64 + colour * c[i]) * (-0.5 * (at(i % w, w).powi(2) + at(i / w, h).powi(2))).qexp()).collect()
}

/// The value half of the weight lies under.
pub fn weighted_median(v: &[f64], w: &[f64]) -> Option<f64> {
    let mut o: Vec<usize> = (0..v.len()).collect();
    o.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let half = 0.5 * o.iter().map(|&i| w[i]).sum::<f64>();
    if half <= 0.0 { return None }
    let mut s = 0.0;
    o.iter().find(|&&i| { s += w[i]; s >= half }).or(o.last()).map(|&i| v[i])
}

fn histogram(v: impl Iterator<Item = (f64, f64)>) -> Vec<f64> {
    let mut o = vec![0.0; BINS];
    v.for_each(|(h, w)| o[((h / 10.0) as usize).min(BINS - 1)] += w);
    o
}

fn mean(v: impl Iterator<Item = f64>, n: usize) -> f64 { v.sum::<f64>() / n as f64 }
fn share(n: usize, v: impl Fn(usize) -> bool) -> f64 { (0..n).filter(|&i| v(i)).count() as f64 / n as f64 }

impl Stats {
    pub fn of(x: &Img) -> Stats {
        // black bars are not part of the scene
        let y0: Vec<f64> = x.d.chunks_exact(3).map(|p| luma(px(p))).collect();
        let floor = 0.004 * median(&y0);
        let rows: Vec<usize> = (0..x.h).filter(|r| y0[r * x.w..][..x.w].iter().any(|v| *v > floor)).collect();
        let cols: Vec<usize> = (0..x.w).filter(|c| y0.iter().skip(*c).step_by(x.w).any(|v| *v > floor)).collect();
        let cut;
        let x = if !rows.is_empty() && !cols.is_empty() && (rows.len() < x.h || cols.len() < x.w) {
            cut = x.crop(rows[0], cols[0], rows[rows.len() - 1] + 1 - rows[0], cols[cols.len() - 1] + 1 - cols[0]);
            &cut
        } else { x };
        let (h, w, n) = (x.h, x.w, x.h * x.w);
        let y: Vec<f64> = x.d.chunks_exact(3).map(|p| luma(px(p)).max(1e-9)).collect();
        let st: Vec<f64> = y.iter().map(|y| (y / 0.18).qlog2().clamp(-10.0, 8.0)).collect();
        let q = [1.0, 5.0, 50.0, 95.0, 99.0].map(|p| pct(st.clone(), p));
        let mut s = Stats { p5: q[1], median: q[2], p95: q[3], p99: q[4], spread: q[3] - q[1], ..Default::default() };
        s.dark_frac = share(n, |i| st[i] < -3.0);
        s.bright_frac = share(n, |i| st[i] > 2.0);
        let soft = blur(h, w, st.iter().copied(), 40.0);
        s.local_contrast = mean(st.iter().zip(&soft.d).map(|(a, b)| (a - *b as f64).abs()), n);
        // haze: lifted blacks, a short range and little local contrast together
        s.haze = (smooth(q[0] - s.median, -2.5, -1.2) * (1.0 - (s.spread - 2.0) / 3.0).clamp(0.0, 1.0) * (1.0 - (s.local_contrast - 0.12) / 0.25).clamp(0.0, 1.0)).qpow(1.0 / 3.0);

        let lab: Vec<V3> = x.d.chunks_exact(3).map(|p| to_lab(px(p))).collect();
        let c: Vec<f64> = lab.iter().map(|v| v[1].qhypot(v[2])).collect();
        let hu: Vec<f64> = lab.iter().map(|v| hue(v[1], v[2])).collect();
        s.mean_chroma = mean(c.iter().copied(), n);
        s.chroma_p95 = pct(c.clone(), 95.0);
        s.neutral_frac = share(n, |i| c[i] < 0.02);
        let mut z = [[0.0; 3]; 3];
        for (v, t) in lab.iter().zip(&y) {
            for (z, m) in z.iter_mut().zip(zones((t / (0.18 * s.median.qexp2())).qlog2())) { z[0] += v[1] * m; z[1] += v[2] * m; z[2] += m }
        }
        s.zone_ab = z.map(|z| (z[0] / z[2].max(1e-9), z[1] / z[2].max(1e-9)));

        // sky: blue, or bright, colourless and smooth, in the upper part
        let (y80, y75) = (pct(y.clone(), 80.0), pct(y.clone(), 75.0));
        let step = |i: usize, k: usize, n: usize, d: usize| match k { 0 => st[i + d] - st[i], k if k == n - 1 => st[i] - st[i - d], _ => (st[i + d] - st[i - d]) / 2.0 };
        let sky: Vec<bool> = (0..n).map(|i| {
            if i / w >= (0.55 * h as f64).ceil() as usize { return false }
            let (gy, gx) = (step(i, i / w, h, w), step(i, i % w, w, 1));
            (SKY.contains(&hu[i]) && c[i] > 0.02) || (c[i] < 0.03 && y[i] > y80 && gy.abs() < 0.05) || (y[i] > y75 && gy.qhypot(gx) < 0.06)
        }).collect();
        let lit: Vec<usize> = (0..n).filter(|&i| st[i] > s.median + 1.5 && c[i] > 0.05 && !sky[i]).collect();
        s.light_frac = lit.len() as f64 / n as f64;
        if !lit.is_empty() {
            let l = histogram(lit.iter().map(|&i| (hu[i], c[i])));
            let t = l.iter().sum::<f64>().max(1e-9);
            s.light_hue_hist = l.iter().map(|v| v / t).collect();
            s.light_variety = (-s.light_hue_hist.chunks(3).map(|v| v.iter().sum::<f64>()).filter(|v| *v > 0.0).map(|v| v * v.qln()).sum::<f64>()).qexp();
        }

        // colour energy; noise in near-greys does not count
        let g: Vec<f64> = c.iter().map(|&c| c * smooth(c, 0.01, 0.03)).collect();
        let total: f64 = g.iter().sum();
        s.hue_hist = vec![0.0; BINS];
        if total > 1e-6 * n as f64 {
            s.hue_hist = histogram(hu.iter().copied().zip(g.iter().copied())).iter().map(|v| v / total).collect();
            let arc = |a: std::ops::Range<f64>| hu.iter().zip(&g).filter(|(h, _)| a.contains(h)).map(|(_, g)| g).sum::<f64>() / total;
            let (cx, sx) = hu.iter().zip(&g).fold((0.0, 0.0), |(a, b), (h, g)| { let (s, c) = cf_core::fast::wide::sin_cos_deg(*h); (a + g * c, b + g * s) });
            s.hue_conc = (cx / total).qhypot(sx / total);
            (s.warm_frac, s.cool_frac) = (arc(20.0..110.0), arc(190.0..280.0));
        }
        let (mut m, mut k) = ([0.0; 3], 0);
        for i in (0..n).filter(|&i| c[i] < 0.035 && st[i] > -3.0 && st[i] < 2.5) { (0..3).for_each(|j| m[j] += x.d[i * 3 + j] as f64); k += 1 }
        if k as f64 / n as f64 > 0.02 { let m = m.map(|v| v / k as f64); s.neutral_rgb = Some(m.map(|v| v / luma(m).max(1e-9))) }
        s.sky_frac = share(n, |i| ((i / w) as f64) < 0.45 * h as f64 && SKY.contains(&hu[i]) && c[i] > 0.03 && st[i] > s.median);
        s.skin_frac = mean(lab.iter().map(|v| skin_like(*v)), n);
        let (a, b) = lab.iter().zip(&st).fold((0.0, 0.0), |t, (v, x)| { let k = skin_not_light(*v, x - s.median) / v[1].qhypot(v[2]).max(1e-6); (t.0 + k * v[1], t.1 + k * v[2]) });
        s.skin_hue = if s.skin_frac > 0.01 { hue(a, b) } else { SKIN };

        let mut sal = interest(h, w, &st, &c, 4.0);
        sal.iter_mut().zip(&sky).for_each(|(v, s)| if *s { *v = 0.0 });
        s.subject_key = weighted_median(&st, &sal).unwrap_or(s.median);
        let ground: Vec<f64> = (0..n).filter(|&i| !sky[i]).map(|i| y[i]).collect();
        if ground.len() > 50 {
            let top = pct(ground, 75.0);
            let (b, a) = cf_core::fast::wide::sin_cos_deg(SKIN);
            let v: Vec<f64> = (0..n).filter(|&i| !sky[i] && y[i] > top).map(|i| lab[i][1] * a + lab[i][2] * b).collect();
            if !v.is_empty() { s.subject_warmth = mean(v.iter().copied(), v.len()) }
        }
        s
    }
}

/// Turns a palette template to where it best fits the photo's colour. Returns its first hue and the fit, 1 = all colour on the palette.
pub fn palette_fit(hist: &[f64], offsets: &[f64], (lo, hi): (f64, f64)) -> (f64, f64) {
    let span = if (hi - lo).abs() >= 360.0 { 358.0 } else { (hi - lo).turn() };
    if hist.iter().sum::<f64>() <= 0.0 { return (wrap(lo + span / 2.0), 0.5) }
    let mut best = (f64::INFINITY, 0.0);
    for k in 0..=((span + 1e-9) / 2.0) as usize {
        let t = lo + 2.0 * k as f64;
        let cost = hist.iter().enumerate().map(|(i, m)| m * offsets.iter().map(|o| turn(t + o, (i as f64 + 0.5) * 360.0 / hist.len() as f64).abs()).fold(f64::INFINITY, f64::min)).sum::<f64>();
        if cost < best.0 { best = (cost, t) }
    }
    (wrap(best.1), (1.0 - best.0 / 90.0).clamp(0.0, 1.0))
}

pub fn coded_lab(x: &Img) -> Vec<V3> {
    x.d.chunks_exact(3).map(|p| srgb_lab(px(p).map(|v| eotf(v.clamp(0.0, 1.0))))).collect()
}

/// What a colourist would reject in a grade, from the neutral and the graded picture, both display-coded. Limits are first-pass values.
#[derive(Debug, Default, Serialize)]
pub struct Check {
    pub crushed: f64,
    pub clipped: f64,
    pub skin_frac: f64,
    pub skin_hue_shift: f64,
    pub gm_drift: f64,
    pub skin_hue: bool,
    pub skin_chroma: bool,
    pub garish: bool,
}

impl Check {
    pub fn of(neutral: &Img, graded: &Img) -> Check {
        let (a, b) = (coded_lab(neutral), coded_lab(graded));
        let n = a.len();
        let count = |x: &Img, f: fn(&[f32]) -> bool| x.d.chunks_exact(3).filter(|p| f(p)).count() as f64 / n as f64;
        let dark: fn(&[f32]) -> bool = |p| p.iter().all(|v| *v < 0.02);
        let white: fn(&[f32]) -> bool = |p| p.iter().all(|v| *v > 0.985);
        let mut k = Check { crushed: count(graded, dark) - count(neutral, dark), clipped: count(graded, white) - count(neutral, white), ..Default::default() };
        let y: Vec<f64> = a.iter().map(|v| v[0].max(1e-4).powi(3)).collect();
        let mid = median(&y).max(1e-6);
        let skin: Vec<f64> = a.iter().zip(&y).map(|(v, y)| skin_not_light(*v, (y / mid).qlog2())).collect();
        let w: f64 = skin.iter().sum();
        k.skin_frac = w / n as f64;
        if k.skin_frac > 0.01 {
            let sum = |v: &[V3]| {
                let t = v.iter().zip(&skin).fold([0.0; 3], |t, (v, s)| [t[0] + v[1] * s, t[1] + v[2] * s, t[2] + v[1].qhypot(v[2]) / v[0].max(0.05) * s]);
                (cf_core::fast::wide::atan2_deg(t[1], t[0]), t[2] / w)
            };
            let ((ha, ca), (hb, cb)) = (sum(&a), sum(&b));
            k.skin_hue_shift = turn(hb, ha).abs();
            k.skin_hue = k.skin_hue_shift > 12.0;
            k.skin_chroma = !(0.6..=1.5).contains(&(cb / ca.max(1e-6)));
        }
        k.garish = pct(b.iter().map(|v| v[1].qhypot(v[2])).collect(), 99.0) > 0.30;
        let d: Vec<f64> = a.iter().zip(&b).filter(|(a, _)| a[1].qhypot(a[2]) < 0.025).map(|(a, b)| b[1] - a[1]).collect();
        if d.len() >= 50 { k.gm_drift = mean(d.iter().copied(), d.len()) }
        k
    }

    pub fn bad(&self) -> bool {
        self.skin_hue || self.skin_chroma || self.garish || self.crushed > 0.10 || self.clipped > 0.03
    }
}
