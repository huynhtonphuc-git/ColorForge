//! Finds the picture on a scan: from the sprocket holes, or from the frame's edges.
use cf_core::morph::Regions;
use cf_core::ops::{gaussian, resize_area, Border};
use cf_core::solve::median;
use cf_core::Img;

const BAND: f64 = 0.2;
const STEP: f64 = 0.04;
const MARGIN: f64 = 0.004;
// 35 mm film (ISO 1007), mm: perforation pitch, distance between the hole rows, picture size
const PITCH: f64 = 4.75;
const GAP: f64 = 25.38;
const PIC_H: f64 = 24.0;
const INSET: f64 = 0.2;

/// Rows y0..y1 and columns x0..x1.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Frame {
    pub y0: usize,
    pub y1: usize,
    pub x0: usize,
    pub x1: usize,
}

impl Frame {
    pub fn whole(h: usize, w: usize) -> Frame {
        Frame { y0: 0, y1: h, x0: 0, x1: w }
    }

    pub fn cut(&self, x: &Img) -> Img {
        x.crop(self.y0, self.x0, self.y1 - self.y0, self.x1 - self.x0)
    }
}

fn smooth(d: &Img, lo: f32) -> Img {
    gaussian(&Img { h: d.h, w: d.w, c: 1, d: d.d.chunks_exact(3).map(|p| ((p[0] + p[1] + p[2]) / 3.0).clamp(lo, 3.0)).collect() }, 1.0, Border::Reflect101)
}

fn med(v: impl Iterator<Item = f32>) -> f64 {
    median(&v.map(|v| v as f64).collect::<Vec<_>>())
}

fn turned(x: &Img) -> Img {
    Img { h: x.w, w: x.h, c: 1, d: (0..x.w).flat_map(|c| (0..x.h).map(move |r| x.d[r * x.w + c])).collect() }
}

/// Edges of a small density picture where the density steps to the holder (dense) or to bare light, as a box at h x w.
pub fn by_edges(small: &Img, h: usize, w: usize) -> Frame {
    let m = smooth(small, -0.5);
    let side = |m: &Img| -> (usize, usize) {
        let n = m.h;
        let prof: Vec<f64> = (0..n).map(|y| med(m.row(y).iter().copied())).collect();
        let slope: Vec<f64> = (0..n).map(|y| {
            let (a, b) = (y.saturating_sub(1), (y + 1).min(n - 1));
            med(m.row(a).iter().zip(m.row(b)).map(|(p, q)| (q - p) / (b - a) as f32)).abs()
        }).collect();
        let outside = |a: usize, b: usize| a < b && { let v = median(&prof[a..b]); !(0.1..=2.5).contains(&v) };
        let b = (BAND * n as f64) as usize;
        let lo = (1..b).filter(|&i| slope[i] > STEP && if i == 1 { outside(0, n - 1) } else { outside(i.saturating_sub(8), i - 2) }).max();
        let hi = (n - b..n - 1).find(|&i| slope[i] > STEP && outside((i + 3).min(n), (i + 9).min(n)));
        let (mut a, mut z) = (lo.map_or(0, |v| v + 2), hi.map_or(n, |v| v - 1));
        // a strip at the very edge that is denser than anything inside is the holder
        let e = ((0.03 * n as f64) as usize).max(1);
        let top = prof[e..n - e].iter().copied().fold(f64::MIN, f64::max) + 0.3;
        let i = (0..e).take_while(|&i| prof[i] > top).count();
        let j = (n - e..n).rev().take_while(|&i| prof[i] > top).count();
        if i > 0 { a = a.max(i + 1) }
        if j > 0 { z = z.min(n - j - 1) }
        (a, z)
    };
    let (y, x) = (side(&m), side(&turned(&m)));
    let up = |(a, b): (usize, usize), n: usize, t: usize| {
        let (k, g) = (t as f64 / n as f64, (MARGIN * t as f64) as usize);
        let (a, b) = ((a as f64 * k) as usize, (b as f64 * k).round_ties_even() as usize);
        (if a > 0 { a + g } else { 0 }, if b < t { b - g } else { t })
    };
    let ((y0, y1), (x0, x1)) = (up(y, m.h, h), up(x, m.w, w));
    if y1 < y0 + h.div_ceil(2) || x1 < x0 + w.div_ceil(2) { return Frame::whole(h, w) }
    Frame { y0, y1, x0, x1 }
}

/// The picture from the sprocket holes, whose spacing gives the scale.
pub fn by_holes(small: &Img, h: usize, w: usize) -> Option<Frame> {
    let m = smooth(small, -1.5);
    let (sh, sw) = (m.h as f64, m.w as f64);
    let holes: Vec<_> = Regions::new(&m.d.iter().map(|&v| v < -0.4).collect::<Vec<_>>(), m.h, m.w).stats(m.w).into_iter().skip(1).filter(|r| { let b = (r.x1 - r.x0) as f64; b > 0.02 * sw && b < 0.09 * sw && (r.y1 - r.y0) as f64 > 0.006 * sw }).collect();
    let mut rows = [vec![], vec![]];
    holes.iter().for_each(|r| rows[(r.cy >= sh / 2.0) as usize].push(r));
    rows.iter_mut().for_each(|r| r.sort_by(|a, b| a.cx.total_cmp(&b.cx)));
    let d: Vec<f64> = rows.iter().flat_map(|r| r.windows(2).map(|p| p[1].cx - p[0].cx)).filter(|d| *d > 0.08 * sw && *d < 0.16 * sw).collect();
    if d.is_empty() { return None }
    let mm = median(&d) / PITCH;
    let e0 = (!rows[0].is_empty()).then(|| median(&rows[0].iter().map(|r| r.y1 as f64).collect::<Vec<_>>()));
    let e1 = (!rows[1].is_empty()).then(|| median(&rows[1].iter().map(|r| r.y0 as f64).collect::<Vec<_>>()));
    let g = (GAP - PIC_H) / 2.0 * mm;
    let y0 = match (e0, e1) {
        (Some(a), Some(b)) => { if ((b - a) / mm - GAP).abs() > 1.0 { return None } (a + b) / 2.0 - PIC_H / 2.0 * mm }
        (Some(a), None) => a + g,
        (None, Some(b)) => b - g - PIC_H * mm,
        _ => return None,
    };
    let y1 = y0 + PIC_H * mm;
    let (a, b) = ((y0 + mm).max(0.0) as usize, (y1 - mm).min(sh).max(0.0) as usize);
    if b <= a { return None }
    // columns: the gaps left and right of the picture are clear film; the opaque holder is no part of it
    let n = m.w;
    let hold: Vec<bool> = (0..n).map(|x| med((a..b).map(|y| m.d[y * n + x])) > 1.9).collect();
    let mut cs = vec![0f64];
    for x in 0..n { let v = if hold[x] { 0.0 } else { (a..b).map(|y| m.d[y * n + x].clamp(0.0, 0.5) as f64).sum::<f64>() / (b - a) as f64 }; cs.push(cs[x] + v) }
    let s = ((0.35 * mm) as i64).max(3);
    let avg = |i: i64, j: i64| (cs[j.clamp(0, n as i64) as usize] - cs[i.clamp(0, n as i64) as usize]) / s as f64;
    let mid = n / 2;
    let lo = (0..mid).rev().find(|&x| hold[x]).map_or(-(n as i64), |x| x as i64 + 2);
    let hi = (mid..n).find(|&x| hold[x]).map_or(2 * n as i64, |x| x as i64 - 1);
    let mut best: Option<(f64, i64, i64)> = None;
    for wide in [35.6, 35.8, 36.0, 36.2, 36.4f64] {
        for x in -((1.5 * mm) as i64)..n as i64 {
            let r = x + (wide * mm).round_ties_even() as i64;
            if r as f64 >= sw + 1.5 * mm { break }
            let sc = (avg(x + 1, x + 1 + s) - avg(x - 1 - s, x - 1)).min(0.12) + (avg(r - 1 - s, r - 1) - avg(r + 1, r + 1 + s)).min(0.12) - 0.01 * (wide - 36.0).abs() - 0.05 * ((lo - x).max(0) + (r - hi).max(0)) as f64;
            if best.is_none_or(|b| sc > b.0) { best = Some((sc, x, r)) }
        }
    }
    let (_, x0, x1) = best?;
    let (k, q) = (w as f64 / sw, INSET * mm);
    let at = |v: f64, top: f64| (v.clamp(0.0, top) * k) as usize;
    let f = Frame { y0: at(y0 + q, sh), y1: at(y1 - q, sh).min(h), x0: at(x0 as f64 + q, sw), x1: at(x1 as f64 - q, sw).min(w) };
    (f.y1 > f.y0 + h / 2 && f.x1 > f.x0 + w / 2).then_some(f)
}

/// Cuts soft lines of holder or gap that are left at the edges.
pub fn trim(d: &Img, f: Frame) -> Frame {
    let (h, w) = (f.y1 - f.y0, f.x1 - f.x0);
    let k = 900.0 / w as f64;
    let t = f.cut(d);
    let m = resize_area(&crate::tri::mean_img(&t), ((h as f64 * k).round_ties_even() as usize).max(8), 900);
    let n = 11;
    let cut = |m: &Img, back: bool| -> usize {
        let row = |i: usize| m.row(if back { m.h - 1 - i } else { i });
        if m.h < n + 8 { return 0 }
        let inner: Vec<f32> = (0..m.w).map(|x| (n..n + 8).map(|y| row(y)[x]).sum::<f32>() / 8.0).collect();
        let v: Vec<f64> = (0..n).map(|y| med(row(y).iter().zip(&inner).map(|(a, b)| a - b))).collect();
        let j: Vec<usize> = (0..n - 1).filter(|&i| (v[i + 1] - v[i]).abs() > STEP).collect();
        if j.first().is_some_and(|&i| i <= 3) { ((j[j.len() - 1] + 2) as f64 / k).ceil() as usize } else { 0 }
    };
    let t = turned(&m);
    Frame { y0: f.y0 + cut(&m, false), y1: f.y1 - cut(&m, true), x0: f.x0 + cut(&t, false), x1: f.x1 - cut(&t, true) }
}

/// The picture on a whole scan d. holes: trust the sprocket holes, when the roll's blank film says what is film and what is light.
pub fn find(d: &Img, holes: bool) -> Frame {
    let (h, w) = (d.h, d.w);
    let small = |n: usize| resize_area(d, ((n * h) as f64 / w as f64).max(1.0) as usize, n);
    let f = holes.then(|| by_holes(&small(800), h, w)).flatten().unwrap_or_else(|| by_edges(&small(615), h, w));
    if holes { trim(d, f) } else { f }
}
