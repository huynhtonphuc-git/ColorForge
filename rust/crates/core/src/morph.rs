//! Regions, erode and dilate, box means and rotation with the same definitions as OpenCV.
use crate::ops::{border_index, Border};
use crate::Img;
use rayon::prelude::*;

/// Connected regions (8 neighbours) of a mask. Label 0 is the background.
pub struct Regions {
    pub n: usize,
    pub label: Vec<u32>,
}

impl Regions {
    pub fn new(mask: &[bool], h: usize, w: usize) -> Regions {
        assert_eq!(mask.len(), h * w);
        let mut label = vec![0u32; h * w];
        let mut up: Vec<u32> = vec![0];
        fn root(up: &mut [u32], mut i: u32) -> u32 {
            while up[i as usize] != i {
                up[i as usize] = up[up[i as usize] as usize];
                i = up[i as usize];
            }
            i
        }
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if !mask[i] { continue }
                let mut l = 0;
                let mut see = |j: usize, up: &mut Vec<u32>| {
                    if label[j] > 0 {
                        let r = root(up, label[j]);
                        if l == 0 { l = r } else if r != l {
                            let (a, b) = (l.min(r), l.max(r));
                            up[b as usize] = a;
                            l = a;
                        }
                    }
                };
                if x > 0 { see(i - 1, &mut up) }
                if y > 0 {
                    for j in i - w - (x > 0) as usize..=i - w + (x + 1 < w) as usize { see(j, &mut up) }
                }
                if l == 0 { l = up.len() as u32; up.push(l) }
                label[i] = l;
            }
        }
        let mut name = vec![0u32; up.len()];
        let mut n = 1;
        for i in 1..up.len() as u32 {
            let r = root(&mut up, i);
            if r == i { name[i as usize] = n; n += 1 }
            name[i as usize] = name[r as usize];
        }
        label.par_iter_mut().for_each(|l| *l = name[*l as usize]);
        Regions { n: n as usize, label }
    }
}

/// Area, box and centre of each region; entry 0 is empty.
#[derive(Clone, Debug, Default)]
pub struct Region {
    pub area: usize,
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub cx: f64,
    pub cy: f64,
}

impl Regions {
    pub fn stats(&self, w: usize) -> Vec<Region> {
        let mut r = vec![Region { x0: usize::MAX, y0: usize::MAX, ..Default::default() }; self.n];
        for (i, &l) in self.label.iter().enumerate().filter(|(_, l)| **l > 0) {
            let (y, x, q) = (i / w, i % w, &mut r[l as usize]);
            q.area += 1;
            (q.x0, q.y0, q.x1, q.y1) = (q.x0.min(x), q.y0.min(y), q.x1.max(x + 1), q.y1.max(y + 1));
            q.cx += x as f64;
            q.cy += y as f64;
        }
        r[1..].iter_mut().for_each(|q| { q.cx /= q.area as f64; q.cy /= q.area as f64 });
        r
    }
}

/// A flat shape: for each row offset, how far it reaches to each side.
pub struct Shape(Vec<usize>);

impl Shape {
    /// A (2 ry + 1) x (2 rx + 1) rectangle.
    pub fn rect(ry: usize, rx: usize) -> Shape {
        Shape(vec![rx; 2 * ry + 1])
    }

    /// OpenCV's ellipse of size 2 r + 1.
    pub fn round(r: usize) -> Shape {
        let q = r as f64;
        Shape((0..2 * r + 1).map(|i| { let d = i as f64 - q; (q * ((q * q - d * d) / (q * q)).max(0.0).sqrt()).round_ties_even() as usize }).collect())
    }
}

/// Largest value within r to each side (van Herk).
fn row_max(x: &[f32], r: usize, o: &mut [f32], g: &mut Vec<f32>, s: &mut Vec<f32>) {
    let (w, k) = (x.len(), 2 * r + 1);
    if r == 0 { return o.copy_from_slice(x) }
    let n = w + 2 * r;
    let at = |i: usize| if i < r || i >= w + r { f32::NEG_INFINITY } else { x[i - r] };
    g.clear();
    g.extend((0..n).map(at));
    s.clear();
    s.extend_from_slice(g);
    for i in 1..n { if i % k != 0 { g[i] = g[i].max(g[i - 1]) } }
    for i in (0..n - 1).rev() { if (i + 1) % k != 0 { s[i] = s[i].max(s[i + 1]) } }
    for i in 0..w { o[i] = s[i].max(g[i + k - 1]) }
}

/// Largest value under the shape, per channel plane; outside the picture counts for nothing.
pub fn dilate(x: &Img, s: &Shape) -> Img {
    assert_eq!(x.c, 1);
    let (h, w, r) = (x.h, x.w, s.0.len() / 2);
    let mut widths = s.0.clone();
    widths.sort_unstable();
    widths.dedup();
    let rows: Vec<Img> = widths.iter().map(|&q| {
        let mut o = Img::new(h, w, 1);
        o.d.par_chunks_mut(w).zip(x.d.par_chunks(w)).for_each_init(|| (vec![], vec![]), |(a, b), (o, i)| row_max(i, q, o, a, b));
        o
    }).collect();
    let mut o = Img::new(h, w, 1);
    o.d.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        o.fill(f32::NEG_INFINITY);
        for (i, q) in s.0.iter().enumerate() {
            let j = y + i;
            if j < r || j >= h + r { continue }
            let k = widths.binary_search(q).unwrap();
            o.iter_mut().zip(rows[k].row(j - r)).for_each(|(a, b)| *a = a.max(*b));
        }
    });
    o
}

pub fn erode(x: &Img, s: &Shape) -> Img {
    dilate(&x.map(|v| -v), s).map(|v| -v)
}

/// Grows a mask by the shape.
pub fn grow(m: &[bool], h: usize, w: usize, s: &Shape) -> Vec<bool> {
    let x = Img { h, w, c: 1, d: m.par_iter().map(|&b| b as u8 as f32).collect() };
    dilate(&x, s).d.par_iter().map(|&v| v > 0.5).collect()
}

/// Sum (or mean) over a (2 r + 1) square. One channel.
fn box_sum(x: &Img, r: usize, b: Border, scale: f64) -> Img {
    assert_eq!(x.c, 1);
    let (h, w) = (x.h, x.w);
    let src = |p: isize, n: usize| border_index(p, n, b);
    let ri = r as isize;
    let mut t = vec![0f64; h * w];
    t.par_chunks_mut(w).zip(x.d.par_chunks(w)).for_each(|(o, i)| {
        let at = |p: isize| src(p, w).map_or(0.0, |j| i[j] as f64);
        let mut s: f64 = (-ri..=ri).map(at).sum();
        for (x, v) in o.iter_mut().enumerate() {
            *v = s;
            let p = x as isize;
            s += at(p + ri + 1) - at(p - ri);
        }
    });
    let mut out = Img::new(h, w, 1);
    let band = h.div_ceil(rayon::current_num_threads() * 2).max(16);
    out.d.par_chunks_mut(w * band).enumerate().for_each(|(k, o)| {
        let y0 = (k * band) as isize;
        let mut s = vec![0f64; w];
        let add = |s: &mut [f64], p: isize, g: f64| if let Some(j) = src(p, h) { s.iter_mut().zip(&t[j * w..(j + 1) * w]).for_each(|(a, v)| *a += g * v) };
        for p in y0 - ri..=y0 + ri { add(&mut s, p, 1.0) }
        for (i, row) in o.chunks_exact_mut(w).enumerate() {
            row.iter_mut().zip(&s).for_each(|(a, v)| *a = (v * scale) as f32);
            let p = y0 + i as isize;
            add(&mut s, p + ri + 1, 1.0);
            add(&mut s, p - ri, -1.0);
        }
    });
    out
}

/// Mean over a (2 r + 1) square. One channel.
pub fn box_mean(x: &Img, r: usize, b: Border) -> Img {
    box_sum(x, r, b, 1.0 / ((2 * r + 1) * (2 * r + 1)) as f64)
}

pub fn box_total(x: &Img, r: usize, b: Border) -> Img {
    box_sum(x, r, b, 1.0)
}

/// Turns the picture about its centre by `angle` degrees, counter-clockwise, on the same canvas with the edges repeated.
/// Positions are quantised to 1/32 px, as OpenCV does. nearest: for masks.
pub fn rotate(x: &Img, angle: f64, nearest: bool) -> Img {
    let (cx, cy) = (x.w as f64 / 2.0, x.h as f64 / 2.0);
    let (s, c) = angle.to_radians().sin_cos();
    // OpenCV's matrix takes source to target: [c s; -s c] about the centre; here it is inverted
    let (tx, ty) = ((1.0 - c) * cx - s * cy, s * cx + (1.0 - c) * cy);
    affine(x, x.h, x.w, [[c, -s, -c * tx + s * ty], [s, c, -s * tx - c * ty]], nearest)
}

fn cubic(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let a = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let b = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let u = 1.0 - t;
    let c = ((A + 2.0) * u - (A + 3.0)) * u * u + 1.0;
    [a, b, c, 1.0 - a - b - c]
}

/// m: target position to source position. Cubic interpolation.
fn affine(x: &Img, h: usize, w: usize, m: [[f64; 3]; 2], nearest: bool) -> Img {
    let c = x.c;
    let tab: Vec<[f32; 4]> = (0..32).map(|i| cubic(i as f32 / 32.0)).collect();
    let mut o = Img::new(h, w, c);
    let clamp = |p: i64, n: usize| p.clamp(0, n as i64 - 1) as usize;
    o.d.par_chunks_mut(w * c).enumerate().for_each(|(y, r)| {
        for (i, px) in r.chunks_exact_mut(c).enumerate() {
            let sx = m[0][0] * i as f64 + m[0][1] * y as f64 + m[0][2];
            let sy = m[1][0] * i as f64 + m[1][1] * y as f64 + m[1][2];
            if nearest {
                let at = clamp(sy.round_ties_even() as i64, x.h) * x.w + clamp(sx.round_ties_even() as i64, x.w);
                px.copy_from_slice(&x.d[at * c..(at + 1) * c]);
                continue;
            }
            let (qx, qy) = ((sx * 32.0).round_ties_even() as i64, (sy * 32.0).round_ties_even() as i64);
            let (kx, ky) = (&tab[(qx & 31) as usize], &tab[(qy & 31) as usize]);
            let xs: [usize; 4] = std::array::from_fn(|j| clamp((qx >> 5) - 1 + j as i64, x.w) * c);
            px.fill(0.0);
            for (j, wy) in ky.iter().enumerate() {
                let row = x.row(clamp((qy >> 5) - 1 + j as i64, x.h));
                for (wx, &s) in kx.iter().zip(&xs) {
                    let k = wx * wy;
                    px.iter_mut().zip(&row[s..s + c]).for_each(|(a, v)| *a += k * v);
                }
            }
        }
    });
    o
}

/// Moves the picture `dx` pixels to the right on a canvas of width w, edges repeated.
pub fn shift_x(x: &Img, dx: isize, w: usize) -> Img {
    let c = x.c;
    let mut o = Img::new(x.h, w, c);
    o.d.par_chunks_mut(w * c).enumerate().for_each(|(y, r)| {
        let s = x.row(y);
        for (i, px) in r.chunks_exact_mut(c).enumerate() {
            let j = (i as isize - dx).clamp(0, x.w as isize - 1) as usize * c;
            px.copy_from_slice(&s[j..j + c]);
        }
    });
    o
}
