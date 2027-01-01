//! Blur, resize and lookups with the same definitions as the OpenCV calls of ColorForge 2.0.
use crate::Img;
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq)]
pub enum Border {
    /// cba|abc|cba
    Reflect,
    /// dcb|abcd|cba
    Reflect101,
    /// aaa|abc|ccc
    Replicate,
    /// zeros outside
    Zero,
}

/// Source index for a position outside 0..n, or None for zeros.
pub fn border_index(mut p: isize, n: usize, b: Border) -> Option<usize> {
    let n = n as isize;
    if p >= 0 && p < n {
        return Some(p as usize);
    }
    match b {
        Border::Zero => None,
        Border::Replicate => Some(p.clamp(0, n - 1) as usize),
        _ if n == 1 => Some(0),
        _ => {
            let d = if b == Border::Reflect101 { 1 } else { 0 };
            while p < 0 || p >= n {
                p = if p < 0 { -p - 1 + d } else { 2 * n - 1 - p - d };
            }
            Some(p as usize)
        }
    }
}

/// Gaussian kernel with OpenCV's automatic size for float images.
pub fn gaussian_kernel(sigma: f64) -> Vec<f32> {
    let n = ((sigma * 8.0 + 1.0).round_ties_even() as usize | 1).max(1);
    let m = (n as f64 - 1.0) * 0.5;
    let k: Vec<f64> = (0..n).map(|i| (-0.5 * ((i as f64 - m) / sigma).powi(2)).exp()).collect();
    let s: f64 = k.iter().sum();
    k.iter().map(|v| (v / s) as f32).collect()
}

/// Separable filter with a symmetric kernel, along both axes.
pub fn sep_filter(x: &Img, k: &[f32], b: Border) -> Img {
    let (h, w, c, r) = (x.h, x.w, x.c, k.len() / 2);
    let s = x.stride();
    let mut t = Img::new(h, w, c);
    let idx: Vec<Option<usize>> = (0..w + 2 * r).map(|i| border_index(i as isize - r as isize, w, b)).collect();
    t.d.par_chunks_mut(s).zip(x.d.par_chunks(s)).for_each_init(
        || vec![0f32; (w + 2 * r) * c],
        |ext, (o, src)| {
            for (i, j) in idx.iter().enumerate() {
                match j {
                    Some(j) => ext[i * c..(i + 1) * c].copy_from_slice(&src[j * c..(j + 1) * c]),
                    None => ext[i * c..(i + 1) * c].fill(0.0),
                }
            }
            let mid = &ext[r * c..r * c + s];
            for (a, v) in o.iter_mut().zip(mid) {
                *a = v * k[r];
            }
            for j in 1..=r {
                let (lo, hi, kj) = (&ext[(r - j) * c..(r - j) * c + s], &ext[(r + j) * c..(r + j) * c + s], k[r + j]);
                for ((a, l), u) in o.iter_mut().zip(lo).zip(hi) {
                    *a += kj * (l + u);
                }
            }
        },
    );
    let mut out = Img::new(h, w, c);
    let zeros = vec![0f32; s];
    let row = |y: isize| border_index(y, h, b).map_or(&zeros[..], |j| t.row(j));
    out.d.par_chunks_mut(s).enumerate().for_each(|(y, o)| {
        for (a, v) in o.iter_mut().zip(t.row(y)) {
            *a = v * k[r];
        }
        for j in 1..=r {
            let (lo, hi, kj) = (row(y as isize - j as isize), row(y as isize + j as isize), k[r + j]);
            for ((a, l), u) in o.iter_mut().zip(lo).zip(hi) {
                *a += kj * (l + u);
            }
        }
    });
    out
}

pub fn gaussian(x: &Img, sigma: f64, b: Border) -> Img {
    sep_filter(x, &gaussian_kernel(sigma), b)
}

/// Per output sample: first source index and its weights (INTER_AREA when shrinking).
fn area_weights(n: usize, m: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n as f64 / m as f64;
    (0..m)
        .map(|i| {
            let (f1, f2) = (i as f64 * scale, (i as f64 + 1.0) * scale);
            let cell = scale.min(n as f64 - f1);
            let (mut s1, s2) = (f1.ceil() as usize, (f2.floor() as usize).min(n - 1));
            s1 = s1.min(s2);
            let mut first = s1;
            let mut w = vec![];
            if s1 as f64 - f1 > 1e-3 {
                first = s1 - 1;
                w.push(((s1 as f64 - f1) / cell) as f32);
            }
            w.extend((s1..s2).map(|_| (1.0 / cell) as f32));
            if f2 - s2 as f64 > 1e-3 {
                w.push(((f2 - s2 as f64).min(1.0).min(cell) / cell) as f32);
            }
            (first, w)
        })
        .collect()
}

fn linear_weights(n: usize, m: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n as f64 / m as f64;
    (0..m)
        .map(|i| {
            let f = (i as f64 + 0.5) * scale - 0.5;
            let s = f.floor();
            if s < 0.0 {
                (0, vec![1.0])
            } else if s as usize >= n - 1 {
                (n - 1, vec![1.0])
            } else {
                let t = (f - s) as f32;
                (s as usize, vec![1.0 - t, t])
            }
        })
        .collect()
}

fn resample(x: &Img, h: usize, w: usize, wy: &[(usize, Vec<f32>)], wx: &[(usize, Vec<f32>)]) -> Img {
    let c = x.c;
    let mut o = Img::new(h, w, c);
    o.d.par_chunks_mut(w * c).zip(wy.par_iter()).for_each_init(
        || vec![0f32; x.stride()],
        |line, (out, (y0, ky))| {
            line.fill(0.0);
            for (j, k) in ky.iter().enumerate() {
                for (a, v) in line.iter_mut().zip(x.row(y0 + j)) {
                    *a += k * v;
                }
            }
            for (px, (x0, kx)) in out.chunks_exact_mut(c).zip(wx) {
                for (j, k) in kx.iter().enumerate() {
                    for (a, v) in px.iter_mut().zip(&line[(x0 + j) * c..]) {
                        *a += k * v;
                    }
                }
            }
        },
    );
    o
}

/// INTER_AREA when enlarging: flat cells with a linear step where two source pixels meet.
fn area_up_weights(n: usize, m: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n as f64 / m as f64;
    (0..m).map(|i| {
        let s = (i as f64 * scale).floor() as usize;
        let f = ((i + 1) as f64 - (s + 1) as f64 / scale) as f32;
        let f = if f <= 0.0 { 0.0 } else { f - f.floor() };
        if s >= n - 1 { (n - 1, vec![1.0]) } else { (s, vec![1.0 - f, f]) }
    }).collect()
}

/// cv2.resize with INTER_AREA.
pub fn resize_area(x: &Img, h: usize, w: usize) -> Img {
    if (h, w) == (x.h, x.w) {
        return x.clone();
    }
    if h > x.h || w > x.w {
        return resample(x, h, w, &area_up_weights(x.h, h), &area_up_weights(x.w, w));
    }
    resample(x, h, w, &area_weights(x.h, h), &area_weights(x.w, w))
}

/// cv2.resize with INTER_LINEAR.
pub fn resize_linear(x: &Img, h: usize, w: usize) -> Img {
    if (h, w) == (x.h, x.w) {
        return x.clone();
    }
    resample(x, h, w, &linear_weights(x.h, h), &linear_weights(x.w, w))
}

/// Shrinks so the long side is at most `side`; truncates sizes as ColorForge 2.0 does.
pub fn fit_side(x: &Img, side: usize) -> Img {
    let k = (side as f64 / x.h.max(x.w) as f64).min(1.0);
    resize_area(x, ((x.h as f64 * k) as usize).max(1), ((x.w as f64 * k) as usize).max(1))
}

/// numpy.interp for rising xs. On a run of equal xs the last one counts, as in numpy: a flat toe inverts to where it begins.
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if x.is_nan() {
        return x;
    }
    if x < xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let j = xs.partition_point(|&v| v <= x) - 1;
    ys[j] + (x - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])
}

/// numpy.interp over a sorted list of x. Sheet readings wiggle slightly, and where `xs` is not strictly rising the answer depends on
/// the search order, so this searches as numpy does: outwards from the previous answer.
pub fn interp_many(x: impl Iterator<Item = f64>, xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len();
    if n < 5 {
        return x.map(|x| interp(x, xs, ys)).collect();
    }
    let mut guess = 0usize;
    x.map(|x| {
        if x > xs[n - 1] {
            return ys[n - 1];
        }
        if x < xs[0] {
            return ys[0];
        }
        let g = guess.clamp(1, n - 3);
        let (mut lo, mut hi) = (0, n);
        let mut found = None;
        if x < xs[g] {
            if x < xs[g - 1] {
                hi = g - 1;
                if g > 8 && x >= xs[g - 8] { lo = g - 8 }
            } else {
                found = Some(g - 1);
            }
        } else if x < xs[g + 1] {
            found = Some(g);
        } else if x < xs[g + 2] {
            found = Some(g + 1);
        } else {
            lo = g + 2;
            if g + 9 < n && x < xs[g + 8] { hi = g + 8 }
        }
        let j = found.unwrap_or_else(|| {
            while lo < hi {
                let m = lo + (hi - lo) / 2;
                if x >= xs[m] { lo = m + 1 } else { hi = m }
            }
            lo.saturating_sub(1)
        });
        guess = j;
        if j >= n - 1 || xs[j] == x { ys[j] } else { ys[j] + (x - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]) }
    }).collect()
}

/// numpy.percentile (linear), on a copy.
pub fn percentile(v: &[f32], p: f64) -> f64 {
    let mut a = v.to_vec();
    if a.is_empty() {
        return 0.0;
    }
    let t = p / 100.0 * (a.len() - 1) as f64;
    let i = t.floor() as usize;
    let lo = *a.select_nth_unstable_by(i, f32::total_cmp).1 as f64;
    if t == i as f64 {
        return lo;
    }
    let hi = a[i + 1..].iter().copied().fold(f32::INFINITY, f32::min) as f64;
    lo + (t - i as f64) * (hi - lo)
}

/// cv2.remap with INTER_LANCZOS4 and a reflected border; positions are quantised to 1/32 px as OpenCV does.
pub fn remap_lanczos4(x: &Img, map: impl Fn(usize, usize) -> (f32, f32) + Sync) -> Img {
    assert_eq!(x.c, 1);
    let tab: Vec<[f32; 8]> = (0..32).map(|i| lanczos4(i as f32 / 32.0)).collect();
    let mut o = Img::new(x.h, x.w, 1);
    o.d.par_chunks_mut(x.w).enumerate().for_each(|(y, r)| {
        for (i, v) in r.iter_mut().enumerate() {
            let (sx, sy) = map(y, i);
            let (qx, qy) = ((sx * 32.0).round_ties_even() as i64, (sy * 32.0).round_ties_even() as i64);
            let (ix, iy) = ((qx >> 5) as isize - 3, (qy >> 5) as isize - 3);
            let (kx, ky) = (&tab[(qx & 31) as usize], &tab[(qy & 31) as usize]);
            let inside = ix >= 0 && iy >= 0 && ix + 8 <= x.w as isize && iy + 8 <= x.h as isize;
            let mut s = 0.0;
            for (j, wy) in ky.iter().enumerate() {
                let mut t = 0.0;
                if inside {
                    let row = &x.row(iy as usize + j)[ix as usize..ix as usize + 8];
                    for (a, b) in row.iter().zip(kx) {
                        t += a * b;
                    }
                } else {
                    let row = x.row(border_index(iy + j as isize, x.h, Border::Reflect).unwrap());
                    for (q, b) in kx.iter().enumerate() {
                        t += row[border_index(ix + q as isize, x.w, Border::Reflect).unwrap()] * b;
                    }
                }
                s += t * wy;
            }
            *v = s;
        }
    });
    o
}

fn lanczos4(x: f32) -> [f32; 8] {
    const S45: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const CS: [[f64; 2]; 8] = [[1., 0.], [-S45, -S45], [0., 1.], [S45, -S45], [-1., 0.], [S45, S45], [0., -1.], [-S45, S45]];
    let mut c = [0f32; 8];
    if x < f32::EPSILON {
        c[3] = 1.0;
        return c;
    }
    let y0 = -(x as f64 + 3.0) * std::f64::consts::FRAC_PI_4;
    let (s0, c0) = y0.sin_cos();
    let mut sum = 0f32;
    for (i, v) in c.iter_mut().enumerate() {
        let y = -(x as f64 + 3.0 - i as f64) * std::f64::consts::FRAC_PI_4;
        *v = ((CS[i][0] * s0 + CS[i][1] * c0) / (y * y)) as f32;
        sum += *v;
    }
    c.map(|v| v / sum)
}

#[cfg(test)]
mod interp_tests {
    use super::interp;
    #[test]
    fn flat_toe_uses_the_last_equal_point() {
        // numpy.interp([-1, 0, .5, 1, 2], [0, 0, 0, 1, 1], [4, 3, 2, 1, 0]) = [4, 2, 1.5, 0, 0]
        let (x, y) = ([0.0, 0.0, 0.0, 1.0, 1.0], [4.0, 3.0, 2.0, 1.0, 0.0]);
        assert_eq!([-1.0, 0.0, 0.5, 1.0, 2.0].map(|v| interp(v, &x, &y)), [4.0, 2.0, 1.5, 0.0, 0.0]);
    }
}

/// A Gaussian wide enough to lose nothing on a smaller picture is run there: same result within rounding, at a fraction of the work.
pub fn broad_gaussian(x: &Img, sigma: f64) -> Img {
    let k = (sigma / 12.0).floor();
    if k < 2.0 {
        return gaussian(x, sigma, Border::Reflect);
    }
    let (h, w) = (((x.h as f64 / k).round() as usize).max(1), ((x.w as f64 / k).round() as usize).max(1));
    let s = sigma * (w as f64 / x.w as f64);
    // shrinking (box, 1/12) and enlarging (tent, 1/6) blur a little themselves
    resize_linear(&gaussian(&resize_area(x, h, w), (s * s - 0.25).sqrt(), Border::Reflect), x.h, x.w)
}
