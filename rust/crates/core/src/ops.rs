//! Blur, resize and lookups with the same definitions as the OpenCV calls of ColorForge 2.0.
use crate::fast::Fast;
use crate::{fast::simd, Img};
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
    let k: Vec<f64> = (0..n).map(|i| (-0.5 * ((i as f64 - m) / sigma).powi(2)).qexp()).collect();
    let s: f64 = k.iter().sum();
    k.iter().map(|v| (v / s) as f32).collect()
}

/// o = mid k0 + (lo1 + hi1) k1 + (lo2 + hi2) k2 + ..., the terms added in this order.
#[inline(always)]
fn add_pairs<'a>(o: &mut [f32], mid: &[f32], k: &[f32], pair: impl Fn(usize) -> (&'a [f32], &'a [f32])) {
    let n = o.len();
    let mid = &mid[..n];
    for i in 0..n { o[i] = mid[i] * k[0] }
    let mut j = 1;
    while j + 4 <= k.len() {
        let [(a, b), (c, d), (e, f), (g, h)] = [0, 1, 2, 3].map(|q| { let (l, u) = pair(j + q); (&l[..n], &u[..n]) });
        let (p, q, r, s) = (k[j], k[j + 1], k[j + 2], k[j + 3]);
        for i in 0..n { o[i] = o[i] + p * (a[i] + b[i]) + q * (c[i] + d[i]) + r * (e[i] + f[i]) + s * (g[i] + h[i]) }
        j += 4;
    }
    while j < k.len() {
        let ((a, b), p) = (pair(j), k[j]);
        let (a, b) = (&a[..n], &b[..n]);
        for i in 0..n { o[i] += p * (a[i] + b[i]) }
        j += 1;
    }
}

/// Separable filter with a symmetric kernel, along both axes.
pub fn sep_filter(x: &Img, k: &[f32], b: Border) -> Img {
    let mut o = Img::new(x.h, x.w, x.c);
    sep_filter_to(x, k, b, &mut o);
    o
}

/// The same into a picture that exists already. Worked through in blocks that stay in the processor's cache, each with its own rows filtered
/// along x first: main memory is slower than the sums.
pub fn sep_filter_to(x: &Img, k: &[f32], b: Border, out: &mut Img) {
    const BLOCK: usize = 2048;
    assert_eq!((x.h, x.w, x.c), (out.h, out.w, out.c));
    let (h, w, c, r) = (x.h, x.w, x.c, k.len() / 2);
    let (s, half) = (x.stride(), &k[r..]);
    let rows = (4 * r).clamp(32, 256);
    // one row's numbers a..e filtered along x
    let across = |src: &[f32], a: usize, e: usize, ext: &mut Vec<f32>, o: &mut [f32]| {
        let m = r * c;
        if a >= m && e + m <= s { return add_pairs(o, &src[a..], half, |j| (&src[a - j * c..], &src[a + j * c..])) }
        ext.clear();
        for i in a..e + 2 * m {
            let i = i as isize - m as isize;
            let (px, ch) = (i.div_euclid(c as isize), i.rem_euclid(c as isize) as usize);
            ext.push(border_index(px, w, b).map_or(0.0, |p| src[p * c + ch]));
        }
        let ext = &ext[..];
        add_pairs(o, &ext[m..], half, |j| (&ext[m - j * c..], &ext[m + j * c..]))
    };
    out.d.par_chunks_mut(s * rows).enumerate().for_each_init(
        || (vec![0f32; (rows + 2 * r) * BLOCK], vec![]),
        |(t, ext), (n, part)| simd(|| {
            let (y0, count) = (n * rows, part.len() / s);
            for a in (0..s).step_by(BLOCK) {
                let e = (a + BLOCK).min(s);
                for (i, t) in t.chunks_exact_mut(BLOCK).take(count + 2 * r).enumerate() {
                    match border_index((y0 + i) as isize - r as isize, h, b) {
                        Some(y) => across(x.row(y), a, e, ext, &mut t[..e - a]),
                        None => t.fill(0.0),
                    }
                }
                let t = &t[..];
                for (y, o) in part.chunks_mut(s).enumerate() {
                    let at = (y + r) * BLOCK;
                    add_pairs(&mut o[a..e], &t[at..], half, |j| (&t[at - j * BLOCK..], &t[at + j * BLOCK..]));
                }
            }
        }),
    );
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
        |line, (out, (y0, ky))| simd(|| {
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
        }),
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

/// Moves every pixel: map gives, for an output row and column, where each of the C channels comes from (x, y). Lanczos over 8 x 8 pixels with
/// OpenCV's weights, borders mirrored. Positions are kept exact; OpenCV rounds them to 1/32 pixel.
pub fn remap_lanczos4<const C: usize>(x: &Img, map: impl Fn(usize, usize) -> [[f64; 2]; C] + Sync) -> Img {
    assert_eq!(x.c, C);
    static TAB: std::sync::OnceLock<Vec<[f32; 8]>> = std::sync::OnceLock::new();
    // straight lines between 1024 steps are right to 1e-6
    const N: usize = 1024;
    let tab = TAB.get_or_init(|| (0..=N).map(|i| lanczos4(i as f64 / N as f64)).collect());
    let weights = |p: f64| -> (isize, [f32; 8]) {
        let (i, f) = (p.floor(), (p - p.floor()) * N as f64);
        let (k, t) = ((f as usize).min(N - 1), f.fract() as f32);
        let (a, b) = (&tab[k], &tab[k + 1]);
        (i as isize - 3, std::array::from_fn(|j| a[j] + t * (b[j] - a[j])))
    };
    let mut o = Img::new(x.h, x.w, C);
    o.d.par_chunks_mut(x.w * C).enumerate().for_each(|(y, r)| simd(|| {
        for (i, v) in r.as_chunks_mut::<C>().0.iter_mut().enumerate() {
            let at = map(y, i);
            // the 8 x 8 pixels, their weights and the sum for every channel
            let sum = |p: [f64; 2]| -> [f32; C] {
                let ((ix, kx), (iy, ky)) = (weights(p[0]), weights(p[1]));
                let inside = ix >= 0 && iy >= 0 && ix + 8 <= x.w as isize && iy + 8 <= x.h as isize;
                let mut s = [0f32; C];
                for (j, wy) in ky.iter().enumerate() {
                    let mut t = [0f32; C];
                    if inside {
                        let row = &x.row(iy as usize + j)[ix as usize * C..][..8 * C];
                        for (a, b) in row.as_chunks::<C>().0.iter().zip(&kx) { for c in 0..C { t[c] += a[c] * b } }
                    } else {
                        let row = x.row(border_index(iy + j as isize, x.h, Border::Reflect).unwrap());
                        for (q, b) in kx.iter().enumerate() {
                            let k = border_index(ix + q as isize, x.w, Border::Reflect).unwrap() * C;
                            for c in 0..C { t[c] += row[k + c] * b }
                        }
                    }
                    for c in 0..C { s[c] += t[c] * wy }
                }
                s
            };
            *v = if at.iter().all(|p| *p == at[0]) { sum(at[0]) } else { std::array::from_fn(|c| sum(at[c])[c]) };
        }
    }));
    o
}

fn lanczos4(x: f64) -> [f32; 8] {
    use std::f64::consts::{FRAC_1_SQRT_2 as S45, FRAC_PI_4};
    const CS: [[f64; 2]; 8] = [[1., 0.], [-S45, -S45], [0., 1.], [S45, -S45], [-1., 0.], [S45, S45], [0., -1.], [-S45, S45]];
    if x == 0.0 || x == 1.0 { return std::array::from_fn(|i| (i == 3 + x as usize) as u8 as f32) }
    let (s0, c0) = (-(x + 3.0) * FRAC_PI_4).sin_cos();
    let c: [f64; 8] = std::array::from_fn(|i| (CS[i][0] * s0 + CS[i][1] * c0) / ((x + 3.0 - i as f64) * FRAC_PI_4).powi(2));
    let sum: f64 = c.iter().sum();
    c.map(|v| (v / sum) as f32)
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
