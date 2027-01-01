//! Bayer demosaic by directional linear minimum mean square error estimation (Zhang and Wu, "Color demosaicking via directional linear
//! minimum mean square-error estimation", IEEE Trans. Image Processing 14, 2005), written from the paper.
//! It works on white-balanced square roots: there the colours follow each other across an edge, and noise is even.
//! Measured sites keep their own numbers exactly.
use cf_core::conv::Place;
use cf_core::fast::simd;
use cf_core::ops::{border_index, Border};
use cf_core::Img;
use rayon::prelude::*;

/// Side of a tile, so that its planes stay in the cache, and how far its edge is from pixels that are right.
const S: usize = 160;
const M: usize = 12;
/// Where the root turns into a straight line towards black. A root of noise averages too low, and this keeps that below 0.1 % of the level.
const TOE: f32 = 0.03;
/// Low-pass filter of the paper, along one direction.
const SMOOTH: [f32; 9] = [4.0 / 128.0, 9.0 / 128.0, 15.0 / 128.0, 23.0 / 128.0, 26.0 / 128.0, 23.0 / 128.0, 15.0 / 128.0, 9.0 / 128.0, 4.0 / 128.0];

/// Square root with a toe, odd around zero: noise below black stays.
pub(crate) fn root(v: f32) -> f32 { ((v.abs() + TOE).sqrt() - TOE.sqrt()).copysign(v) }
pub(crate) fn square(v: f32) -> f32 { let a = v.abs() + TOE.sqrt(); (a * a - TOE).copysign(v) }

type Plane = Vec<f32>;

/// Runs f(row of o, index of its first number) for rows and columns r..S - r.
#[inline(always)]
fn rows(o: &mut Plane, r: usize, f: impl Fn(&mut [f32], usize)) {
    for y in r..S - r { let q = y * S + r; f(&mut o[q..q + S - 2 * r], q) }
}

/// +1 and -1 in turn.
const TURNS: [f32; S + 1] = { let mut t = [1.0; S + 1]; let mut i = 1; while i <= S { t[i] = -1.0; i += 2 } t };

struct Tile {
    /// the mosaic
    p: Plane,
    /// for both directions: green minus the other colour, its best estimate, and how wrong that is likely to be
    d: [Plane; 2],
    best: [Plane; 2],
    err: [Plane; 2],
    smooth: Plane,
    /// at red and blue sites: green minus the colour measured there
    own: Plane,
    /// and green minus the third colour
    other: Plane,
}

impl Tile {
    fn new() -> Tile {
        let n = || vec![0.0; S * S];
        Tile { p: n(), d: [n(), n()], best: [n(), n()], err: [n(), n()], smooth: n(), own: n(), other: n() }
    }

    /// Fills `own` and `other`. green: whether the tile's first site is a green one.
    #[inline(always)]
    fn run(&mut self, green: bool) {
        let Tile { p, d, best, err, smooth, own, other } = self;
        for (((d, best), err), s) in d.iter_mut().zip(best.iter_mut()).zip(err.iter_mut()).zip([1, S]) {
            rows(d, 2, |o, q| {
                let n = o.len();
                let at = |k: usize| &p[q + k * s - 2 * s..][..n];
                let (a, b, c, d, e) = (at(0), at(1), at(2), at(3), at(4));
                let sign = &TURNS[(q / S + q % S + green as usize) % 2..][..n];
                for i in 0..n { o[i] = (0.5 * (b[i] - c[i] + d[i]) - 0.25 * (a[i] + e[i])) * sign[i] }
            });
            rows(smooth, 6, |o, q| {
                o.fill(0.0);
                for k in 0..9 { o.iter_mut().zip(&d[q + k * s - 4 * s..]).for_each(|(o, v)| *o += SMOOTH[k] * v) }
            });
            for y in 10..S - 10 {
                const N: usize = S - 20;
                let q = y * S + 10;
                let (mut mean, mut signal, mut noise) = ([0f32; N], [1e-8f32; N], [1e-8f32; N]);
                for k in 0..9 { mean.iter_mut().zip(&smooth[q + k * s - 4 * s..]).for_each(|(m, v)| *m += v * (1.0 / 9.0)) }
                for k in 0..9 {
                    let (f, d) = (&smooth[q + k * s - 4 * s..][..N], &d[q + k * s - 4 * s..][..N]);
                    for i in 0..N {
                        let (a, b) = (f[i] - mean[i], d[i] - f[i]);
                        signal[i] += a * a;
                        noise[i] += b * b;
                    }
                }
                let (f, o, e) = (&smooth[q..][..N], &mut best[q..][..N], &mut err[q..][..N]);
                for i in 0..N {
                    let k = signal[i] / (signal[i] + noise[i]);
                    o[i] = mean[i] + k * (f[i] - mean[i]);
                    e[i] = k * noise[i];
                }
            }
        }
        rows(own, 10, |o, q| {
            let n = o.len();
            let (a, b, u, v) = (&best[0][q..][..n], &best[1][q..][..n], &err[0][q..][..n], &err[1][q..][..n]);
            for i in 0..n { o[i] = (a[i] * v[i] + b[i] * u[i]) / (u[i] + v[i]) }
        });
        // the third colour lies on the diagonals: trust the one along which the mosaic and green change less
        rows(other, 11, |o, q| {
            let n = o.len();
            let (c, g) = (&own[q..][..n], &p[q..][..n]);
            let (a0, a1, b0, b1) = (&own[q - S - 1..][..n], &own[q + S + 1..][..n], &own[q - S + 1..][..n], &own[q + S - 1..][..n]);
            let (p0, p1, r0, r1) = (&p[q - S - 1..][..n], &p[q + S + 1..][..n], &p[q - S + 1..][..n], &p[q + S - 1..][..n]);
            for i in 0..n {
                let g2 = 2.0 * (g[i] + c[i]);
                let u = (p0[i] - p1[i]).abs() + (g2 - p0[i] - a0[i] - p1[i] - a1[i]).abs() + 1e-4;
                let v = (r0[i] - r1[i]).abs() + (g2 - r0[i] - b0[i] - r1[i] - b1[i]).abs() + 1e-4;
                o[i] = 0.5 * ((a0[i] + a1[i]) * v + (b0[i] + b1[i]) * u) / (u + v);
            }
        });
    }
}

/// pattern: DNG CFAPattern of the 2x2 block (0 = R, 1 = G, 2 = B). wb: the gains under which greys are equal; the result is without them.
pub fn bayer(cfa: &Img, pattern: [u8; 4], wb: [f32; 3]) -> Img {
    let (h, w) = (cfa.h, cfa.w);
    let mut out = Img::new(h, w, 3);
    let to = Place::new(&mut out.d);
    let colour = |y: usize, x: usize| pattern[y % 2 * 2 + x % 2] as usize;
    let back = wb.map(|g| 1.0 / g);
    const IN: usize = S - 2 * M;
    (0..h.div_ceil(IN) * w.div_ceil(IN)).into_par_iter().for_each_init(Tile::new, |t, i| {
        let (y0, x0) = (i / w.div_ceil(IN) * IN, i % w.div_ceil(IN) * IN);
        simd(|| {
            // mirrored at the borders, which keeps the order of the colours
            let src = |p: usize, n: usize| border_index(p as isize - M as isize, n, Border::Reflect101).unwrap();
            for (y, r) in t.p.chunks_exact_mut(S).enumerate() {
                let line = cfa.row(src(y0 + y, h));
                if x0 >= M && x0 + S - M <= w { r.copy_from_slice(&line[x0 - M..][..S]) } else { r.iter_mut().enumerate().for_each(|(x, v)| *v = line[src(x0 + x, w)]) }
                let g = [wb[colour(y, 0)], wb[colour(y, 1)]];
                r.chunks_exact_mut(2).for_each(|v| { v[0] = root(v[0] * g[0]); v[1] = root(v[1] * g[1]) });
            }
            t.run(pattern[0] == 1);
            let (own, other) = (&t.own, &t.other);
            for y in 0..IN.min(h - y0) {
                let line = &cfa.row(y0 + y)[x0..w.min(x0 + IN)];
                // SAFETY: every tile writes its own part of the picture
                let o = unsafe { to.at(((y0 + y) * w + x0) * 3).slice(line.len() * 3) };
                for (x, (o, v)) in o.chunks_exact_mut(3).zip(line).enumerate() {
                    let (q, c) = ((y + M) * S + x + M, colour(y, x));
                    if c == 1 {
                        let side = colour(y, x + 1);
                        for (k, a) in [(side, 1), (2 - side, S)] {
                            o[k] = square(t.p[q] - 0.5 * (own[q - a] + own[q + a])) * back[k];
                        }
                    } else {
                        let g = t.p[q] + own[q];
                        o[1] = square(g) * back[1];
                        o[2 - c] = square(g - other[q]) * back[2 - c];
                    }
                    o[c] = *v;
                }
            }
        });
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greys_stay_grey_and_sites_stay_exact() {
        let (h, w) = (154, 330);
        let wb = [2.0, 1.0, 1.5];
        for pattern in [[0u8, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]] {
            let c = |i: usize| pattern[i / w % 2 * 2 + i % w % 2] as usize;
            // a grey ramp with an edge, and a little below black
            let grey = |i: usize| -0.01 + 0.3 * (i / w) as f32 / h as f32 + if i % w > 100 { 0.4 } else { 0.0 };
            let cfa = Img { h, w, c: 1, d: (0..h * w).map(|i| grey(i) / wb[c(i)]).collect() };
            let o = bayer(&cfa, pattern, wb);
            for (i, p) in o.d.chunks_exact(3).enumerate() {
                assert_eq!(p[c(i)], cfa.d[i]);
                let v: [f32; 3] = std::array::from_fn(|k| p[k] * wb[k]);
                assert!(v.iter().all(|v| (v - grey(i)).abs() < 0.03), "{pattern:?} {} {}: {v:?} {}", i / w, i % w, grey(i));
            }
        }
    }
}
