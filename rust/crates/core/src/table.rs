//! Uniform lookup tables and 3-D colour tables.
use crate::ops::interp_many;
use crate::Img;

/// Linear interpolation on a uniform grid, clamped at the ends.
#[derive(Clone)]
pub struct Table {
    pub x0: f64,
    pub step: f64,
    pub v: Vec<f32>,
}

impl Table {
    #[inline]
    pub fn at(&self, x: f32) -> f32 {
        let t = (x as f64 - self.x0) / self.step;
        let n = self.v.len();
        if !(t > 0.0) {
            self.v[0]
        } else if t >= (n - 1) as f64 {
            self.v[n - 1]
        } else {
            let k = t as usize;
            let f = t - k as f64;
            (self.v[k] as f64 + f * (self.v[k + 1] as f64 - self.v[k] as f64)) as f32
        }
    }
}

/// Dye-amount curves per layer, forward (log H to amount) and inverse.
pub struct Curves {
    pub fwd: [Table; 3],
    pub inv: [Table; 3],
    pub amax: [f32; 3],
}

impl Curves {
    pub fn new(loge: &[f64], amounts: [&[f64]; 3]) -> Curves {
        const N: usize = 8192;
        let lin = |a: f64, b: f64| (0..N).map(move |i| if i == N - 1 { b } else { a + i as f64 * ((b - a) / (N - 1) as f64) });
        let (x0, x1) = (loge[0], *loge.last().unwrap());
        let rev = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
        let narrow = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<_>>();
        let ext = |v: &[f64]| (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        Curves {
            fwd: amounts.map(|a| Table { x0, step: (x1 - x0) / (N - 1) as f64, v: narrow(interp_many(lin(x0, x1), loge, a)) }),
            inv: amounts.map(|a| {
                let (lo, hi) = ext(a);
                let (ra, rl) = (rev(a), rev(loge));
                Table { x0: lo, step: (hi - lo) / (N - 1) as f64, v: narrow(interp_many(lin(lo, hi), &ra, &rl)) }
            }),
            amax: amounts.map(|a| ext(a).1 as f32),
        }
    }
}

/// A cube of RGB values over three axes with the same uniform grid.
#[derive(Clone)]
pub struct Lut3 {
    pub lo: f32,
    pub hi: f32,
    pub n: usize,
    pub v: Vec<[f32; 3]>,
}

impl Lut3 {
    /// Trilinear lookup.
    #[inline]
    pub fn at(&self, p: [f32; 3]) -> [f32; 3] {
        let k = (self.n - 1) as f32 / (self.hi - self.lo);
        self.at_grid(p.map(|v| (v.clamp(self.lo, self.hi) - self.lo) * k))
    }

    /// Trilinear lookup at a position in grid steps (0..=n-1).
    #[inline]
    pub fn at_grid(&self, t: [f32; 3]) -> [f32; 3] {
        let n = self.n;
        let i = t.map(|v| (v as usize).min(n - 2));
        let f = [t[0] - i[0] as f32, t[1] - i[1] as f32, t[2] - i[2] as f32];
        let b = (i[0] * n + i[1]) * n + i[2];
        let mut o = [0f32; 3];
        for (off, w) in [(0, (1.0 - f[0]) * (1.0 - f[1])), (n, (1.0 - f[0]) * f[1]), (n * n, f[0] * (1.0 - f[1])), (n * n + n, f[0] * f[1])] {
            let (p, q) = (&self.v[b + off], &self.v[b + off + 1]);
            for c in 0..3 {
                o[c] += w * (p[c] * (1.0 - f[2]) + q[c] * f[2]);
            }
        }
        o
    }

    pub fn apply(&self, x: &Img) -> Img {
        let mut o = x.clone();
        o.each_px(|p| p.copy_from_slice(&self.at([p[0], p[1], p[2]])));
        o
    }
}
