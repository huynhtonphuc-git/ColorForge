//! An image of f32 samples, rows first, channels interleaved.
use rayon::prelude::*;

#[derive(Clone, Debug, Default)]
pub struct Img {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub d: Vec<f32>,
}

impl Img {
    pub fn new(h: usize, w: usize, c: usize) -> Img {
        Img { h, w, c, d: vec![0.0; h * w * c] }
    }

    pub fn stride(&self) -> usize {
        self.w * self.c
    }

    pub fn row(&self, y: usize) -> &[f32] {
        &self.d[y * self.stride()..(y + 1) * self.stride()]
    }

    pub fn at(&self, y: usize, x: usize, c: usize) -> f32 {
        self.d[(y * self.w + x) * self.c + c]
    }

    pub fn plane(&self, c: usize) -> Img {
        Img { h: self.h, w: self.w, c: 1, d: self.d.par_iter().skip(c).step_by(self.c).copied().collect() }
    }

    pub fn set_plane(&mut self, c: usize, p: &Img) {
        assert_eq!((self.h, self.w, 1), (p.h, p.w, p.c));
        let n = self.c;
        self.d.par_chunks_exact_mut(n).zip(p.d.par_iter()).for_each(|(a, b)| a[c] = *b);
    }

    pub fn map(&self, f: impl Fn(f32) -> f32 + Sync + Send) -> Img {
        Img { h: self.h, w: self.w, c: self.c, d: self.d.par_iter().map(|&x| f(x)).collect() }
    }

    /// Runs f on every pixel's channels, in parallel.
    pub fn each_px(&mut self, f: impl Fn(&mut [f32]) + Sync + Send) {
        let s = self.stride().max(1);
        let c = self.c;
        self.d.par_chunks_mut(s).for_each(|r| r.chunks_exact_mut(c).for_each(&f));
    }

    pub fn crop(&self, y0: usize, x0: usize, h: usize, w: usize) -> Img {
        assert!(y0 + h <= self.h && x0 + w <= self.w, "crop outside the image");
        let mut d = Vec::with_capacity(h * w * self.c);
        for y in y0..y0 + h {
            d.extend_from_slice(&self.row(y)[x0 * self.c..(x0 + w) * self.c]);
        }
        Img { h, w, c: self.c, d }
    }

    /// Counter-clockwise quarter turns, like numpy.rot90.
    pub fn rot90(&self, k: usize) -> Img {
        let (h, w, c) = (self.h, self.w, self.c);
        let k = k % 4;
        if k == 0 {
            return self.clone();
        }
        let (oh, ow) = if k == 2 { (h, w) } else { (w, h) };
        let mut o = Img::new(oh, ow, c);
        o.d.par_chunks_mut(ow * c).enumerate().for_each(|(y, r)| {
            for x in 0..ow {
                let (sy, sx) = match k {
                    1 => (x, w - 1 - y),
                    2 => (h - 1 - y, w - 1 - x),
                    _ => (h - 1 - x, y),
                };
                let s = (sy * w + sx) * c;
                r[x * c..(x + 1) * c].copy_from_slice(&self.d[s..s + c]);
            }
        });
        o
    }

    pub fn bytes(&self) -> usize {
        self.d.len() * 4
    }
}
