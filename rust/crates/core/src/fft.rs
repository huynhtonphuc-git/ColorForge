//! 2-D real FFT filters on reflect-padded images.
use crate::ops::{border_index, Border};
use crate::Img;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use rustfft::{num_complex::Complex32, FftPlanner};

/// Smallest 5-smooth number >= n (scipy.fft.next_fast_len for real input).
pub fn next_fast_len(n: usize) -> usize {
    (n.max(1)..)
        .find(|&m| {
            let mut k = m;
            for p in [2, 3, 5] {
                while k % p == 0 {
                    k /= p;
                }
            }
            k == 1
        })
        .unwrap()
}

/// A padded transform size and its frequency grid.
pub struct Plan {
    pub pad: usize,
    pub h: usize,
    pub w: usize,
    /// cycles per um, h rows of w / 2 + 1
    pub freq: Vec<f32>,
}

impl Plan {
    pub fn new(h: usize, w: usize, pad: usize, pitch_um: f64) -> Plan {
        let (fh, fw) = (next_fast_len(h + 2 * pad), next_fast_len(w + 2 * pad));
        let cols = fw / 2 + 1;
        let mut freq = vec![0f32; fh * cols];
        freq.par_chunks_mut(cols).enumerate().for_each(|(y, r)| {
            let fy = if y < fh.div_ceil(2) { y as f64 } else { y as f64 - fh as f64 } / (fh as f64 * pitch_um);
            for (x, v) in r.iter_mut().enumerate() {
                let fx = x as f64 / (fw as f64 * pitch_um);
                *v = (fy * fy + fx * fx).sqrt() as f32;
            }
        });
        Plan { pad, h: fh, w: fw, freq }
    }

    /// A transfer function of frequency (cycles per um), evaluated on the grid.
    pub fn transfer(&self, f: impl Fn(f32) -> f32 + Sync + Send) -> Vec<f32> {
        self.freq.par_iter().map(|&v| f(v)).collect()
    }

    /// Filters a one-channel image by a real transfer function.
    pub fn filter(&self, x: &Img, t: &[f32]) -> Img {
        assert_eq!(x.c, 1);
        let (h, w, pad, cols) = (self.h, self.w, self.pad, self.w / 2 + 1);
        let mut planner = RealFftPlanner::<f32>::new();
        let (fwd, inv) = (planner.plan_fft_forward(w), planner.plan_fft_inverse(w));
        let mut cp = FftPlanner::<f32>::new();
        let (cf, ci) = (cp.plan_fft_forward(h), cp.plan_fft_inverse(h));
        let zero = Complex32::default();
        let mut spec = vec![zero; h * cols];
        let xi: Vec<usize> = (0..w).map(|i| border_index(i as isize - pad as isize, x.w, Border::Reflect).unwrap()).collect();
        spec.par_chunks_mut(cols).enumerate().for_each_init(
            || (vec![0f32; w], fwd.make_scratch_vec()),
            |(buf, scratch), (y, o)| {
                let src = x.row(border_index(y as isize - pad as isize, x.h, Border::Reflect).unwrap());
                for (b, &i) in buf.iter_mut().zip(&xi) {
                    *b = src[i];
                }
                fwd.process_with_scratch(buf, o, scratch).unwrap();
            },
        );
        // columns, as rows of the transposed spectrum
        let mut tr = vec![zero; h * cols];
        tr.par_chunks_mut(h * 8).enumerate().for_each_init(
            || vec![zero; cf.get_inplace_scratch_len().max(ci.get_inplace_scratch_len())],
            |scratch, (b, block)| {
                let n = block.len() / h;
                for y in 0..h {
                    for j in 0..n {
                        block[j * h + y] = spec[y * cols + b * 8 + j];
                    }
                }
                for (j, col) in block.chunks_exact_mut(h).enumerate() {
                    cf.process_with_scratch(col, scratch);
                    for (y, v) in col.iter_mut().enumerate() {
                        *v *= t[y * cols + b * 8 + j];
                    }
                    ci.process_with_scratch(col, scratch);
                }
            },
        );
        let norm = 1.0 / (h as f32 * w as f32);
        let mut out = Img::new(x.h, x.w, 1);
        out.d.par_chunks_mut(x.w).enumerate().for_each_init(
            || (vec![zero; cols], vec![0f32; w], inv.make_scratch_vec()),
            |(line, buf, scratch), (y, o)| {
                for (i, v) in line.iter_mut().enumerate() {
                    *v = tr[i * h + y + pad];
                }
                line[0].im = 0.0;
                if w % 2 == 0 {
                    line[cols - 1].im = 0.0;
                }
                inv.process_with_scratch(line, buf, scratch).unwrap();
                for (a, b) in o.iter_mut().zip(&buf[pad..]) {
                    *a = b * norm;
                }
            },
        );
        out
    }
}
