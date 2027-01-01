//! Edge-aware Bayer demosaic on 16-bit values, equal to OpenCV's COLOR_Bayer*2RGB_EA that 2.0 used.
use cf_core::Img;
use rayon::prelude::*;

const SCALE: f32 = 60000.0;

/// pattern: DNG CFAPattern of the 2x2 block (0 = R, 1 = G, 2 = B).
pub fn bayer(cfa: &Img, pattern: [u8; 4]) -> Img {
    let (h, w) = (cfa.h, cfa.w);
    let u: Vec<i32> = cfa.d.par_iter().map(|&v| (v * SCALE).clamp(0.0, 65535.0) as i32).collect();
    let mut o = Img::new(h, w, 3);
    if h < 3 || w < 3 {
        return o;
    }
    let inner = |y: usize, x: usize| -> [f32; 3] {
        let i = y * w + x;
        let (l, r, t, b) = (u[i - 1], u[i + 1], u[i - w], u[i + w]);
        let c = pattern[(y % 2) * 2 + x % 2] as usize;
        let mut p = [0i32; 3];
        if c == 1 {
            // the other colour of this row sits left and right
            let side = pattern[(y % 2) * 2 + (x + 1) % 2] as usize;
            p[1] = u[i];
            p[side] = (l + r + 1) >> 1;
            p[2 - side] = (t + b + 1) >> 1;
        } else {
            p[c] = u[i];
            p[1] = if (l - r).abs() > (t - b).abs() { (t + b + 1) >> 1 } else { (l + r + 1) >> 1 };
            p[2 - c] = (u[i - w - 1] + u[i - w + 1] + u[i + w - 1] + u[i + w + 1] + 2) >> 2;
        }
        p.map(|v| v as f32 / SCALE)
    };
    // the outer ring repeats its inner neighbour
    o.d.par_chunks_mut(w * 3).enumerate().for_each(|(y, r)| {
        for (x, p) in r.chunks_exact_mut(3).enumerate() {
            p.copy_from_slice(&inner(y.clamp(1, h - 2), x.clamp(1, w - 2)));
        }
    });
    o
}
