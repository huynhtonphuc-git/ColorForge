//! Dye-cloud grain that reads the data sheet's RMS granularity through a 48 um aperture at any pixel pitch.
use cf_core::fast::Fast;
use crate::stock::{inverse, Common, Stock, WAVES};
use cf_core::{grain::*, rng::Rng, Img};
use rayon::prelude::*;

const LAYER_CORR: f64 = 0.15;

/// Dye amounts of a neutral at gross visual density 1.0, and the visual density's slope per dye there.
fn iso_reference(st: &Stock, c: &Common) -> ([f64; 3], [f64; 3]) {
    let vis = |a: [f64; 3]| -st.spectrum(a, 1.0).iter().take(WAVES).zip(&c.visual).map(|(d, v)| cf_core::fast::wide::exp10(-d) * v).sum::<f64>().max(1e-12).qlog10();
    let v: Vec<f64> = (0..st.loge.len()).map(|i| vis([st.amounts[0][i], st.amounts[1][i], st.amounts[2][i]])).collect();
    let a: [f64; 3] = std::array::from_fn(|k| inverse(1.0, &st.amounts[k], &v));
    let v0 = vis(a);
    (a, std::array::from_fn(|k| { let mut b = a; b[k] += 1e-4; (vis(b) - v0) / 1e-4 }))
}

pub fn apply(st: &Stock, common: &Common, log_h: &Img, pitch: f64, cloud_um: f64, strength: f64, seed: u32) -> Img {
    let (h, w) = (log_h.h, log_h.w);
    let mut rng = Rng::new(seed);
    let (sig, clump) = (cloud_um / pitch, CLUMP_UM / pitch);
    let (vf, vc, wc) = (aperture_variance(cloud_um, pitch, APERTURE_UM), aperture_variance(CLUMP_UM, pitch, APERTURE_UM), CLUMP_WEIGHT);
    let var = ((1.0 - wc) * vf + wc * vc).max(1e-12);
    let rho = ((1.0 - wc) * vf * LAYER_CORR + wc * vc * CLUMP_CORR) / var;
    let (a_ref, dv) = iso_reference(st, common);
    let raw = a_ref.map(|a| a.max(1e-4).sqrt());
    let v: [f64; 3] = std::array::from_fn(|k| dv[k] * raw[k]);
    let (s2, s1) = (v.iter().map(|x| x * x).sum::<f64>(), v.iter().sum::<f64>());
    let scale = st.rms / 1000.0 / var.sqrt() * strength / (s2 + rho * (s1 * s1 - s2)).max(1e-12).sqrt();
    let shared = cloud_field(h, w, sig, &mut rng);
    let shared_clump = cloud_field(h, w, clump, &mut rng);
    let f = |x: f64| x.sqrt() as f32;
    let (c0, c1, m0, m1, n0, n1) = (f(LAYER_CORR), f(1.0 - LAYER_CORR), f(CLUMP_CORR), f(1.0 - CLUMP_CORR), f(1.0 - wc), f(wc));
    let mut out = Img::new(h, w, 3);
    for k in 0..3 {
        let (fine, big) = (cloud_field(h, w, sig, &mut rng), cloud_field(h, w, clump, &mut rng));
        let (ar, am) = (a_ref[k].max(1e-4) as f32, st.curves.amax[k].max(1e-4));
        let den = (ar as f64 * (1.0 - 0.45 * (ar / am) as f64).max(0.15)) as f32;
        let sref = (raw[k] * scale) as f32;
        let (fwd, inv) = (&st.curves.fwd[k], &st.curves.inv[k]);
        out.d.par_chunks_mut(w * 3).enumerate().for_each(|(y, o)| {
            let (src, i0) = (log_h.row(y), y * w);
            for x in 0..w {
                let i = i0 + x;
                let a = fwd.at(src[x * 3 + k]).max(1e-4);
                // crowded emulsion (Trabka 1971): rises as sqrt(a), levels in the shadows
                let s = sref * (a * (1.0 - 0.45 * a / am).max(0.15) / den).sqrt();
                let n = n0 * (c0 * shared.d[i] + c1 * fine.d[i]) + n1 * (m0 * shared_clump.d[i] + m1 * big.d[i]);
                // compound-Poisson skew
                let q = (s / a / 3.0).min(0.55);
                let n = if q >= 0.02 {
                    let q2 = q * q;
                    ((q * n).qexp() - (0.5 * q2).qexp()) / ((q2.qexp() - 1.0) * q2.qexp()).sqrt()
                } else {
                    n + 0.5 * q * (n * n - 1.0)
                };
                o[x * 3 + k] = inv.at((a + s * n).max(0.0));
            }
        });
    }
    out
}
