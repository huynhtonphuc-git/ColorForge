//! Removal of a phone's measured lens and sensor blur: a Wiener inverse per channel, in linear light. Keeps the photo's own mean.
use cf_core::fast::Fast;
use cf_core::{fft::Plan, Img};

/// Cycles per pixel at which each channel keeps half its contrast: measured on natural edges (a lower bound).
const TURBO_4_PRO: [f32; 3] = [0.18, 0.26, 0.14];
/// `assumption`
const NSR: f32 = 0.03;

pub fn remove_phone_blur(x: &Img) -> Img {
    let p = Plan::new(x.h, x.w, 32, 1.0);
    let mut o = x.clone();
    for (c, f50) in TURBO_4_PRO.into_iter().enumerate() {
        let t = p.transfer(|v| { let m = (-(2f32.qln()) * (v / f50).powi(2)).qexp(); m / (m * m + NSR) * (1.0 + NSR) });
        o.set_plane(c, &p.filter(&x.plane(c), &t));
    }
    o
}
