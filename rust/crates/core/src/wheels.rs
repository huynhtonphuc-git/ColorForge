//! Three-way colour wheels: each tonal zone pushed toward a hue in a log domain.
use crate::fast::Fast;
use crate::Img;

/// Hue (0 red, 120 green, 240 blue) and amount (0..100) for highlights, midtones, shadows.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Wheels(pub [(f64, f64); 3]);

fn hue_vector(deg: f64) -> [f32; 3] {
    let t = deg.to_radians();
    let s = 2.0 * std::f64::consts::PI / 3.0;
    [t.cos() as f32, (t - s).cos() as f32, (t - 2.0 * s).cos() as f32]
}

impl Wheels {
    /// What the wheels add to each channel of a colour whose tone is `x` from grey.
    pub fn offsets(&self, x: f32, zones: [(f32, f32); 3], scale: f64) -> [f32; 3] {
        let mut o = [0.0; 3];
        for ((hue, a), (c, w)) in self.0.iter().zip(zones).filter(|((_, a), _)| *a != 0.0) {
            let (v, g) = (hue_vector(*hue), (-0.5 * ((x - c) / w).powi(2)).qexp() * (scale * a / 100.0) as f32);
            (0..3).for_each(|i| o[i] += g * v[i]);
        }
        o
    }

    /// zones: (centre, width) about `grey` for highlights, midtones, shadows; scale: offset at amount 100.
    pub fn apply(&self, h: &Img, grey: f64, zones: [(f32, f32); 3], scale: f64) -> Img {
        let on: Vec<_> = self.0.iter().zip(zones).filter(|((_, a), _)| *a != 0.0).map(|((hue, a), z)| (hue_vector(*hue).map(|v| v * (scale * a / 100.0) as f32), z)).collect();
        let mut o = h.clone();
        if !on.is_empty() {
            o.each_px(|p| {
                let x = (p[0] + p[1] + p[2]) / 3.0 - grey as f32;
                for (v, (c, w)) in &on {
                    let g = (-0.5 * ((x - c) / w).powi(2)).qexp();
                    p.iter_mut().zip(v).for_each(|(a, b)| *a += g * b);
                }
            });
        }
        o
    }
}
