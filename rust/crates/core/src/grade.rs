//! The grading controls of NegaForge and ReversalForge.
use crate::fast::Fast;
use crate::color::V3;
use serde_json::Value;

const STOP: f64 = std::f64::consts::LOG10_2;

/// Grading, where a printer grades: on the paper's log exposure, before its curve. Sliders run -100 to 100, brightness in stops.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Grade {
    pub brightness: f64,
    pub temp: f64,
    pub tint: f64,
    pub contrast: f64,
    /// highlights, midtones, shadows
    pub zones: [f64; 3],
    pub saturation: f64,
    /// hue in degrees and amount, for the same zones
    pub wheels: [(f64, f64); 3],
}

const ZONE_AT: [f64; 3] = [-0.55, 0.0, 0.55];

impl Grade {
    pub fn read(v: &Value) -> Grade {
        let n = |k: &str| v[k].as_f64().filter(|x| x.is_finite()).unwrap_or(0.0);
        Grade { brightness: n("brightness"), temp: n("temp"), tint: n("tint"), contrast: n("contrast"), zones: [n("highlights"), n("midtones"), n("shadows")], saturation: n("saturation"), wheels: [(n("hl_hue"), n("hl_amt")), (n("mid_hue"), n("mid_amt")), (n("sh_hue"), n("sh_amt"))] }
    }

    /// Log exposures h about the log exposure `aim` of mid grey.
    pub fn apply(&self, mut h: V3, aim: V3) -> V3 {
        let x = (0..3).map(|k| h[k] - aim[k]).sum::<f64>() / 3.0;
        let w = ZONE_AT.map(|c| (-0.5 * ((x - c) / 0.30).powi(2)).qexp());
        h[0] -= 0.15 * self.temp / 100.0;
        h[2] += 0.15 * self.temp / 100.0;
        h[1] += 0.15 * self.tint / 100.0;
        for (w, (hue, amount)) in w.iter().zip(self.wheels) {
            (0..3).for_each(|k| h[k] -= w * 0.12 * amount / 100.0 * (hue - 120.0 * k as f64).to_radians().cos());
        }
        let m = h.iter().sum::<f64>() / 3.0;
        h = h.map(|v| m + (v - m) * (1.0 + self.saturation / 100.0));
        let less = (0..3).map(|z| w[z] * 0.25 * self.zones[z] / 100.0).sum::<f64>() + self.brightness * STOP;
        std::array::from_fn(|k| aim[k] + (h[k] - aim[k]) * (1.0 + 0.5 * self.contrast / 100.0) - less)
    }
}
