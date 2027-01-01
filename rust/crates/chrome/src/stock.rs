//! A film stock: the maker's data as solved by rust/tools/bake_chromeforge.py, and the spectral colour tables made from it.
use cf_core::fast::Fast;
use cf_core::color::{self, apply, bradford, mul, Cam16, D65, XYZ_TO_BT2020};
use cf_core::table::{Curves, Lut3};
use cf_core::{cfb::Cfb, color::V3, ops::interp};
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;

pub const WAVES: usize = 81;

pub struct Common {
    pub cmf: Vec<f64>,
    pub projector_lamp: Vec<f64>,
    pub visual: Vec<f64>,
}

impl Common {
    pub fn load(dir: &Path) -> Result<Common, String> {
        let c = Cfb::open(dir.join("common.cfb"))?;
        Ok(Common { cmf: c.f64("cmf")?, projector_lamp: c.f64("projector_lamp")?, visual: c.f64("visual_product")? })
    }
}

/// The baked development simulation: even areas by table, surroundings by three blurs.
pub struct Development {
    pub table: Lut3,
    pub weights: Vec<f32>,
    pub sigmas_um: Vec<f64>,
}

pub struct Stock {
    pub id: String,
    pub name: String,
    pub k14: bool,
    pub iso: f64,
    pub rms: f64,
    pub loge: Vec<f64>,
    /// dye amounts and densities per layer over loge
    pub amounts: [Vec<f64>; 3],
    pub density: [Vec<f64>; 3],
    pub dye: [Vec<f64>; 3],
    pub base: Vec<f64>,
    pub m: color::M3,
    pub m32: [[f32; 3]; 3],
    pub log_phi: Vec<[f32; 3]>,
    pub lamp: Vec<f64>,
    pub v_k: V3,
    pub dev: Development,
    pub curves: Curves,
}

fn cols(v: &[f64]) -> [Vec<f64>; 3] {
    std::array::from_fn(|c| v.iter().skip(c).step_by(3).copied().collect())
}

pub fn triples(v: Vec<f32>) -> Vec<[f32; 3]> {
    v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

/// numpy.interp on a falling curve: the x where `ys` takes the value v.
pub fn inverse(v: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let (ry, rx): (Vec<f64>, Vec<f64>) = (ys.iter().rev().copied().collect(), xs.iter().rev().copied().collect());
    interp(v, &ry, &rx)
}

impl Stock {
    pub fn load(dir: &Path, id: &str) -> Result<Stock, String> {
        let c = Cfb::open(dir.join(format!("{id}.cfb")))?;
        let num = |k: &str| c.num(k).ok_or(format!("{id}: {k} is missing"));
        let loge = c.f64("loge")?;
        let amounts = cols(&c.f64("amounts")?);
        let curves = Curves::new(&loge, [&amounts[0], &amounts[1], &amounts[2]]);
        let (m, m32, vk) = (c.f64("M")?, c.f32("M32")?, c.f64("v_k")?);
        let (x0, step, n) = (num("dev_x0")?, num("dev_step")?, c.get("dev_table")?.shape[0]);
        Ok(Stock {
            id: id.into(),
            name: c.meta["name"].as_str().unwrap_or(id).into(),
            k14: c.meta["process"] == "K-14",
            iso: num("iso")?,
            rms: num("rms")?,
            amounts,
            density: cols(&c.f64("D")?),
            dye: cols(&c.f64("dye")?),
            base: c.f64("base")?,
            m: std::array::from_fn(|i| std::array::from_fn(|j| m[i * 3 + j])),
            m32: std::array::from_fn(|i| std::array::from_fn(|j| m32[i * 3 + j])),
            log_phi: triples(c.f32("log_phi")?),
            lamp: c.f64("lamp")?,
            v_k: [vk[0], vk[1], vk[2]],
            dev: Development { table: Lut3 { lo: x0 as f32, hi: (x0 + step * (n - 1) as f64) as f32, n, v: triples(c.f32("dev_table")?) }, weights: c.f32("dev_weights")?, sigmas_um: c.f64("dev_sigmas_um")? },
            loge,
            curves,
        })
    }

    /// log10 exposure of 18 % grey (ISO arithmetic speed point).
    pub fn grey(&self) -> f64 {
        (10.0 / self.iso).qlog10()
    }

    pub fn amount(&self, lh: f64, c: usize) -> f64 {
        interp(lh, &self.loge, &self.amounts[c])
    }

    /// Spectral density of the dyes at these amounts.
    pub fn spectrum(&self, a: V3, q: f64) -> Vec<f64> {
        (0..WAVES).map(|w| self.base[w] + q * (a[0] * self.dye[0][w] + a[1] * self.dye[1][w] + a[2] * self.dye[2][w])).collect()
    }
}

/// A slide-to-display appearance match: viewing flare, then CAM16 from the slide's surround to the display's.
pub struct Viewing {
    pub flare: f64,
    pub cam: Option<(Cam16, Cam16)>,
}

impl Viewing {
    pub fn plain() -> Viewing {
        Viewing { flare: 0.0, cam: None }
    }
    /// A projected slide in a dark room, on an sRGB monitor.
    pub fn screen() -> Viewing {
        Viewing { flare: 0.005, cam: Some((Cam16::new(50.0, color::DARK), Cam16::new(80.0, color::DIM))) }
    }
    /// ISO 3664 transparency viewer.
    pub fn lightbox(flare: f64) -> Viewing {
        Viewing { flare, cam: Some((Cam16::new(1270.0, color::DIM), Cam16::new(80.0, color::DIM))) }
    }
    pub fn hdr() -> Viewing {
        Viewing { flare: 0.002, cam: None }
    }
    pub fn projector() -> Viewing {
        Viewing { flare: 0.0, cam: Some((Cam16::new(100.0, color::DARK), Cam16::new(80.0, color::DIM))) }
    }

    pub fn see(&self, xyz: V3) -> V3 {
        let x: V3 = std::array::from_fn(|i| (xyz[i] + self.flare * D65[i]) / (1.0 + self.flare));
        let Some((a, b)) = &self.cam else { return x };
        let x = x.map(|v| v.max(1e-6) * 100.0);
        let o = b.inverse(a.forward(x));
        std::array::from_fn(|i| if o[i].is_finite() { o[i] / 100.0 } else { x[i] / 100.0 })
    }
}

/// How the developed film is turned into light.
pub struct Light<'a> {
    pub lamp: &'a [f64],
    /// Callier factor on the dye image
    pub callier: f64,
    /// Scanner calibration: (density above Dmin that reads white, deepest density)
    pub scanner: Option<(f64, f64)>,
}

/// 65-step table over the layers' log exposures, to linear BT.2020.
pub fn bake(st: &Stock, cmf: &[f64], light: &Light, finish: impl Fn(V3) -> V3 + Sync) -> Lut3 {
    let (lo, hi, n) = (-3.2f64, 1.0f64, 65usize);
    let trans = |c: usize| -> Vec<Vec<f64>> {
        (0..n).map(|i| {
            let a = st.amount(if i == n - 1 { hi } else { lo + i as f64 * ((hi - lo) / (n - 1) as f64) }, c);
            st.dye[c].iter().map(|d| cf_core::fast::wide::exp10(-light.callier * a * d)).collect()
        }).collect()
    };
    let t = [trans(0), trans(1), trans(2)];
    // base transmission times lamp times matching functions
    let b: Vec<V3> = (0..WAVES).map(|w| { let v = cf_core::fast::wide::exp10(-st.base[w]) * light.lamp[w]; std::array::from_fn(|c| v * cmf[w * 3 + c]) }).collect();
    let sum = |f: &dyn Fn(usize) -> f64| -> V3 { let mut s = [0.0; 3]; for w in 0..WAVES { let v = f(w); for c in 0..3 { s[c] += v * b[w][c]; } } s };
    let clear = sum(&|_| 1.0);
    let wp = clear.map(|v| v / clear[1]);
    let (gain, floor) = match light.scanner {
        None => (1.0 / clear[1], 0.0),
        Some((above, dmax)) => {
            let lh = inverse(st.density[1].last().unwrap() + above, &st.loge, &st.density[1]);
            let a: V3 = std::array::from_fn(|c| st.amount(lh, c));
            let w = sum(&|w| cf_core::fast::wide::exp10(-light.callier * (0..3).map(|c| a[c] * st.dye[c][w]).sum::<f64>()));
            let floor = clear[1] * cf_core::fast::wide::exp10(-dmax);
            (1.0 / (w[1] - floor).max(1e-9), floor)
        }
    };
    let adapt = bradford(wp, D65);
    let v: Vec<[f32; 3]> = (0..n * n * n).into_par_iter().map(|q| {
        let (r, g, bl) = (&t[0][q / (n * n)], &t[1][q / n % n], &t[2][q % n]);
        let mut x = [0f64; 3];
        for w in 0..WAVES {
            let k = r[w] * g[w] * bl[w];
            x[0] += k * b[w][0];
            x[1] += k * b[w][1];
            x[2] += k * b[w][2];
        }
        let mut x: V3 = std::array::from_fn(|c| (x[c] - floor * wp[c]) * gain);
        if light.scanner.is_some() {
            x = x.map(|v| v.max(0.0));
        }
        let o = apply(&XYZ_TO_BT2020, finish(apply(&adapt, x)));
        o.map(|v| if light.scanner.is_some() { v.max(0.0) as f32 } else { v as f32 })
    }).collect();
    Lut3 { lo: lo as f32, hi: hi as f32, n, v }
}

/// Linear BT.2020 to Display P3 through an appearance match, as a 33-step table spaced by cube root up to `top`.
pub fn appearance_lut(v: &Viewing, top: f64) -> Lut3 {
    let n = 33;
    let x: Vec<f64> = (0..n).map(|i| top * (i as f64 / (n - 1) as f64).powi(3)).collect();
    let (to, back) = (color::inv(&XYZ_TO_BT2020), color::inv(&color::rgb_to_xyz(&color::P3)));
    Lut3 { lo: 0.0, hi: top as f32, n, v: (0..n * n * n).into_par_iter().map(|q| apply(&back, v.see(apply(&to, [x[q / (n * n)], x[q / n % n], x[q % n]]))).map(|v| v as f32)).collect() }
}

/// Lookup in a cube-root spaced table.
#[inline]
pub fn cbrt_at(l: &Lut3, p: [f32; 3]) -> [f32; 3] {
    l.at_grid(p.map(|v| (v.clamp(0.0, l.hi) / l.hi).qcbrt() * (l.n - 1) as f32))
}

/// A fitted grade after the film, in CIELAB (graded cards only; not film data).
pub struct Look {
    tone: [f64; 7],
    gain: Vec<f64>,
    turn: Vec<f64>,
    dark: f64,
}

const HUES: [f64; 9] = [-20.0, 30.0, 62.0, 95.0, 135.0, 215.0, 270.0, 340.0, 390.0];
const TONE_L: [f64; 7] = [0.0, 10.0, 25.0, 50.0, 75.0, 90.0, 100.0];

impl Look {
    pub fn parse(v: &Value) -> Option<Look> {
        let list = |k: &str| v[k].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>());
        let ring = |a: Vec<f64>| { let mut o = vec![a[a.len() - 1]]; o.extend(&a); o.push(a[0]); o };
        let t = list("tone")?;
        let mut tone = TONE_L;
        for i in 1..6 {
            tone[i] += t[i - 1];
        }
        for i in 1..7 {
            tone[i] = tone[i].max(tone[i - 1]);
        }
        Some(Look { tone, gain: ring(list("gain")?), turn: ring(list("turn")?), dark: v["dark"].as_f64()? })
    }

    pub fn grade(&self, xyz: V3) -> V3 {
        const WP: V3 = [0.95047, 1.0, 1.08883];
        const E: f64 = 216.0 / 24389.0;
        const K: f64 = 24389.0 / 27.0;
        let f: V3 = std::array::from_fn(|i| { let t = xyz[i] / WP[i]; if t > E { t.max(1e-9).qcbrt() } else { (K * t + 16.0) / 116.0 } });
        let (l, a, b) = (116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2]));
        let (c, h) = (a.qhypot(b), cf_core::fast::wide::atan2_deg(b, a).turn());
        let l2 = interp(l, &TONE_L, &self.tone) + (l - 100.0).max(0.0) + l.min(0.0);
        let w = (c / 10.0).clamp(0.0, 1.0);
        let w = w * w * (3.0 - 2.0 * w);
        let g = (1.0 + (interp(h, &HUES, &self.gain) - 1.0) * w) * (1.0 + self.dark * w * ((60.0 - l) / 40.0).clamp(0.0, 1.0));
        let (t, c) = ((h + interp(h, &HUES, &self.turn) * w).to_radians(), c * g);
        let fy = (l2 + 16.0) / 116.0;
        let f = [fy + c * t.cos() / 500.0, fy, fy - c * t.sin() / 200.0];
        std::array::from_fn(|i| WP[i] * if f[i].powi(3) > E { f[i].powi(3) } else { (116.0 * f[i] - 16.0) / K })
    }
}

/// Display P3 from BT.2020, as one matrix.
pub fn to_p3() -> color::M3 {
    mul(&color::inv(&color::rgb_to_xyz(&color::P3)), &color::inv(&XYZ_TO_BT2020))
}
