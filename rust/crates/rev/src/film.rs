//! Film profiles seen through the scanning camera: dye amounts to camera densities and back, the scan light, and which film it is.
use cf_core::fast::Fast;
use cf_core::cfb::Cfb;
use cf_core::color::{apply, inv, mul, M3, V3};
use cf_core::ops::interp;
use cf_core::solve::{fit2, line, singular};
use cf_core::table::Lut3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const FALLBACK: &str = "kodak_ultramax_400";
/// Typical interimage inhibition between the layers of a C-41 film (published range), and how much of it is undone.
const INHIBIT: M3 = [[1.00, -0.07, -0.03], [-0.06, 1.00, -0.05], [-0.02, -0.07, 1.00]];
const INHIBIT_SHARE: f64 = 0.55;
const DAMPING: f64 = 0.008;
const LUT_N: usize = 21;
const LUT_LO: f64 = -0.15;
const LUT_HI: f64 = 3.0;
// tolerances on the base ratio (log10) and on the grey slopes (assumptions)
const SIGMA_BASE: f64 = 0.08;
const SIGMA_SLOPE: f64 = 0.12;

pub struct Profile {
    pub base: Vec<f64>,
    pub dyes: Vec<V3>,
    pub loge: Vec<f64>,
    pub curves: [Vec<f64>; 3],
    pub sens: Vec<V3>,
}

pub struct Data {
    pub films: Vec<String>,
    profiles: HashMap<String, Profile>,
    cameras: Vec<(String, Vec<V3>)>,
    wl: Vec<f64>,
    lights: Vec<Vec<f64>>,
    d55: Vec<f64>,
    pub lists: Value,
}

fn triples(v: Vec<f64>) -> Vec<V3> {
    v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

impl Data {
    /// dir: data/reversalforge
    pub fn load(dir: &Path) -> Result<Data, String> {
        let c = Cfb::open(dir.join("films.cfb"))?;
        let names = |k: &str| c.meta[k].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(String::from)).collect::<Vec<_>>();
        let films = names("films");
        let mut profiles = HashMap::new();
        for f in &films {
            let g = |k: &str| c.f64(&format!("{f}/{k}"));
            let (loge, cv) = (g("loge")?, g("curves")?);
            let n = loge.len();
            profiles.insert(f.clone(), Profile { base: g("base")?, dyes: triples(g("dyes")?), curves: std::array::from_fn(|k| cv[k * n..(k + 1) * n].to_vec()), sens: triples(g("sens")?), loge });
        }
        let (wl, cams, lights) = (c.f64("wl")?, c.f64("cameras")?, c.f64("lights")?);
        let n = wl.len();
        let cameras = names("cameras").into_iter().chain([String::new()]).zip(cams.chunks_exact(n * 3).map(|c| triples(c.to_vec()))).collect();
        let text = std::fs::read_to_string(dir.join("lists.json")).map_err(|e| format!("lists.json: {e}"))?;
        Ok(Data { films, profiles, cameras, lights: lights.chunks_exact(n).map(|c| c.to_vec()).collect(), d55: c.f64("d55")?, wl, lists: serde_json::from_str(&text).map_err(|e| e.to_string())? })
    }

    pub fn profile(&self, id: &str) -> Result<&Profile, String> {
        self.profiles.get(id).ok_or_else(|| format!("unknown film {id}"))
    }

    /// The camera's spectral sensitivity and where it comes from.
    pub fn camera(&self, model: &str) -> (&[V3], String) {
        let m = model.trim();
        let plain = |s: &str| s.replace(['-', ' '], "").to_uppercase();
        let name = if ["NEX-5R", "NEX-5N", "NEX-5T", "NEX-6", "NEX-7"].contains(&m) { Some("SONY_NEX-5N") } else {
            self.cameras.iter().map(|c| c.0.as_str()).find(|c| !c.is_empty() && c.split_once('_').map_or(*c, |p| p.1).replace('-', "").to_uppercase() == plain(m))
        };
        match name.and_then(|n| self.cameras.iter().find(|c| c.0 == n)) {
            Some((n, s)) => (s, format!("measured {n} (Jiang et al. 2013)") + &if n.split_once('_').is_some_and(|p| p.1 == m) { String::new() } else { format!("; used for {m}: assumption") }),
            None => (&self.cameras.last().unwrap().1, format!("mean of the 28 measured cameras (no data for {m}): assumption")),
        }
    }

    /// A white LED whose camera response has exactly the measured red/green and blue/green: blue pump and phosphor, tilted smoothly.
    pub fn scan_light(&self, ssf: &[V3], rgb: V3) -> Vec<f64> {
        let bell = |w: f64, c: f64, s: f64| (-0.5 * ((w - c) / s).powi(2)).qexp();
        let led = |w: f64| bell(w, 450.0, 10.5) + 0.60 * bell(w, 555.0, 52.0) + 0.25 * bell(w, 610.0, 42.0) + 0.005;
        let spec = |p: [f64; 2]| -> Vec<f64> { self.wl.iter().map(|&w| { let u = (w - 560.0) / 100.0; led(w) * (p[0] * u + p[1] * u * u).qexp() }).collect() };
        let t = rgb.map(|v| v.max(1e-12).qln());
        let p = fit2(|p| {
            let s = spec(p);
            let r: V3 = std::array::from_fn(|k| s.iter().zip(ssf).map(|(a, b)| a * b[k]).sum::<f64>().max(1e-12).qln());
            vec![r[0] - r[1] - t[0] + t[1], r[2] - r[1] - t[2] + t[1]]
        }, [0.0; 2], [-8.0; 2], [8.0; 2], None);
        let s = spec(p);
        let m = s.iter().sum::<f64>() / s.len() as f64;
        s.iter().map(|v| v / m).collect()
    }

    /// The direction daylight and lamps move a picture on this film, in log exposure (red - green, blue - green).
    pub fn locus(&self, film: &str) -> Result<[f64; 2], String> {
        let p = self.profile(film)?;
        let see = |l: &[f64]| -> V3 { std::array::from_fn(|k| l.iter().zip(&p.sens).map(|(a, b)| a * b[k]).sum::<f64>().max(1e-12)) };
        let r = see(&self.d55);
        let pts: Vec<[f64; 2]> = self.lights.iter().map(|l| { let e = see(l); let d: V3 = std::array::from_fn(|k| (e[k] / r[k]).qlog10()); [d[0] - d[1], d[2] - d[1]] }).collect();
        let m: [f64; 2] = std::array::from_fn(|k| pts.iter().map(|p| p[k]).sum::<f64>() / pts.len() as f64);
        let a = singular((0..2).map(|k| pts.iter().map(|p| p[k] - m[k]).collect()).collect()).remove(0).1;
        Ok(if a[1] < 0.0 { [-a[0], -a[1]] } else { [a[0], a[1]] })
    }
}

/// A film under a scan light, seen by a camera.
pub struct Inverter {
    base: Vec<f64>,
    dyes: Vec<V3>,
    w: Vec<V3>,
    pub x0: V3,
}

impl Inverter {
    pub fn new(p: &Profile, ssf: &[V3], light: &[f64]) -> Inverter {
        let w: Vec<V3> = ssf.iter().zip(light).map(|(s, l)| s.map(|v| v * l)).collect();
        let x0 = std::array::from_fn(|k| p.base.iter().zip(&w).map(|(b, w)| cf_core::fast::wide::exp10(-b) * w[k]).sum());
        Inverter { base: p.base.clone(), dyes: p.dyes.clone(), w, x0 }
    }

    /// Camera density above base and fog for dye amounts d, and its slope to each dye.
    fn slopes(&self, d: V3) -> (V3, M3) {
        let (mut x, mut j) = ([0f64; 3], [[0f64; 3]; 3]);
        for ((b, e), w) in self.base.iter().zip(&self.dyes).zip(&self.w) {
            let t = cf_core::fast::wide::exp10(-(b + d[0] * e[0] + d[1] * e[1] + d[2] * e[2]));
            for c in 0..3 {
                let q = t * w[c];
                x[c] += q;
                (0..3).for_each(|k| j[c][k] += q * e[k]);
            }
        }
        let x = x.map(|v| v.max(1e-12));
        (std::array::from_fn(|c| -(x[c] / self.x0[c]).max(1e-12).qlog10()), std::array::from_fn(|c| j[c].map(|v| v / x[c])))
    }

    pub fn forward(&self, d: V3) -> V3 {
        self.slopes(d).0
    }

    fn middle(&self) -> M3 {
        self.slopes([0.4; 3]).1
    }

    /// Camera density to separated dye amounts.
    pub fn inverse(&self) -> Lut3 {
        let eye = |m: &M3, l: f64| -> M3 { std::array::from_fn(|i| std::array::from_fn(|k| m[i][k] + if i == k { l } else { 0.0 })) };
        let first = inv(&eye(&self.middle(), 1e-4));
        let undo = inv(&std::array::from_fn(|i| std::array::from_fn(|k| (1.0 - INHIBIT_SHARE) * (i == k) as u8 as f64 + INHIBIT_SHARE * INHIBIT[i][k])));
        let n = LUT_N;
        let at = |i: usize| LUT_LO + i as f64 * (LUT_HI - LUT_LO) / (n - 1) as f64;
        let v = (0..n * n * n).into_par_iter().map(|i| {
            let want = [at(i / (n * n)), at(i / n % n), at(i % n)];
            let mut d = apply(&first, want).map(|v| v.clamp(-0.5, 4.5));
            for _ in 0..10 {
                let (f, j) = self.slopes(d);
                let t: M3 = std::array::from_fn(|i| std::array::from_fn(|k| j[k][i]));
                let step = apply(&inv(&eye(&mul(&t, &j), DAMPING)), apply(&t, std::array::from_fn(|k| f[k] - want[k])));
                d = std::array::from_fn(|k| (d[k] - 0.85 * step[k]).clamp(-0.5, 4.5));
            }
            apply(&undo, d).map(|v| v as f32)
        }).collect();
        Lut3 { lo: LUT_LO as f32, hi: LUT_HI as f32, n, v }
    }

    /// How much separating the dyes amplifies noise.
    pub fn amplification(&self) -> f64 {
        let mut m = self.middle();
        (0..3).for_each(|i| m[i][i] += 1e-4);
        let m = inv(&m);
        singular((0..3).map(|k| (0..3).map(|i| m[i][k]).collect()).collect())[0].0
    }

    /// Base and fog as the camera sees them against the bare light.
    pub fn base_t(&self) -> V3 {
        std::array::from_fn(|k| self.x0[k] / self.w.iter().map(|w| w[k]).sum::<f64>().max(1e-12))
    }

    /// What the data sheet says of a grey scale: each channel's slope against green, and green's contrast.
    pub fn sheet_line(&self, p: &Profile) -> (V3, f64) {
        let e: Vec<f64> = (0..33).map(|i| -0.8 + i as f64 * 0.05).collect();
        let d: Vec<V3> = e.iter().map(|&x| self.forward(std::array::from_fn(|k| interp(x, &p.loge, &p.curves[k])))).collect();
        let c = |k: usize| d.iter().map(|v| v[k]).collect::<Vec<_>>();
        (std::array::from_fn(|k| line(&c(1), &c(k)).0), line(&e, &c(1)).0)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Guess {
    pub film_id: String,
    pub prob: f64,
}

/// Which film the roll's orange mask and greys fit best.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FilmId {
    pub film_id: String,
    pub confidence: f64,
    pub best_dist: f64,
    pub fallback: bool,
    pub top3: Vec<Guess>,
}

pub(crate) fn round(v: f64, n: i32) -> f64 {
    let k = 10f64.powi(n);
    (v * k).round_ties_even() / k
}

pub fn identify(d: &Data, base_t: V3, ssf: &[V3], light: &[f64], slopes: Option<[f64; 2]>) -> FilmId {
    let logs = |b: V3| { let b = b.map(|v| v.max(1e-6)); [(b[2] / b[0]).qlog10(), (b[1] / b[0]).qlog10()] };
    let seen = logs(base_t);
    let fit: Vec<f64> = d.films.iter().map(|f| {
        let p = &d.profiles[f];
        let v = Inverter::new(p, ssf, light);
        let b = logs(v.base_t());
        let mut n = 0.5 * (0..2).map(|k| ((seen[k] - b[k]) / SIGMA_BASE).powi(2)).sum::<f64>();
        if let Some(s) = slopes {
            let l = v.sheet_line(p).0;
            n += 0.5 * (((s[0] - l[0]) / SIGMA_SLOPE).powi(2) + ((s[1] - l[2]) / (1.8 * SIGMA_SLOPE)).powi(2));
        }
        n
    }).collect();
    let least = fit.iter().copied().fold(f64::MAX, f64::min);
    let sum = fit.iter().map(|n| (least - n).qexp()).sum::<f64>();
    let mut order: Vec<usize> = (0..fit.len()).collect();
    order.sort_by(|&a, &b| fit[a].total_cmp(&fit[b]));
    let prob = |i: usize| (least - fit[i]).qexp() / sum;
    let far = (2.0 * least / if slopes.is_some() { 4.0 } else { 2.0 }).sqrt();
    let fallback = far > 2.8;
    FilmId {
        film_id: if fallback { FALLBACK.into() } else { d.films[order[0]].clone() },
        confidence: round(((-0.35 * far * far).qexp() * (0.4 + 0.6 * prob(order[0]))).clamp(0.0, 1.0), 3),
        best_dist: round(far, 2),
        fallback,
        top3: order[..3].iter().map(|&i| Guess { film_id: d.films[i].clone(), prob: round(prob(i), 3) }).collect(),
    }
}

/// Cinema negative (made for ECN-2) that went through C-41: a paler mask and a kinked grey curve.
pub fn is_cinema_cross(base_t: V3, kink: f64) -> bool {
    base_t[2].max(1e-6) / base_t[0].max(1e-6) >= 0.332 && kink >= 0.012
}
