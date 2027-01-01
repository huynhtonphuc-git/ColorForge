//! Film and paper data, baked by tools/bake_negaforge.py.
use cf_core::fast::Fast;
use cf_core::cfb::Cfb;
use cf_core::color::{M3, V3};
use serde_json::Value;
use std::path::Path;

/// 380 to 780 nm in 5 nm steps.
pub const WAVES: usize = 81;
/// One value per wavelength for each of three channels.
pub type Spectra = Vec<V3>;

pub struct Data {
    pub(crate) file: Cfb,
    pub lists: Value,
    pub wl: Vec<f64>,
    pub cmf: Spectra,
    /// The camera every scene is expressed in: the mean of the engine's 28 measured cameras.
    pub bridge: Spectra,
    pub surfaces: Vec<f64>,
    pub daylight: Spectra,
    pub locus: Spectra,
    /// Coefficients of the smooth reflectance spectrum behind each bridge-camera colour, on a 24-step cube.
    pub lift: Spectra,
    pub status_m: Spectra,
    pub lighttable: Spectra,
}

fn triples(v: Vec<f64>) -> Spectra {
    v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

fn three(v: Vec<f64>) -> V3 {
    [v[0], v[1], v[2]]
}

fn square(v: Vec<f64>) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| v[i * 3 + j]))
}

fn rows(v: Vec<f64>) -> [Vec<f64>; 3] {
    let n = v.len() / 3;
    std::array::from_fn(|k| v[k * n..(k + 1) * n].to_vec())
}

impl Data {
    pub fn load(dir: &Path) -> Result<Data, String> {
        let file = Cfb::open(dir.join("films.cfb"))?;
        let lists = std::fs::read(dir.join("lists.json")).map_err(|e| format!("lists.json: {e}"))?;
        let t = |k: &str| file.f64(k).map(triples);
        Ok(Data { lists: serde_json::from_slice(&lists).map_err(|e| e.to_string())?, wl: file.f64("wl")?, cmf: t("cmf")?, bridge: t("bridge")?, surfaces: file.f64("surfaces")?, daylight: t("daylight")?, locus: t("locus")?, lift: t("lift")?, status_m: t("status_m")?, lighttable: t("lighttable")?, file })
    }

    pub fn has_film(&self, id: &str) -> bool {
        self.file.meta["films"][id].is_object()
    }
}

/// How the developing layers hold each other back.
pub enum Interlayer {
    /// Inhibitor lowers the effective exposure, fitted to measured interimage effects: donors by rows.
    Measured(M3),
    /// The engine's own density-domain step, for cine negatives (no published measurement): receivers by rows.
    Engine(M3),
}

pub struct Film {
    pub id: String,
    pub sens: Spectra,
    pub reference: Vec<f64>,
    pub loge: Vec<f64>,
    pub curves: [Vec<f64>; 3],
    pub dyes: Spectra,
    pub base: Vec<f64>,
    pub interlayer: Interlayer,
    pub native: (f64, f64),
    pub original: (f64, f64),
    pub rms: V3,
    pub rms_shape: [Vec<f64>; 3],
    pub net: Vec<f64>,
    pub recommended: String,
}

impl Film {
    pub fn load(d: &Data, id: &str) -> Result<Film, String> {
        let m = &d.file.meta["films"][id];
        if !m.is_object() { return Err(format!("There is no film called {id}")) }
        let a = |k: &str| d.file.f64(&format!("{id}/{k}"));
        let pair = |k: &str| (m[k][0].as_f64().unwrap_or(0.0), m[k][1].as_f64().unwrap_or(0.0));
        let dir = square(a("dir")?);
        Ok(Film { id: id.into(), sens: triples(a("sens")?), reference: a("ref")?, loge: a("loge")?, curves: rows(a("curves")?), dyes: triples(a("dyes")?), base: a("base")?, interlayer: if m["dir"] == "engine" { Interlayer::Engine(dir) } else { Interlayer::Measured(dir) },
            native: pair("native"), original: pair("original"), rms: three(a("rms")?), rms_shape: rows(a("rms_shape")?), net: a("net")?, recommended: m["recommended"].as_str().unwrap_or("").into() })
    }

    /// Light through the negative at each wavelength, for dye amounts d.
    #[inline]
    pub fn through(&self, d: V3, l: usize) -> f64 {
        transmit(self.base[l], &self.dyes[l], d)
    }
}

#[inline]
fn transmit(base: f64, dyes: &V3, d: V3) -> f64 {
    (-std::f64::consts::LN_10 * (base + dyes[0] * d[0] + dyes[1] * d[1] + dyes[2] * d[2]).clamp(0.0, 6.0)).qexp()
}

/// A film printed on a paper, with everything that does not depend on the picture.
pub struct Printer {
    pub paper: String,
    /// Printer light times paper sensitivity, timed so a mid grey negative gives exposure 1.
    pub light: Spectra,
    /// The engine's print calibration: channel balance and dye unmixing, then a soft knee on the mean (0: none).
    pub mix: M3,
    pub knee: f64,
    /// Log exposure a normal grey is timed to.
    pub aim: V3,
    /// Paper contrast and film chroma, about the aim.
    pub calib: M3,
    pub shift: V3,
    pub loge: Vec<f64>,
    pub curves: [Vec<f64>; 3],
    pub dyes: Spectra,
    pub base: Vec<f64>,
    /// Light reflected by the print to linear Display P3, the eye adapted to the viewing light.
    pub view: Spectra,
}

impl Printer {
    /// The recommended paper where `paper` does not take this film.
    pub fn load(d: &Data, film: &Film, paper: &str) -> Result<Printer, String> {
        let knees = &d.file.meta["films"][&film.id]["knee"];
        let p = if knees[paper].is_number() { paper } else { &film.recommended };
        let (a, b) = (|k: &str| d.file.f64(&format!("{}/{p}/{k}", film.id)), |k: &str| d.file.f64(&format!("{p}/{k}")));
        Ok(Printer { paper: p.into(), light: triples(a("light")?), mix: square(a("mix")?), knee: knees[p].as_f64().unwrap_or(0.0), aim: three(a("aim")?), calib: square(a("calib")?), shift: three(a("shift")?),
            loge: b("loge")?, curves: rows(b("curves")?), dyes: triples(b("dyes")?), base: b("base")?, view: triples(b("view")?) })
    }

    #[inline]
    pub fn reflect(&self, d: V3, l: usize) -> f64 {
        transmit(self.base[l], &self.dyes[l], d)
    }
}
