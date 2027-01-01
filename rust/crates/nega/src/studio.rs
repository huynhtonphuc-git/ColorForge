//! The NegaForge engine behind the app: input, negative, darkroom print, grading, output, with each stage kept so sliders stay quick.
use cf_core::fast::Fast;
use crate::film::{Data, Film, Printer};
use crate::{develop as dev, light, print as pr};
use cf_core::color::{self, M3, V3};
use cf_core::{ops::*, table::Lut3, Img};
use cf_raw::denoise::Net;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

pub const PREVIEW_SIDE: usize = 1400;
const MEMORY: usize = 3;
/// Pixels developed around a 1:1 tile, for the effects that reach across pixels.
const MARGIN: usize = 96;

#[derive(Clone, Debug, PartialEq)]
pub struct Physics {
    pub film: String,
    pub native_white: bool,
    pub native_stops: bool,
    pub density: f64,
    pub dye_sep: f64,
    pub grain: bool,
    pub halation: bool,
    pub denoise: bool,
    pub lens: bool,
}

impl Default for Physics {
    fn default() -> Physics {
        Physics { film: "kodak_portra_400".into(), native_white: true, native_stops: true, density: 0.0, dye_sep: 1.0, grain: true, halation: true, denoise: true, lens: true }
    }
}

impl Physics {
    pub fn parse(v: &Value) -> Physics {
        let d = Physics::default();
        let n = |k: &str, o: f64, lo: f64, hi: f64| v[k].as_f64().filter(|x| x.is_finite()).unwrap_or(o).clamp(lo, hi);
        Physics { film: v["film"].as_str().unwrap_or(&d.film).into(), native_white: v["wb"] != "auto", native_stops: v["stops"] != "original", density: n("density", 0.0, -10.0, 10.0), dye_sep: n("dye_sep", 1.0, 0.0, 2.0),
            grain: v["grain"].as_bool().unwrap_or(true), halation: v["halation"].as_bool().unwrap_or(true), denoise: v["denoise"].as_str().unwrap_or("auto") == "auto", lens: v["lens"].as_bool().unwrap_or(true) }
    }

    pub fn json(&self) -> Value {
        json!({"film": self.film, "wb": if self.native_white { "native" } else { "auto" }, "stops": if self.native_stops { "native" } else { "original" }, "density": self.density, "dye_sep": self.dye_sep, "grain": self.grain, "halation": self.halation, "denoise": if self.denoise { "auto" } else { "off" }, "lens": self.lens})
    }
}

/// One opened photo, before any film.
pub struct Input {
    pub path: PathBuf,
    pub scene: Img,
    pub report: Value,
    pub plan: Value,
    /// Metered like a camera: the geometric mean of the frame's middle comes to 18 %.
    pub ev: f64,
    pub light: (f64, f64),
    small_scene: Img,
    small_raw: Img,
    /// Scene to metered bridge-camera raw.
    matrix: M3,
    options: (bool, bool),
    seconds: f64,
}

/// What one paper needs, kept while its sliders move.
struct Enlarger {
    asked: String,
    printer: Arc<Printer>,
    to_paper: Arc<pr::ToPaper>,
    /// The preview's log paper exposure and its veil of glare.
    small: Arc<Img>,
    veil: Arc<Img>,
    last: Option<((pr::Grade, V3), Arc<Lut3>)>,
}

/// Where a tile lies in the full picture: y, x, height, width.
type Area = (usize, usize, usize, usize);

/// A photo on a film: what the preview, the tiles and the export read.
pub struct Frame {
    data: Arc<Data>,
    pub input: Arc<Input>,
    pub film: Arc<Film>,
    pub physics: Physics,
    small: Img,
    table: OnceLock<Img>,
    enlarger: Mutex<Option<Enlarger>>,
    tile: Mutex<Option<(Area, Arc<Img>)>>,
    seconds: f64,
    /// taken from memory when last opened, so that opening took no time
    remembered: AtomicBool,
}

pub struct Studio {
    data: Arc<Data>,
    net: Arc<Net>,
    films: Mutex<HashMap<String, Arc<Film>>>,
    memory: Mutex<Vec<Arc<Frame>>>,
    current: RwLock<Option<Arc<Frame>>>,
}

pub type Status<'a> = &'a (dyn Fn(&str, &str) + Sync);

fn meter(raw: &Img) -> f64 {
    let (y, x) = (raw.h / 10, raw.w / 10);
    let mut g: Vec<f32> = (y..raw.h - y).into_par_iter().flat_map_iter(|r| raw.row(r)[x * 3 + 1..(raw.w - x) * 3].iter().step_by(3).copied()).collect();
    let floor = percentile(&g, 2.0) as f32;
    g.retain(|&v| v > floor);
    if g.is_empty() { return 0.0 }
    let (lo, hi) = (percentile(&g, 1.0).max(1e-9), percentile(&g, 99.5).max(1e-9));
    let mean = g.par_chunks(1 << 16).map(|g| g.iter().map(|&v| (v as f64).clamp(lo, hi).qln()).sum::<f64>()).collect::<Vec<_>>().iter().sum::<f64>() / g.len() as f64;
    (0.18 / mean.qexp()).qlog2().clamp(-4.0, 4.0)
}

/// The raw of the bridge camera, never below zero.
fn bridge(scene: &Img, m: &M3) -> Img {
    let m = color::to32(m);
    scene.map3(|p| color::apply32(&m, p).map(|v| v.max(0.0)))
}

impl Studio {
    /// dir: data/negaforge
    pub fn new(dir: &Path, net: Arc<Net>) -> Result<Studio, String> {
        Ok(Studio { data: Arc::new(Data::load(dir)?), net, films: Default::default(), memory: Default::default(), current: Default::default() })
    }

    /// Films, papers, file formats and defaults, as the page lists them.
    pub fn lists(&self) -> &Value {
        &self.data.lists
    }

    pub fn current(&self) -> Option<Arc<Frame>> {
        self.current.read().unwrap().clone()
    }

    pub fn purge(&self) {
        self.memory.lock().unwrap().clear();
        *self.current.write().unwrap() = None;
    }

    fn film(&self, id: &str) -> Result<Arc<Film>, String> {
        let mut l = self.films.lock().unwrap();
        if let Some(f) = l.get(id) { return Ok(f.clone()) }
        let f = Arc::new(Film::load(&self.data, id)?);
        l.insert(id.into(), f.clone());
        Ok(f)
    }

    fn read(&self, path: &Path, p: &Physics) -> Result<Input, String> {
        let t = Instant::now();
        let s = cf_raw::load(path, &cf_raw::Options { denoiser: p.denoise.then_some(&*self.net), lens: p.lens })?;
        let light = light::from_report(&self.data, &s.report);
        let m = light::bridge_matrix(&self.data, light.0, light.1);
        let raw = bridge(&s.img, &m);
        let ev = meter(&raw);
        let gain = cf_core::fast::wide::exp2(ev);
        // metered before the film's spectral table, which is not proportional for small values
        let small_raw = fit_side(&raw, PREVIEW_SIDE).map(|v| v * gain as f32);
        Ok(Input { path: path.into(), small_scene: fit_side(&s.img, PREVIEW_SIDE), small_raw, plan: cf_raw::plan(&s.report), scene: s.img, report: s.report, ev, light, matrix: m.map(|r| r.map(|v| v * gain)), options: (p.denoise, p.lens), seconds: t.elapsed().as_secs_f64() })
    }

    /// Opens a photo, or develops the open one again with new settings. Steps already done are reused.
    pub fn open(&self, path: &Path, physics: Physics, status: Status) -> Result<Arc<Frame>, String> {
        let hit = { let m = self.memory.lock().unwrap(); m.iter().find(|f| f.input.path == path && f.physics == physics).cloned() };
        let frame = match hit {
            Some(f) => { f.remembered.store(true, Relaxed); f }
            None => {
                let (film, options) = (self.film(&physics.film)?, (physics.denoise, physics.lens));
                let known = { let m = self.memory.lock().unwrap(); m.iter().find(|f| f.input.path == path && f.input.options == options).map(|f| f.input.clone()) };
                let input = match known {
                    Some(i) => i,
                    None => { status("input", "Reading the file, denoising raw data"); Arc::new(self.read(path, &physics)?) }
                };
                status("physics", "Exposing and developing the negative");
                let t = Instant::now();
                let small = dev::develop(&self.data, &film, input.small_raw.clone(), &settings(&input, &physics, input.small_raw.h.max(input.small_raw.w)));
                Arc::new(Frame { remembered: false.into(), data: self.data.clone(), input, film, physics, small, table: OnceLock::new(), enlarger: Default::default(), tile: Default::default(), seconds: t.elapsed().as_secs_f64() })
            }
        };
        let mut m = self.memory.lock().unwrap();
        m.retain(|f| !Arc::ptr_eq(f, &frame) && f.input.path == path);
        m.push(frame.clone());
        if m.len() > MEMORY { m.remove(0); }
        *self.current.write().unwrap() = Some(frame.clone());
        Ok(frame)
    }
}

/// long: the whole picture's long side in pixels, which is 36 mm on the film.
fn settings(i: &Input, p: &Physics, long: usize) -> dev::Settings {
    dev::Settings { cct: i.light.0, duv: i.light.1, native_white: p.native_white, native_stops: p.native_stops, density_ev: p.density, dye_sep: p.dye_sep, grain: p.grain, halation: p.halation, pitch: 36000.0 / long as f64 }
}

fn r1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// What one print needs: the two tables, the preview's exposure and glare, and the light offsets.
struct Setup {
    printer: Arc<Printer>,
    to_paper: Arc<pr::ToPaper>,
    small: Arc<Img>,
    veil: Arc<Img>,
    lut: Arc<Lut3>,
    off: V3,
}

/// A part of `small` enlarged as if the whole had been enlarged to h x w.
fn enlarge_part(small: &Img, h: usize, w: usize, (y0, x0, th, tw): Area) -> Img {
    let at = |i: usize, n: usize, m: usize| { let t = ((i as f32 + 0.5) * m as f32 / n as f32 - 0.5).clamp(0.0, (m - 1) as f32); let j = (t as usize).min(m.saturating_sub(2)); (j, (j + 1).min(m - 1), t - j as f32) };
    let mut o = Img::new(th, tw, small.c);
    for y in 0..th {
        let (a, b, f) = at(y0 + y, h, small.h);
        for x in 0..tw {
            let (l, r, g) = at(x0 + x, w, small.w);
            for c in 0..small.c {
                let mix = |r0: usize| small.at(r0, l, c) * (1.0 - g) + small.at(r0, r, c) * g;
                o.d[(y * tw + x) * small.c + c] = mix(a) * (1.0 - f) + mix(b) * f;
            }
        }
    }
    o
}

impl Frame {
    pub fn seconds(&self) -> Value {
        json!({"input": r1(self.input.seconds), "physics": if self.remembered.load(Relaxed) { 0.0 } else { r1(self.seconds) }})
    }

    fn setup(&self, a: &Value) -> Result<Setup, String> {
        let asked = a["paper"].as_str().unwrap_or("recommended").to_string();
        let key = (pr::Grade::read(a), pr::offsets(a));
        let mut e = self.enlarger.lock().unwrap();
        if e.as_ref().is_none_or(|e| e.asked != asked) {
            let printer = Arc::new(Printer::load(&self.data, &self.film, &asked)?);
            let to_paper = pr::ToPaper::new(&self.film, &printer, &self.small);
            let mut small = self.small.map3(|p| to_paper.at(p));
            let veil = pr::veil(&small);
            pr::add_veil(&mut small, &veil);
            *e = Some(Enlarger { asked, printer, to_paper: Arc::new(to_paper), small: Arc::new(small), veil: Arc::new(veil), last: None });
        }
        let e = e.as_mut().unwrap();
        if e.last.as_ref().is_none_or(|l| l.0 != key) {
            let lut = Arc::new(pr::to_print(&e.printer, &key.0, &e.small, key.1));
            e.last = Some((key, lut));
        }
        let (key, lut) = e.last.as_ref().unwrap();
        Ok(Setup { printer: e.printer.clone(), to_paper: e.to_paper.clone(), small: e.small.clone(), veil: e.veil.clone(), lut: lut.clone(), off: key.1 })
    }

    pub fn preview(&self, a: &Value) -> Result<Vec<u8>, String> {
        if a["view"] == "negative" {
            return cf_out::jpeg(self.table.get_or_init(|| dev::light_table(&self.data, &self.film, &self.small)), 90, None);
        }
        let s = self.setup(a)?;
        cf_out::jpeg(&s.small.map3(pr::printed(&s.lut, s.off)), 90, Some(cf_out::p3_icc()))
    }

    pub fn before(&self) -> Result<Vec<u8>, String> {
        cf_out::plain_jpeg(&self.input.small_scene, self.input.ev, [1.0; 3])
    }

    fn develop(&self, scene: &Img) -> Img {
        let i = &self.input;
        dev::develop(&self.data, &self.film, bridge(scene, &i.matrix), &settings(i, &self.physics, i.scene.h.max(i.scene.w)))
    }

    /// The full-size negative of one area. The last one is kept, so grading at 1:1 does not develop it again.
    fn region(&self, at: Area) -> Arc<Img> {
        let mut t = self.tile.lock().unwrap();
        if let Some((a, d)) = &*t { if *a == at { return d.clone() } }
        let (y, x, h, w) = at;
        let s = &self.input.scene;
        let (y0, x0) = (y.saturating_sub(MARGIN), x.saturating_sub(MARGIN));
        let (y1, x1) = ((y + h + MARGIN).min(s.h), (x + w + MARGIN).min(s.w));
        let d = Arc::new(self.develop(&s.crop(y0, x0, y1 - y0, x1 - x0)).crop(y - y0, x - x0, h, w));
        *t = Some((at, d.clone()));
        d
    }

    /// A 1:1 tile of the full picture. Grain is only truly visible here.
    pub fn crop(&self, a: &Value, x: i64, y: i64, w: i64, h: i64, before: bool) -> Result<Vec<u8>, String> {
        let s = &self.input.scene;
        let (w, h) = (w.clamp(1, s.w.min(2048) as i64) as usize, h.clamp(1, s.h.min(2048) as i64) as usize);
        let (x, y) = (x.clamp(0, (s.w - w) as i64) as usize, y.clamp(0, (s.h - h) as i64) as usize);
        if before {
            return cf_out::plain_jpeg(&s.crop(y, x, h, w), self.input.ev, [1.0; 3]);
        }
        let at = (y, x, h, w);
        let dye = self.region(at);
        if a["view"] == "negative" {
            return cf_out::jpeg(&dev::light_table(&self.data, &self.film, &dye), 92, None);
        }
        let u = self.setup(a)?;
        let mut lh = dye.map3(|p| u.to_paper.at(p));
        // glare reaches over the whole picture, so a tile takes it from the preview
        pr::add_veil(&mut lh, &enlarge_part(&u.veil, s.h, s.w, at));
        cf_out::jpeg(&lh.change3(pr::printed(&u.lut, u.off)), 92, Some(cf_out::p3_icc()))
    }

    /// Develops and prints at full size, writes the file and returns its record.
    pub fn export(&self, a: &Value, format: &str, dir: &Path) -> Result<Value, String> {
        let t = Instant::now();
        let u = self.setup(a)?;
        let mut lh = self.develop(&self.input.scene).change3(|p| u.to_paper.at(p));
        let v = pr::veil(&lh);
        pr::add_veil(&mut lh, &v);
        drop(v);
        let p = lh.change3(pr::printed(&u.lut, u.off));
        let stem = format!("{}_{}_{}", self.input.path.file_stem().unwrap_or_default().to_string_lossy(), self.film.id, u.printer.paper);
        let (name, bytes) = match format {
            "jxl" => (format!("{stem}.jxl"), cf_out::jxl(&p)?),
            "tiff" => (format!("{stem}.tif"), cf_out::tiff(&p)),
            _ => (format!("{stem}.jpg"), cf_out::jpeg(&p, 96, Some(cf_out::p3_icc()))?),
        };
        std::fs::create_dir_all(dir).map_err(|e| format!("The output folder could not be made: {e}"))?;
        let path = dir.join(&name);
        cf_core::save(&path, &bytes).map_err(|e| format!("{name} could not be saved: {e}"))?;
        Ok(json!({"file": name, "path": path.to_string_lossy(), "source": self.input.path.file_name().map(|n| n.to_string_lossy()), "format": format, "bytes": bytes.len(), "shape": [p.h, p.w, 3], "seconds": r1(t.elapsed().as_secs_f64()), "module": "negaforge",
            "adjust": a, "physics": self.physics.json(), "auto_ev": (self.input.ev * 100.0).round() / 100.0, "scene_light": {"cct": self.input.light.0.round(), "duv": (self.input.light.1 * 1e4).round() / 1e4}, "plan": self.input.plan}))
    }
}
