//! The ChromeForge engine behind the app: input, physics, colour, calibrate, output, with each stage kept so sliders stay quick.
use crate::{card::*, stock::Common, view::*};
use cf_core::{color, ops::*, wheels::Wheels, Img};
use cf_raw::denoise::Net;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

pub const PREVIEW_SIDE: usize = 1600;
/// Renders kept per photo, so going back to a film or setting is instant.
const MEMORY: usize = 3;

/// One opened photo, before any film.
pub struct Input {
    pub path: PathBuf,
    pub scene: Img,
    pub small: Img,
    pub report: Value,
    pub plan: Value,
    deblurred: std::sync::OnceLock<Img>,
    options: (bool, bool),
    seconds: f64,
}

/// A photo on a film: what the preview, the crops and the export read.
pub struct Frame {
    pub input: Arc<Input>,
    pub card: Arc<Card>,
    pub physics: Physics,
    pub film: Developed,
    small: Img,
    seconds: f64,
}

pub struct Studio {
    dir: PathBuf,
    cards: Value,
    common: Arc<Common>,
    loaded: Mutex<HashMap<String, Arc<Card>>>,
    net: Arc<Net>,
    memory: Mutex<Vec<Arc<Frame>>>,
    current: RwLock<Option<Arc<Frame>>>,
}

pub type Status<'a> = &'a (dyn Fn(&str, &str) + Sync);

fn adjust(v: &Value) -> Adjust {
    let n = |k: &str| v[k].as_f64().filter(|v| v.is_finite()).unwrap_or(0.0);
    let view = match v["view"].as_str() { Some("scan") => View::Scan, Some("projected") => View::Projected, Some("projector") => View::Projector, _ => View::Lightbox };
    Adjust { wheels: Wheels([(n("hl_hue"), n("hl_amt")), (n("mid_hue"), n("mid_amt")), (n("sh_hue"), n("sh_amt"))]), exposure: n("exposure"), temp: n("temp"), tint: n("tint"), contrast: n("contrast"), low: n("low"), mid: n("mid"), high: n("high"), saturation: n("saturation"), vibrance: n("vibrance"), view }
}

/// The photo without film, for comparison: a plain sRGB picture with a gentle highlight roll-off.
pub fn plain_jpeg(x: &Img, ev: f64, white: [f32; 3]) -> Result<Vec<u8>, String> {
    let (m, k) = (color::to32(&color::from_bt2020(&cf_out::SRGB)), 2f64.powf(ev) as f32);
    let mut o = x.clone();
    o.each_px(|p| {
        let q = color::apply32(&m, [p[0] * k * white[0], p[1] * k * white[1], p[2] * k * white[2]]);
        p.copy_from_slice(&q.map(|v| { let v = v.max(0.0); v / (1.0 + v / 4.0) }));
    });
    cf_out::jpeg(&o, 90, None)
}

impl Studio {
    /// dir: data/chromeforge
    pub fn new(dir: &Path, net: Arc<Net>) -> Result<Studio, String> {
        let b = std::fs::read(dir.join("cards.json")).map_err(|e| format!("cards.json: {e}"))?;
        Ok(Studio { dir: dir.into(), cards: serde_json::from_slice(&b).map_err(|e| e.to_string())?, common: Arc::new(Common::load(dir)?), loaded: Default::default(), net, memory: Default::default(), current: Default::default() })
    }

    /// The film cards and the file formats, as the page lists them.
    pub fn films(&self) -> (&Value, &Value) {
        (&self.cards["films"], &self.cards["formats"])
    }

    pub fn current(&self) -> Option<Arc<Frame>> {
        self.current.read().unwrap().clone()
    }

    /// Frees every open photo; the films stay loaded.
    pub fn purge(&self) {
        self.memory.lock().unwrap().clear();
        *self.current.write().unwrap() = None;
    }

    fn card(&self, id: &str) -> Result<Arc<Card>, String> {
        let mut l = self.loaded.lock().unwrap();
        if let Some(c) = l.get(id) {
            return Ok(c.clone());
        }
        let c = Arc::new(Card::load(&self.dir, &self.cards, self.common.clone(), id)?);
        l.insert(id.into(), c.clone());
        Ok(c)
    }

    /// Opens a photo, or develops the open one again with new settings. Steps already done are reused.
    pub fn open(&self, path: &Path, physics: Physics, status: Status) -> Result<Arc<Frame>, String> {
        let hit = { let m = self.memory.lock().unwrap(); m.iter().find(|f| f.input.path == path && f.physics == physics).cloned() };
        let frame = match hit {
            Some(f) => f,
            None => {
                let (card, options) = (self.card(&physics.film)?, (physics.denoise, physics.lens));
                let known = { let m = self.memory.lock().unwrap(); m.iter().find(|f| f.input.path == path && f.input.options == options).map(|f| f.input.clone()) };
                let input = match known {
                    Some(i) => i,
                    None => {
                        status("input", "Reading the file, denoising raw data");
                        let t = Instant::now();
                        let s = cf_raw::load(path, &cf_raw::Options { denoiser: physics.denoise.then_some(&*self.net), lens: physics.lens })?;
                        Arc::new(Input { path: path.into(), small: fit_side(&s.img, PREVIEW_SIDE), plan: cf_raw::plan(&s.report), scene: s.img, report: s.report, deblurred: Default::default(), options, seconds: t.elapsed().as_secs_f64() })
                    }
                };
                let scene = if physics.deblur && input.report["phone_profile"] == "REDMI_TURBO4PRO" {
                    input.deblurred.get_or_init(|| { status("input", "Removing lens and sensor blur"); cf_raw::restore::remove_phone_blur(&input.scene) })
                } else { &input.scene };
                status("physics", "Interimage, film edge effect and grain");
                let t = Instant::now();
                let film = card.develop(&self.common, scene, &physics, card.meter(&input.scene, &physics));
                let small = fit_side(&film.log_h, PREVIEW_SIDE);
                Arc::new(Frame { card, physics, small, film, seconds: t.elapsed().as_secs_f64(), input: input.clone() })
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

fn r1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

impl Frame {
    fn view(&self, a: &Value) -> Adjust {
        let mut a = adjust(a);
        if self.card.full_texture(&self.physics) {
            a.view = View::Scanner;
        } else if self.card.graded && a.view == View::Projector {
            a.view = View::Projected; // the looks were made for a screen
        }
        a
    }

    pub fn seconds(&self) -> Value {
        json!({"input": r1(self.input.seconds), "physics": r1(self.seconds)})
    }

    pub fn preview(&self, a: &Value) -> Result<Vec<u8>, String> {
        cf_out::jpeg(&develop(&self.card.tables, &self.small, &self.view(a), um_per_px(&self.small), false), 90, Some(cf_out::p3_icc()))
    }

    pub fn before(&self, a: &Value) -> Result<Vec<u8>, String> {
        self.plain(&self.input.small, a)
    }

    fn plain(&self, x: &Img, a: &Value) -> Result<Vec<u8>, String> {
        let a = adjust(a);
        plain_jpeg(x, self.film.ev + a.exposure, manual_white(a.temp, a.tint))
    }

    /// A 1:1 tile of the full picture. Grain is only truly visible here.
    pub fn crop(&self, a: &Value, x: i64, y: i64, w: i64, h: i64, before: bool) -> Result<Vec<u8>, String> {
        let f = &self.film.log_h;
        let (w, h) = (w.clamp(1, f.w.min(4096) as i64) as usize, h.clamp(1, f.h.min(4096) as i64) as usize);
        let (x, y) = (x.clamp(0, (f.w - w) as i64) as usize, y.clamp(0, (f.h - h) as i64) as usize);
        if before {
            let s = &self.input.scene;
            if (s.h, s.w) == (f.h, f.w) {
                return self.plain(&s.crop(y, x, h, w), a);
            }
            // the film image is smaller: the same area of the scene, reduced
            let r = s.h as f64 / f.h as f64;
            let at = |v: usize, n: usize| ((v as f64 * r) as usize).min(n);
            let (y0, y1, x0, x1) = (at(y, s.h - 1), at(y + h, s.h), at(x, s.w - 1), at(x + w, s.w));
            return self.plain(&resize_area(&s.crop(y0, x0, (y1 - y0).max(1), (x1 - x0).max(1)), h, w), a);
        }
        cf_out::jpeg(&develop(&self.card.tables, &f.crop(y, x, h, w), &self.view(a), self.film.pitch, false), 92, Some(cf_out::p3_icc()))
    }

    /// Writes the finished picture and returns its record.
    pub fn export(&self, a: &Value, format: &str, dir: &Path) -> Result<Value, String> {
        let t = Instant::now();
        let adj = self.view(a);
        let make = |hdr: bool| develop(&self.card.tables, &self.film.log_h, &adj, self.film.pitch, hdr);
        let stem = format!("{}_{}", self.input.path.file_stem().unwrap_or_default().to_string_lossy(), self.card.tag);
        let (name, bytes) = match format {
            "jpeg" => (format!("{stem}.jpg"), cf_out::jpeg(&make(false), 96, Some(cf_out::p3_icc()))?),
            "jxl" => (format!("{stem}.jxl"), cf_out::jxl(&make(false))?),
            "dng" => (format!("{stem}.dng"), cf_out::linear_dng(&make(true), &format!("ChromeForge {}", self.card.tables.st.name))),
            _ => (format!("{stem}_hdr.jpg"), cf_out::hdr_jpeg(&make(false), &make(true), 95)?),
        };
        std::fs::create_dir_all(dir).map_err(|e| format!("The output folder could not be made: {e}"))?;
        let path = dir.join(&name);
        std::fs::write(&path, &bytes).map_err(|e| format!("{name} could not be saved: {e}"))?;
        let f = &self.film;
        Ok(json!({"file": name, "path": path.to_string_lossy(), "source": self.input.path.file_name().map(|n| n.to_string_lossy()), "format": format, "bytes": bytes.len(), "shape": [f.log_h.h, f.log_h.w, 3], "seconds": r1(t.elapsed().as_secs_f64()),
            "adjust": a, "physics": self.physics.json(), "auto_ev": (f.ev * 100.0).round() / 100.0, "exposure_mode": if self.card.full_texture(&self.physics) { "slide_meter" } else { "auto" }, "resolution": f.resolution, "view": format!("{:?}", adj.view).to_lowercase(), "plan": self.input.plan}))
    }
}
