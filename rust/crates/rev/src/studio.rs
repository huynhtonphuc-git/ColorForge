//! The ReversalForge engine behind the app: the scan read and repaired, the user's crop and turn, the positive, output. Each stage is kept,
//! so another film or crop does not read the scan again.
use cf_core::fast::Fast;
use crate::dust::{self, Pass};
use crate::film::{round, Data};
use crate::frame::{self, Frame as Cut};
use crate::positive::{Base, Options, Positive, PREVIEW};
use crate::roll::{add, Kind};
use crate::scan::{self, level, Cal, Fix, RollData, Status};
use cf_core::morph::rotate;
use cf_core::ops::{fit_side, percentile};
use cf_core::Img;
use cf_raw::denoise::Net;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

const ANGLE_MAX: f64 = 15.0;
const CROP_MIN: usize = 64;
const SCANS: usize = 2;

/// The user's crop and turn: mirror, quarter turns, a fine angle (degrees, counter-clockwise), then a crop in fractions of that picture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geometry {
    pub mirror: bool,
    pub turns: usize,
    pub angle: f64,
    /// x0, y0, x1, y1
    pub crop: Option<[f64; 4]>,
}

impl Geometry {
    pub fn read(v: &Value) -> Geometry {
        let crop = v["crop"].as_array().filter(|a| a.len() == 4).map(|a| {
            let c: [f64; 4] = std::array::from_fn(|i| a[i].as_f64().filter(|v| v.is_finite()).unwrap_or((i / 2) as f64).clamp(0.0, 1.0));
            [c[0].min(c[2]), c[1].min(c[3]), c[0].max(c[2]), c[1].max(c[3])].map(|v| round(v, 5))
        });
        Geometry { mirror: v["mirror"].as_bool().unwrap_or(false), turns: v["turns"].as_i64().unwrap_or(0).rem_euclid(4) as usize, angle: round(v["angle"].as_f64().filter(|v| v.is_finite()).unwrap_or(0.0).clamp(-ANGLE_MAX, ANGLE_MAX), 2), crop: crop.filter(|c| c[0] > 1e-4 || c[1] > 1e-4 || c[2] < 1.0 - 1e-4 || c[3] < 1.0 - 1e-4) }
    }

    /// nearest: for masks.
    pub fn apply(&self, x: &Img, nearest: bool) -> Img {
        let mut a = if self.mirror { mirror(x) } else { x.clone() };
        if self.turns > 0 { a = a.rot90(self.turns) }
        if self.angle.abs() > 1e-3 { a = rotate(&a, self.angle, nearest) }
        let Some(c) = self.crop else { return a };
        let side = |lo: f64, hi: f64, n: usize| {
            let (a, b) = ((lo * n as f64).round_ties_even() as usize, (hi * n as f64).round_ties_even() as usize);
            let b = b.max(a + CROP_MIN).min(n);
            (b.saturating_sub((b - a.min(b)).max(CROP_MIN)), b)
        };
        let ((x0, x1), (y0, y1)) = (side(c[0], c[2], a.w), side(c[1], c[3], a.h));
        a.crop(y0, x0, y1 - y0, x1 - x0)
    }

    fn json(&self) -> Value {
        json!({"mirror": self.mirror, "turns": self.turns, "angle": self.angle, "crop": self.crop})
    }
}

fn mirror(x: &Img) -> Img {
    let mut o = x.clone();
    o.d.par_chunks_mut(x.w * x.c).for_each(|r| (0..x.w / 2).for_each(|i| (0..x.c).for_each(|c| r.swap(i * x.c + c, (x.w - 1 - i) * x.c + c))));
    o
}

/// The choices on the page, complete.
#[derive(Clone, Debug, PartialEq)]
pub struct Physics {
    all: Value,
    pub geometry: Geometry,
}

impl Physics {
    pub fn parse(data: &Data, v: &Value) -> Physics {
        let mut all = data.lists["physics"].clone();
        let o = all.as_object_mut().unwrap();
        for (k, d) in o.iter_mut() { if let Some(n) = v.get(k).filter(|n| d.is_null() || n.is_string() == d.is_string() && !n.is_null()) { *d = n.clone() } }
        let geometry = Geometry::read(&all);
        if let (Some(o), Value::Object(g)) = (all.as_object_mut(), geometry.json()) { o.extend(g) }
        Physics { all, geometry }
    }

    pub fn json(&self) -> Value {
        self.all.clone()
    }

    /// What the scan itself depends on.
    fn input(&self) -> [String; 4] {
        ["denoise", "dust", "frame", "light_fix"].map(|k| self.all[k].as_str().unwrap_or("auto").to_string())
    }

    /// Share of the scan's luminance texture kept when the sensor noise is reduced.
    fn keep(&self) -> f64 {
        match self.all["denoise"].as_str().unwrap_or("auto") { "max" => 0.0, "medium" => 0.5, "low" => 0.85, "off" => 1.0, _ => 0.25 }
    }
}

/// One scan, calibrated, framed and repaired, before the user's crop and any film.
pub struct Scan {
    pub path: PathBuf,
    input: [String; 4],
    pub make: String,
    pub model: String,
    pub cal: Cal,
    /// The picture's place on the scan.
    pub cut: Cut,
    pub d: Img,
    /// The scan as it looks: the share of the light passed, sRGB-coded.
    before: Vec<u8>,
    pub mask: Vec<bool>,
    pub dust: dust::Report,
    pub neutral: f64,
    keep: f64,
    pub roll: Arc<RollData>,
    small: OnceLock<Img>,
    seconds: f64,
}

/// A scan turned positive: what the preview, the tiles and the export read.
pub struct Frame {
    data: Arc<Data>,
    pub scan: Arc<Scan>,
    pub physics: Physics,
    pub positive: Positive,
    seconds: f64,
}

pub struct Studio {
    data: Arc<Data>,
    net: Arc<Net>,
    cache: Option<PathBuf>,
    roll: Mutex<Option<Arc<RollData>>>,
    scans: Mutex<Vec<Arc<Scan>>>,
    current: RwLock<Option<Arc<Frame>>>,
}

/// Lifts a frame whose base is not measured, so that nothing in it is clearer than film base.
fn neutral(d: &Img) -> f64 {
    let (y, x) = (d.h / 10, d.w / 10);
    let m = crate::tri::mean_img(&d.crop(y, x, d.h - 2 * y, d.w - 2 * x));
    (-percentile(&m.d, 0.1)).max(0.0)
}

impl Studio {
    /// dir: data/reversalforge. cache: where what was learnt from a roll is kept between runs.
    pub fn new(dir: &Path, net: Arc<Net>, cache: Option<PathBuf>) -> Result<Studio, String> {
        Ok(Studio { data: Arc::new(Data::load(dir)?), net, cache, roll: Default::default(), scans: Default::default(), current: Default::default() })
    }

    /// Films, kinds, file formats and defaults, as the page lists them.
    pub fn lists(&self) -> &Value {
        &self.data.lists
    }

    pub fn current(&self) -> Option<Arc<Frame>> {
        self.current.read().unwrap().clone()
    }

    /// Nothing is shown any more; what was read stays.
    pub fn close(&self) {
        *self.current.write().unwrap() = None;
    }

    pub fn purge(&self) {
        self.close();
        self.scans.lock().unwrap().clear();
        *self.roll.lock().unwrap() = None;
    }

    fn roll(&self, path: &Path, fix: Fix, status: Status) -> Result<Arc<RollData>, String> {
        let mut r = self.roll.lock().unwrap();
        if let Some(r) = r.as_ref().filter(|r| r.key == scan::roll_key(path, fix)) { return Ok(r.clone()) }
        let n = Arc::new(scan::read_roll(&self.data, path, fix, self.cache.as_deref(), status)?);
        *r = Some(n.clone());
        Ok(n)
    }

    fn read(&self, path: &Path, p: &Physics, status: Status) -> Result<Scan, String> {
        let input = p.input();
        let (keep, fix) = (p.keep(), Fix::read(&p.all));
        let (framed, clean) = (input[2] == "auto", keep < 1.0);
        let roll = self.roll(path, fix, status)?;
        let t = Instant::now();
        status("input", if clean { "Reading the scan, reducing sensor noise" } else { "Reading the scan" });
        let cf_raw::camera::Native { make, model, iso, exposure_s, rgb, noisy, .. } = cf_raw::camera::native(path, clean.then_some(&*self.net))?;
        status("input", "Measuring the light and the film base");
        let cal = roll.reference.frame(noisy.as_ref().unwrap_or(&rgb), iso, exposure_s.unwrap_or(1.0), fix)?;
        let turn = |x: Img| if framed { level(&x, cal.skew).unwrap_or(x) } else { x };
        let full = turn(cal.density(&rgb));
        let cut = if framed { frame::find(&full, cal.measured) } else { Cut::whole(full.h, full.w) };
        let mut d = cut.cut(&full);
        drop(full);
        let light = cal.light.map(|v| 1.0 / v as f32);
        let mut b = cut.cut(&turn(rgb));
        b.each_px(|p| (0..3).for_each(|c| p[c] *= light[c]));
        let before = cf_out::encode8(&b);
        drop(b);
        let neutral = if cal.measured { 0.0 } else { neutral(&d) };
        let lift = |d: &mut Img| if neutral > 0.0 { add(d, [neutral as f32; 3]) };
        lift(&mut d);
        let noisy = noisy.map(|n| { let mut n = cut.cut(&turn(cal.density(&n))); lift(&mut n); n });
        if let Some(n) = noisy.as_ref().filter(|_| keep > 0.0) { dust::give_back(&mut d, n, keep) }
        let (mut mask, mut report) = (vec![false; d.h * d.w], dust::Report::default());
        if input[1] == "auto" {
            status("input", "Finding dust and scratches");
            (mask, report) = dust::detect(noisy.as_ref().unwrap_or(&d), &[Pass::Dust, Pass::Hair, Pass::Scratch]);
            if noisy.is_some() {
                let (m, r) = dust::detect(&d, &[Pass::Flat]);
                mask.par_iter_mut().zip(&m).for_each(|(a, b)| *a |= b);
                report.flat_specks = r.flat_specks;
                report.pixels_pct = round(100.0 * mask.iter().filter(|v| **v).count() as f64 / mask.len() as f64, 4);
            }
            dust::repair(&mut d, &mask);
        }
        Ok(Scan { path: path.into(), input, make, model, cal, cut, d, before, mask, dust: report, neutral, keep, roll, small: OnceLock::new(), seconds: t.elapsed().as_secs_f64() })
    }

    /// Opens a scan, or turns the open one positive again with new settings. Steps already done are reused.
    pub fn open(&self, path: &Path, v: &Value, status: Status) -> Result<Arc<Frame>, String> {
        let physics = Physics::parse(&self.data, v);
        if let Some(f) = self.current().filter(|f| f.scan.path == path && f.physics == physics) { return Ok(f) }
        let known = { let m = self.scans.lock().unwrap(); m.iter().find(|s| s.path == path && s.input == physics.input()).cloned() };
        let s = match known { Some(s) => s, None => Arc::new(self.read(path, &physics, status)?) };
        {
            let mut m = self.scans.lock().unwrap();
            m.retain(|o| o.path != path);
            m.push(s.clone());
            if m.len() > SCANS { m.remove(0); }
        }
        status("physics", "Turning the negative positive");
        let t = Instant::now();
        let base = Base { base_t: s.cal.base_t, measured: s.cal.measured, light: s.cal.light, model: s.model.clone() };
        let positive = Positive::new(&self.data, &s.roll.roll, &base, physics.geometry.apply(&s.d, false), &Options::read(&physics.all))?;
        let f = Arc::new(Frame { data: self.data.clone(), scan: s, physics, positive, seconds: t.elapsed().as_secs_f64() });
        *self.current.write().unwrap() = Some(f.clone());
        Ok(f)
    }
}

impl Frame {
    pub fn seconds(&self) -> Value {
        json!({"input": round(self.scan.seconds, 1), "physics": round(self.seconds, 1)})
    }

    fn film_name(&self, id: &str) -> Value {
        self.data.lists["films"].as_array().into_iter().flatten().find(|f| f["id"] == id).map_or(json!(id), |f| f["name"].clone())
    }

    /// What the page shows about the open scan.
    pub fn photo(&self) -> Value {
        let (s, p, r) = (&self.scan, &self.positive, &self.scan.roll.roll);
        json!({"file": s.path.file_name().map(|n| n.to_string_lossy()), "path": s.path.to_string_lossy(), "width": p.d.w, "height": p.d.h, "framed_width": s.d.w, "framed_height": s.d.h, "make": s.make, "model": s.model,
            "kind": p.tri.kind.id(), "kind_source": self.kind_source(), "film": p.film, "film_name": self.film_name(&p.film), "film_auto": r.film.film_id, "film_top": r.film.top3.iter().map(|g| json!({"id": g.film_id, "name": self.film_name(&g.film_id), "p": g.prob})).collect::<Vec<_>>(),
            "film_confidence": r.film.confidence, "cinema_xpro": p.cinema, "frames": r.frames, "dust": {"specks": s.dust.specks, "pixels_pct": s.dust.pixels_pct}, "seconds": self.seconds()})
    }

    fn kind_source(&self) -> &'static str {
        if self.physics.all["kind"] == "auto" { "roll" } else { "set by user" }
    }

    pub fn preview(&self, a: &Value) -> Result<Vec<u8>, String> {
        cf_out::jpeg(&self.positive.view(a), 90, Some(cf_out::p3_icc()))
    }

    pub fn scan_picture(&self) -> Img {
        self.physics.geometry.apply(&cf_out::decode8(&self.scan.before, self.scan.d.h, self.scan.d.w), false)
    }

    pub fn before(&self) -> Result<Vec<u8>, String> {
        cf_out::jpeg(&fit_side(&self.scan_picture(), PREVIEW), 90, None)
    }

    /// A 1:1 tile of the full picture, the same pixels as in the export.
    pub fn crop(&self, a: &Value, x: i64, y: i64, w: i64, h: i64, before: bool) -> Result<Vec<u8>, String> {
        let d = &self.positive.d;
        let (w, h) = (w.clamp(1, d.w.min(2048) as i64) as usize, h.clamp(1, d.h.min(2048) as i64) as usize);
        let (x, y) = (x.clamp(0, (d.w - w) as i64) as usize, y.clamp(0, (d.h - h) as i64) as usize);
        if before { return cf_out::jpeg(&self.scan_picture().crop(y, x, h, w), 90, None) }
        cf_out::jpeg(&self.positive.region(a, y, x, h, w), 92, Some(cf_out::p3_icc()))
    }

    /// For the crop tool: the framed scan turned but not cropped, as a quick rough positive. Not the colour engine.
    pub fn framing(&self, v: &Value) -> Result<Vec<u8>, String> {
        let mut g = Geometry::read(v);
        g.crop = None;
        let mut d = g.apply(self.scan.small.get_or_init(|| fit_side(&self.scan.d, PREVIEW)), false);
        let c = d.crop(d.h / 10, d.w / 10, d.h - 2 * (d.h / 10), d.w - 2 * (d.w / 10));
        let ends: [(f32, f32); 3] = std::array::from_fn(|k| { let p = c.plane(k); (percentile(&p.d, 1.0) as f32, percentile(&p.d, 99.0) as f32) });
        let slide = self.positive.tri.kind == Kind::Slide;
        d.each_px(|p| (0..3).for_each(|k| { let (lo, hi) = ends[k]; let x = ((p[k] - lo) / (hi - lo).max(1e-3)).clamp(0.0, 1.0); p[k] = (if slide { 1.0 - x } else { x }).qpow(2.2) }));
        cf_out::jpeg(&d, 88, None)
    }

    /// Writes the picture at full size, and the mask of repaired pixels beside it. Returns the record.
    pub fn export(&self, a: &Value, format: &str, dir: &Path) -> Result<Value, String> {
        let t = Instant::now();
        let (s, pos) = (&self.scan, &self.positive);
        let p = pos.full(a);
        let stem = format!("{}_{}", s.path.file_stem().unwrap_or_default().to_string_lossy(), pos.tri.kind.id());
        let (name, bytes) = match format {
            "jxl" => (format!("{stem}.jxl"), cf_out::jxl(&p)?),
            "tiff" => (format!("{stem}.tif"), cf_out::tiff(&p)),
            _ => (format!("{stem}.jpg"), cf_out::jpeg(&p, 96, Some(cf_out::p3_icc()))?),
        };
        std::fs::create_dir_all(dir).map_err(|e| format!("The output folder could not be made: {e}"))?;
        let save = |name: &str, b: &[u8]| cf_core::save(&dir.join(name), b).map_err(|e| format!("{name} could not be saved: {e}"));
        save(&name, &bytes)?;
        let mut mask = None;
        if s.mask.iter().any(|v| *v) {
            let m = self.physics.geometry.apply(&Img { h: s.d.h, w: s.d.w, c: 1, d: s.mask.iter().map(|&v| v as u8 as f32).collect() }, true);
            let file = format!("{stem}_dustmask.png");
            save(&file, &cf_out::mask_png(&m.d.iter().map(|&v| v > 0.5).collect::<Vec<_>>(), m.h, m.w)?)?;
            mask = Some(file);
        }
        let mut dust = json!(s.dust);
        dust["mask"] = json!(mask);
        let (r, c, g) = (&s.roll.roll, &s.cut, &pos.grey);
        Ok(json!({"file": name, "path": dir.join(&name).to_string_lossy(), "source": s.path.file_name().map(|n| n.to_string_lossy()), "format": format, "bytes": bytes.len(), "shape": [p.h, p.w, 3], "seconds": round(t.elapsed().as_secs_f64(), 1), "module": "reversalforge", "adjust": a, "physics": self.physics.all,
            "calibration": {"source": s.cal.source, "base_T": s.cal.base_t, "light": s.cal.light, "skew": s.cal.skew, "neutral_correction": round(s.neutral, 3), "denoise": {"pmrid_strength": if s.keep < 1.0 { 1.0 } else { 0.0 }, "luma_texture_kept": s.keep, "provenance": "assumption"}, "frame_box": [c.y0, c.y1, c.x0, c.x1], "frame": s.input[2], "geometry": self.physics.geometry.json()},
            "inversion": {"engine": "adaptive_trichrome", "camera": pos.camera, "kind": pos.tri.kind.id(), "kind_source": self.kind_source(), "film": pos.film, "cinema_xpro": pos.cinema, "film_id": r.film, "frames": r.frames, "sun": r.sun, "sun_measured": r.sun_measured,
                "grey_line": {"gamma": g.gamma, "speed": g.speed, "rms": g.rms, "confidence": g.confidence, "coverage_bands": g.coverage, "illum_spread": g.light_spread}},
            "dust": dust, "timing": pos.report()}))
    }
}
