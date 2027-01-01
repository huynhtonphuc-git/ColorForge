//! CineForge behind the page: a photo is opened, its looks are solved, and only the chosen one is rendered at full size.
use crate::server::{number, Engine, Query, Status};
use cf_cine::{Grade, Options, Preview, VISION};
use cf_core::Img;
use cf_raw::denoise::Net;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

struct Input {
    path: PathBuf,
    scene: Img,
    report: Value,
    ev100: Option<f64>,
    /// denoise, lens correction
    options: (bool, bool),
    seconds: f64,
}

struct Photo {
    input: Arc<Input>,
    options: Options,
    made: Arc<Preview>,
    tiles: Arc<Vec<Vec<u8>>>,
    looks_s: f64,
    render_s: Option<f64>,
    /// the last file of each look
    renders: Map<String, Value>,
}

pub struct Cine {
    engine: cf_cine::Engine,
    net: Arc<Net>,
    photo: RwLock<Option<Photo>>,
}

/// File type, extension, name, detail.
const FORMATS: [(&str, &str, &str, &str); 3] = [("jpeg", "jpg", "JPEG", "8-bit sRGB, universal"), ("png", "png", "PNG", "16-bit sRGB, lossless"), ("tiff", "tif", "TIFF", "16-bit sRGB, for printing or archiving")];
const TONAL: [(&str, &str); 6] = [("auto", "Auto"), ("day_hard", "Hard daylight"), ("day_soft", "Soft daylight"), ("atmosphere", "Atmosphere"), ("dusk", "Dusk"), ("night", "Night")];

fn r1(v: f64) -> f64 { (v * 10.0).round() / 10.0 }

fn input_options(v: &Value) -> (bool, bool) { (v["denoise"].as_str().unwrap_or("auto") == "auto", v["lens"].as_bool().unwrap_or(true)) }

fn show(o: &Options, (denoise, lens): (bool, bool)) -> Value {
    let mut v = o.show();
    v["denoise"] = json!(if denoise { "auto" } else { "off" });
    v["lens"] = json!(lens);
    v
}

impl Cine {
    pub fn new(data: &Path, net: Arc<Net>) -> Result<Cine, String> {
        Ok(Cine { engine: cf_cine::Engine::load(&data.join("cineforge"))?, net, photo: Default::default() })
    }

    /// The parts of the engine with what is lost without them, the lists of the page, and the open photo's looks.
    fn state(&self) -> Value {
        let part = |id: &str, name: &str, role: &str, ok: bool, file: &str, missing: &str| json!({"id": id, "name": name, "role": role, "ok": ok, "file": format!("data/cineforge/{file}"), "missing": missing});
        json!({
            "models": [part("depth", "Depth Anything V2 Small", "near / far map for the depth look", self.engine.depth.is_some(), VISION[0], "no cinema deep + depth look"),
                part("embed", "SigLIP 2 base", "matches film colours to the scene", self.engine.embed.is_some(), VISION[1], "film colours are ranked by popularity, not by this scene"),
                part("looks", "Film look library", "16 film colour looks, numbers only", true, "looks.json", "no film colour looks")],
            "tonal": TONAL.map(|(id, name)| json!({"id": id, "name": name})), "formats": FORMATS.map(|(id, ext, name, detail)| json!({"id": id, "ext": format!(".{ext}"), "bits": if id == "jpeg" { 8 } else { 16 }, "name": name, "detail": detail})),
            "defaults": Self::defaults(), "photo": self.photo.read().unwrap().as_ref().map(Photo::info)
        })
    }

    fn defaults() -> Value { show(&Options::read(&Value::Null), (true, true)) }

    fn solve(&self, input: Arc<Input>, v: &Value, status: Status) -> Result<Value, String> {
        status("looks", "Measuring the photo and solving the looks");
        let (t, options) = (Instant::now(), Options::read(v));
        let made = self.engine.preview(&input.scene, input.ev100, &options);
        let tiles = made.tiles.iter().map(|t| cf_out::srgb_jpeg(t, made.h, made.w, 90)).collect::<Result<Vec<_>, _>>()?;
        let (r, s) = (&input.report, &input.scene);
        let c = &r["capture"];
        let mut out = json!({"physics": show(&options, input.options), "plan": cf_raw::plan(r),
            "capture": {"make": r["make"], "model": r["model"], "width": s.w, "height": s.h, "input_width": s.w, "input_height": s.h, "film_resolution": null, "iso": c["iso"], "exposure_s": c["exposure_s"], "fnumber": c["fnumber"], "focal_mm": c["focal_mm"],
                "white_k": r["colour"]["cct_K"], "source_class": r["source_class"], "wb_source": r["colour"]["wb_source"], "note": r["note"], "clipped_pct": r["stats"]["clipped_pixels_pct"]}});
        let p = Photo { input, options, made: Arc::new(made), tiles: Arc::new(tiles), looks_s: r1(t.elapsed().as_secs_f64()), render_s: None, renders: Map::new() };
        out["seconds"] = p.seconds();
        *self.photo.write().unwrap() = Some(p);
        out["cine"] = self.state();
        Ok(out)
    }

    fn render(&self, v: &Value, dir: &Path, status: Status) -> Result<Value, String> {
        let t = Instant::now();
        let (input, look) = {
            let p = self.photo.read().unwrap();
            let p = p.as_ref().ok_or("no photo open in CineForge")?;
            let id = v["look"].as_u64().unwrap_or(0) as usize;
            (p.input.clone(), p.made.looks.iter().find(|l| l.id == id).cloned().ok_or_else(|| format!("There is no look {id}"))?)
        };
        let (format, ext, ..) = FORMATS.into_iter().find(|f| Some(f.0) == v["format"].as_str()).unwrap_or(FORMATS[0]);
        status("render", &format!("Rendering look {} at full size{}", look.id, if look.depth { ", with a new depth map" } else { "" }));
        let mut x = self.engine.finish(&input.scene, &look);
        let grade = Grade::read(&v["grade"]);
        if !grade.is_off() { grade.apply(&mut x) }
        status("render", "Writing the file");
        let b = match format { "png" => cf_out::srgb_png(&x)?, "tiff" => cf_out::srgb_tiff(&x), _ => cf_out::srgb_jpeg(&cf_cine::to8(&x), x.h, x.w, 95)? };
        std::fs::create_dir_all(dir).map_err(|e| format!("{} could not be made: {e}", dir.display()))?;
        // an earlier render of the same look, perhaps with another grade, is kept
        let stem = format!("{}__cine{}", input.path.file_stem().unwrap_or_default().to_string_lossy(), look.id);
        let file = (1..).map(|n| if n == 1 { format!("{stem}.{ext}") } else { format!("{stem}_{n}.{ext}") }).find(|f| !dir.join(f).exists()).unwrap();
        let path = dir.join(&file);
        std::fs::write(&path, &b).map_err(|e| format!("{file} could not be written: {e}"))?;
        let moved: Map<String, Value> = grade.show().into_iter().filter_map(|(k, v)| v.as_f64().filter(|v| *v != 0.0).map(|v| (k, json!(r1(v))))).collect();
        let s = r1(t.elapsed().as_secs_f64());
        let r = json!({"file": file, "path": path.to_string_lossy(), "bytes": b.len(), "shape": [x.h, x.w, 3], "seconds": s, "format": format, "look": look.label, "look_id": look.id, "grade": moved});
        if let Some(p) = self.photo.write().unwrap().as_mut() {
            p.render_s = Some(s);
            p.renders.insert(look.id.to_string(), r.clone());
        }
        Ok(r)
    }
}

impl Photo {
    fn seconds(&self) -> Value {
        let mut s = json!({"input": self.input.seconds, "looks": self.looks_s});
        if let Some(r) = self.render_s { s["render"] = json!(r) }
        s
    }

    fn info(&self) -> Value {
        let (i, r) = (&self.input, &self.input.report);
        let c = &r["capture"];
        json!({"looks": self.made.looks.iter().enumerate().map(|(k, l)| json!({"id": l.id, "label": l.label, "note": l.note, "depth": l.depth, "recommended": k == 0})).collect::<Vec<_>>(), "ev100": i.ev100.map(r1), "options": show(&self.options, i.options),
            "seconds": self.seconds(), "renders": self.renders, "width": i.scene.w, "height": i.scene.h, "make": r["make"], "model": r["model"], "kind": cf_raw::plan(r)["kind"], "exposure": {"iso": c["iso"], "exposure_s": c["exposure_s"], "fnumber": c["fnumber"]}})
    }
}

impl Engine for Cine {
    fn select(&self) -> Value { json!({"physics": Self::defaults(), "cine": self.state()}) }

    fn open(&self, path: &Path, v: &Value, status: Status) -> Result<Value, String> {
        let options = input_options(v);
        let known = self.photo.read().unwrap().as_ref().map(|p| p.input.clone()).filter(|i| i.path == path && i.options == options);
        let input = match known {
            Some(i) => i,
            None => {
                self.purge();
                let t = Instant::now();
                status("input", "Reading the file");
                let s = cf_raw::load(path, &cf_raw::Options { denoiser: options.0.then_some(&*self.net), lens: options.1 }).map_err(|e| format!("{} could not be read as a photo ({e})", path.file_name().unwrap_or_default().to_string_lossy()))?;
                let n = |k: &str| s.report["capture"][k].as_f64().filter(|v| *v > 0.0);
                let ev100 = n("fnumber").zip(n("exposure_s")).zip(n("iso")).and_then(|((f, t), iso)| cf_cine::ev100(f, t, iso));
                Arc::new(Input { path: path.into(), scene: s.img, report: s.report, ev100, options, seconds: r1(t.elapsed().as_secs_f64()) })
            }
        };
        self.solve(input, v, status)
    }

    fn physics(&self, v: &Value, status: Status) -> Result<Value, String> {
        let path = self.photo.read().unwrap().as_ref().map(|p| p.input.path.clone()).ok_or("no photo open in CineForge")?;
        self.open(&path, v, status)
    }

    fn export(&self, v: &Value, dir: &Path, status: Status) -> Result<Value, String> { self.render(v, dir, status) }

    fn exported(&self) -> Value {
        json!({"cine": self.state(), "seconds": self.photo.read().unwrap().as_ref().map(Photo::seconds)})
    }

    fn image(&self, name: &str, q: &Query) -> Option<Result<Vec<u8>, String>> {
        let id = usize::try_from(number(q, "id")).ok()?;
        let (made, tiles) = self.photo.read().unwrap().as_ref().map(|p| (p.made.clone(), p.tiles.clone()))?;
        let px = made.tiles.get(id).filter(|_| name == "cine/look.jpg")?;
        let g = Grade::read(&q.adjust());
        if g.is_off() { return Some(Ok(tiles[id].clone())) }
        let mut x = Img { h: made.h, w: made.w, c: 3, d: px.iter().map(|v| *v as f32 / 255.0).collect() };
        g.apply(&mut x);
        Some(cf_out::srgb_jpeg(&cf_cine::to8(&x), x.h, x.w, 90))
    }

    fn is_open(&self) -> bool { self.photo.read().unwrap().is_some() }

    fn purge(&self) { *self.photo.write().unwrap() = None }
}
