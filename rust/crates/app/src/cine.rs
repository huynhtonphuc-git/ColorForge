//! CineForge behind the page: a photo is opened, its looks are solved, and only the chosen one is rendered at full size.
use crate::server::{number, Engine, Query, Status};
use cf_cine::{Adjust, Know, Look, Options, Out, Preview, Recipe, Sketch, CONTROLS, FILTERS, VISION};
use cf_core::Img;
use cf_raw::denoise::Net;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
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
    /// the looks of the user's own list: kept in the file or not, and their controls
    own: BTreeMap<usize, (bool, Value)>,
}

pub struct Cine {
    engine: cf_cine::Engine,
    net: Arc<Net>,
    photo: RwLock<Option<Photo>>,
    /// the user's looks, offered for every photo; true: kept for the next time
    mine: RwLock<Vec<(Recipe, bool)>>,
    file: PathBuf,
}

/// File type, extension, name, detail.
const FORMATS: [(&str, &str, &str, &str); 7] = [("jpeg", "jpg", "JPEG", "8-bit sRGB, universal"), ("hdr", "jpg", "HDR JPEG", "Display P3 with a gain map: lights glow on HDR screens, an ordinary picture elsewhere"), ("png", "png", "PNG", "16-bit sRGB, lossless"),
    ("tiff", "tif", "TIFF", "16-bit sRGB, for printing or archiving"), ("tiff_p3", "tif", "TIFF, wide colour", "16-bit Display P3, for editing and wide screens"), ("jxl", "jxl", "JPEG XL", "16-bit Display P3, lossless and smaller"),
    ("cube", "cube", "Colour table (.cube)", "the look for other editors, on sRGB pictures; without depth and regions")];
const TONAL: [(&str, &str); 6] = [("auto", "Auto"), ("day_hard", "Hard daylight"), ("day_soft", "Soft daylight"), ("atmosphere", "Atmosphere"), ("dusk", "Dusk"), ("night", "Night")];

fn r1(v: f64) -> f64 { (v * 10.0).round() / 10.0 }

fn input_options(v: &Value) -> (bool, bool) { (v["denoise"].as_str().unwrap_or("auto") == "auto", v["lens"].as_bool().unwrap_or(true)) }

/// The new looks are offered unless the first ones are asked for.
fn options(v: &Value) -> Options { Options { fresh: v["fresh"].as_bool().unwrap_or(true), ..Options::read(v) } }

fn show(o: &Options, (denoise, lens): (bool, bool)) -> Value {
    let mut v = o.show();
    v["denoise"] = json!(if denoise { "auto" } else { "off" });
    v["lens"] = json!(lens);
    v
}

impl Cine {
    pub fn new(data: &Path, net: Arc<Net>) -> Result<Cine, String> {
        let dir = std::env::var_os("COLORFORGE_OUTPUT").map(PathBuf::from).or_else(|| dirs::data_local_dir().map(|d| d.join("ColorForge"))).unwrap_or_default();
        let file = dir.join("cineforge_looks.json");
        let mine: Vec<Recipe> = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        Ok(Cine { engine: cf_cine::Engine::load(&data.join("cineforge"))?, net, photo: Default::default(), mine: RwLock::new(mine.into_iter().map(|r| (r, true)).collect()), file })
    }

    /// The parts of the engine with what is lost without them, the lists of the page, and the open photo's looks.
    fn state(&self) -> Value {
        let part = |id: &str, name: &str, role: &str, ok: bool, file: &str, missing: &str| json!({"id": id, "name": name, "role": role, "ok": ok, "file": format!("data/cineforge/{file}"), "missing": missing});
        json!({
            "models": [part("depth", "Depth Anything V2 Small", "near / far map for the depth look", self.engine.depth.is_some(), VISION[0], "no cinema deep + depth look"),
                part("embed", "SigLIP 2 base", "matches film colours to the scene", self.engine.embed.is_some(), VISION[1], "film colours are ranked by popularity, not by this scene"),
                part("looks", "Film look library", "16 film colour looks, numbers only", true, "looks.json", "no film colour looks")],
            "controls": CONTROLS.map(|(group, id, name, min, max, step, what)| json!({"group": group, "id": id, "name": name, "min": min, "max": max, "step": step, "what": what})), "filters": FILTERS.map(|(id, name, _)| json!({"id": id, "name": name})),
            "tonal": TONAL.map(|(id, name)| json!({"id": id, "name": name})), "formats": FORMATS.map(|(id, ext, name, detail)| json!({"id": id, "ext": format!(".{ext}"), "bits": match id { "jpeg" | "hdr" => 8, "cube" => 0, _ => 16 }, "name": name, "detail": detail})),
            "defaults": Self::defaults(), "photo": self.photo.read().unwrap().as_ref().map(Photo::info)
        })
    }

    fn defaults() -> Value { show(&options(&Value::Null), (true, true)) }

    fn solve(&self, input: Arc<Input>, v: &Value, status: Status) -> Result<Value, String> {
        status("looks", "Measuring the photo and solving the looks");
        let (t, options) = (Instant::now(), options(v));
        let made = self.engine.preview(&input.scene, input.ev100, &options);
        let tiles = made.tiles.iter().map(|t| cf_out::srgb_jpeg(t, made.h, made.w, 90)).collect::<Result<Vec<_>, _>>()?;
        let (r, s) = (&input.report, &input.scene);
        let c = &r["capture"];
        let mut out = json!({"physics": show(&options, input.options), "plan": cf_raw::plan(r),
            "capture": {"make": r["make"], "model": r["model"], "width": s.w, "height": s.h, "input_width": s.w, "input_height": s.h, "film_resolution": null, "iso": c["iso"], "exposure_s": c["exposure_s"], "fnumber": c["fnumber"], "focal_mm": c["focal_mm"],
                "white_k": r["colour"]["cct_K"], "source_class": r["source_class"], "wb_source": r["colour"]["wb_source"], "note": r["note"], "clipped_pct": r["stats"]["clipped_pixels_pct"]}});
        let mut p = Photo { input, options, made: Arc::new(made), tiles: Arc::new(tiles), looks_s: 0.0, render_s: None, renders: Map::new(), own: Default::default() };
        for (r, kept) in self.mine.read().unwrap().iter() { p.add(r, *kept)?; }
        p.looks_s = r1(t.elapsed().as_secs_f64());
        out["seconds"] = p.seconds();
        *self.photo.write().unwrap() = Some(p);
        out["cine"] = self.state();
        Ok(out)
    }

    /// The user's list of looks: one measured in a picture, one kept from this photo, or one taken away.
    fn own(&self, v: &Value) -> Result<Value, String> {
        let mut photo = self.photo.write().unwrap();
        let p = photo.as_mut().ok_or("no photo open in CineForge")?;
        let name = v["name"].as_str().unwrap_or("").trim().chars().take(60).collect::<String>();
        let mut mine = self.mine.write().unwrap();
        let name = if name.is_empty() { format!("My look {}", mine.len() + 1) } else { name };
        match v["do"].as_str().unwrap_or("") {
            "picture" => {
                let s = Sketch::read(&v["picture"]).ok_or("This picture could not be read")?;
                let r = Recipe::like(&s, &name);
                mine.retain(|m| m.0.name != name || m.1);
                p.add(&r, false)?;
                mine.push((r, false));
            }
            "keep" => {
                let r = p.made.recipe(v["look"].as_u64().unwrap_or(0) as usize, &name, &Adjust::read(&v["grade"])).ok_or("There is no such look")?;
                mine.retain(|m| m.0.name != name);
                p.add(&r, true)?;
                mine.push((r, true));
            }
            "forget" => {
                mine.retain(|m| m.0.name != name);
                // the tiles stay until the looks are solved again; only the mark goes
                let gone: Vec<usize> = p.made.looks.iter().filter(|l| l.label == name).map(|l| l.id).collect();
                p.own.retain(|id, _| !gone.contains(id));
            }
            o => return Err(format!("unknown step {o}")),
        }
        let kept: Vec<&Recipe> = mine.iter().filter(|m| m.1).map(|m| &m.0).collect();
        if let Some(d) = self.file.parent() { std::fs::create_dir_all(d).ok(); }
        cf_core::save(&self.file, &serde_json::to_vec_pretty(&kept).unwrap()).map_err(|e| format!("The list of looks could not be written: {e}"))?;
        let last = p.made.looks.len();
        drop((photo, mine));
        let mut s = self.state();
        if v["do"] != "forget" { s["photo"]["newest"] = json!(last) }
        Ok(json!({"cine": s}))
    }

    /// One photo through one look into one file.
    fn write(&self, i: &Input, look: &Look, k: &Know, a: &Adjust, format: &str, table: Option<&Preview>, dir: &Path, status: Status) -> Result<Value, String> {
        let t = Instant::now();
        let (format, ext, ..) = FORMATS.into_iter().find(|f| f.0 == format).unwrap_or(FORMATS[0]);
        let make = |o| self.engine.develop(&i.scene, look, k, a, o);
        let writing = || status("render", "Writing the file");
        let b = match format {
            "png" => { let x = make(Out::Srgb); writing(); cf_out::srgb_png(&x)? }
            "tiff" => { let x = make(Out::Srgb); writing(); cf_out::srgb_tiff(&x) }
            "tiff_p3" => { let x = make(Out::P3); writing(); cf_out::tiff(&x) }
            "jxl" => { let x = make(Out::P3); writing(); cf_out::jxl(&x)? }
            "hdr" => { let (x, y) = (make(Out::P3), make(Out::Hdr)); writing(); cf_out::hdr_jpeg(&x, &y, 95)? }
            "cube" => table.ok_or("A colour table is made from the open photo")?.cube(look, a).into_bytes(),
            _ => { let x = make(Out::Srgb); writing(); cf_out::srgb_jpeg(&cf_cine::to8(&x), x.h, x.w, 95)? }
        };
        std::fs::create_dir_all(dir).map_err(|e| format!("{} could not be made: {e}", dir.display()))?;
        // an earlier render of the same look, perhaps with another grade, is kept
        let stem = format!("{}__cine{}{}", i.path.file_stem().unwrap_or_default().to_string_lossy(), look.id, if format == "hdr" { "_hdr" } else { "" });
        let file = (1..).map(|n| if n == 1 { format!("{stem}.{ext}") } else { format!("{stem}_{n}.{ext}") }).find(|f| !dir.join(f).exists()).unwrap();
        let path = dir.join(&file);
        cf_core::save(&path, &b).map_err(|e| format!("{file} could not be written: {e}"))?;
        let moved: Map<String, Value> = a.show().into_iter().map(|(k, v)| (k, v.as_f64().map_or(v, |v| json!(if v.abs() < 10.0 { v } else { r1(v) })))).collect();
        let shape = if format == "cube" { Value::Null } else { json!([i.scene.h, i.scene.w, 3]) };
        Ok(json!({"file": file, "path": path.to_string_lossy(), "bytes": b.len(), "shape": shape, "seconds": r1(t.elapsed().as_secs_f64()), "format": format, "look": look.label, "look_id": look.id, "grade": moved}))
    }

    fn render(&self, v: &Value, dir: &Path, status: Status) -> Result<Value, String> {
        let (input, made) = self.photo.read().unwrap().as_ref().map(|p| (p.input.clone(), p.made.clone())).ok_or("no photo open in CineForge")?;
        let id = v["look"].as_u64().unwrap_or(0) as usize;
        let look = made.looks.iter().find(|l| l.id == id).ok_or_else(|| format!("There is no look {id}"))?;
        let (a, format) = (Adjust::read(&v["grade"]), v["format"].as_str().unwrap_or("jpeg"));
        let others: Vec<PathBuf> = v["paths"].as_array().map(|p| p.iter().filter_map(|p| p.as_str()).map(PathBuf::from).filter(|p| *p != input.path).collect()).unwrap_or_default();
        if others.is_empty() || v["paths"].as_array().is_some_and(|p| p.iter().any(|p| p.as_str().is_some_and(|p| Path::new(p) == input.path))) {
            status("render", &format!("Rendering look {id} at full size{}", if look.depth { ", with a new depth map" } else { "" }));
            let mut r = self.write(&input, look, &made.know, &a, format, Some(&made), dir, status)?;
            if !others.is_empty() { r["set"] = json!(true) }
            if let Some(p) = self.photo.write().unwrap().as_mut() {
                p.render_s = r["seconds"].as_f64();
                p.renders.insert(id.to_string(), r.clone());
            }
            if others.is_empty() { return Ok(r) }
            return self.set(&others, vec![r], &made, id, &a, format, input.options, dir, status);
        }
        self.set(&others, vec![], &made, id, &a, format, input.options, dir, status)
    }

    /// The same look for more photos, each solved on its own light. A photo that fails does not stop the others.
    #[allow(clippy::too_many_arguments)]
    fn set(&self, paths: &[PathBuf], mut done: Vec<Value>, made: &Preview, id: usize, a: &Adjust, format: &str, options: (bool, bool), dir: &Path, status: Status) -> Result<Value, String> {
        if format == "cube" { return Err("A colour table holds for one photo; choose a picture format for a set".into()) }
        let recipe = made.recipe(id, &made.looks[id - 1].label, a).ok_or("There is no such look")?;
        let strength = self.photo.read().unwrap().as_ref().map_or(1.0, |p| p.options.strength);
        for (n, path) in paths.iter().enumerate() {
            let say = |_: &str, m: &str| status("render", &format!("Photo {} of {}: {m}", n + 1, paths.len()));
            let one = || -> Result<Value, String> {
                if !crate::files::is_raw(path) { return Err(cf_raw::RAW_ONLY.into()) }
                let i = self.read(path, options, &say)?;
                say("", "Solving the look");
                let (mut look, know) = self.engine.cook(&i.scene, &recipe, strength);
                look.id = id;
                say("", "Rendering at full size");
                self.write(&i, &look, &know, a, format, None, dir, &say)
            };
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let mut r = one().unwrap_or_else(|e| json!({"error": if e.contains(&*name) { e } else { format!("{name}: {e}") }}));
            r["set"] = json!(true);
            done.push(r);
        }
        Ok(Value::Array(done))
    }

    fn read(&self, path: &Path, options: (bool, bool), status: Status) -> Result<Input, String> {
        let t = Instant::now();
        status("input", "Reading the file");
        let s = cf_raw::load(path, &cf_raw::Options { denoiser: options.0.then_some(&*self.net), lens: options.1 }).map_err(|e| format!("{} could not be read as a photo ({e})", path.file_name().unwrap_or_default().to_string_lossy()))?;
        let n = |k: &str| s.report["capture"][k].as_f64().filter(|v| *v > 0.0);
        let ev100 = n("fnumber").zip(n("exposure_s")).zip(n("iso")).and_then(|((f, t), iso)| cf_cine::ev100(f, t, iso));
        Ok(Input { path: path.into(), scene: s.img, report: s.report, ev100, options, seconds: r1(t.elapsed().as_secs_f64()) })
    }
}

impl Photo {
    /// A look of the user's list, its tile with the controls it was kept with.
    fn add(&mut self, r: &Recipe, kept: bool) -> Result<(), String> {
        let made = Arc::make_mut(&mut self.made);
        let id = made.add(r, if kept { "one of your looks, solved for this photo" } else { "tone and colours measured in your picture, solved for this photo" });
        let t = made.tile(id, &Adjust::read(&r.grade)).unwrap();
        Arc::make_mut(&mut self.tiles).push(cf_out::srgb_jpeg(&t, made.h, made.w, 90)?);
        self.own.insert(id, (kept, r.grade.clone()));
        Ok(())
    }

    fn seconds(&self) -> Value {
        let mut s = json!({"input": self.input.seconds, "looks": self.looks_s});
        if let Some(r) = self.render_s { s["render"] = json!(r) }
        s
    }

    fn info(&self) -> Value {
        let (i, r) = (&self.input, &self.input.report);
        let c = &r["capture"];
        json!({"looks": self.made.looks.iter().enumerate().map(|(k, l)| {
            let o = self.own.get(&l.id);
            json!({"id": l.id, "label": l.label, "note": l.note, "depth": l.depth, "recommended": k == 0, "mono": l.params.mono.is_some(), "own": o.map(|o| if o.0 { "kept" } else { "picture" }), "grade": o.map(|o| &o.1)})
        }).collect::<Vec<_>>(), "ev100": i.ev100.map(r1), "two_lights": self.made.know.lights.is_some(), "depth": self.made.looks.iter().any(|l| l.depth), "options": show(&self.options, i.options),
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
                Arc::new(self.read(path, options, status)?)
            }
        };
        self.solve(input, v, status)
    }

    fn physics(&self, v: &Value, status: Status) -> Result<Value, String> {
        if v["do"].is_string() { status("looks", "Solving the look for this photo"); return self.own(v) }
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
        if name != "cine/look.jpg" { return None }
        // a tile as it was made, or the look with the page's controls
        let g = Adjust::read(&q.adjust());
        if g.is_off() && q.get("live").is_none() { return Some(Ok(tiles.get(id)?.clone())) }
        Some(cf_out::srgb_jpeg(&made.tile(id, &g)?, made.h, made.w, 90))
    }

    fn is_open(&self) -> bool { self.photo.read().unwrap().is_some() }

    fn purge(&self) { *self.photo.write().unwrap() = None }
}
