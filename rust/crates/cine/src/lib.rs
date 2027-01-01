//! CineForge: reads a photo's scene, offers about five cinematic looks with the recommended one first, and renders the chosen one.
//! The engine is the CineForge engine of ColorForge 2.0. Models measure the scene; fixed operators make every pixel.
mod adjust;
mod color;
mod critic;
mod film;
mod grade;
mod look;
mod plan;
mod stats;
pub mod vision;
mod recipe;

use cf_core::fast::Fast;
pub use adjust::{Adjust, Know, CONTROLS, FILTERS};
use cf_core::Img;
pub use grade::{headroom, to8, Out, Params};
pub use look::Spec;
pub use recipe::{Recipe, Sketch};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;
pub use stats::{proxy, Stats};

/// Share of the way to film in tone and colourfulness; films are keyed for a dark room, so never all of it.
const DEEP: f64 = 0.8;
const LIGHT: f64 = 0.4;
/// Long side of a preview.
pub const SIDE: f64 = 1100.0;

pub struct Engine {
    lib: film::Library,
    models: film::Models,
    pub depth: Option<vision::Depth>,
    pub embed: Option<vision::Embed>,
}

pub const VISION: [&str; 2] = ["vision/depth.cfb", "vision/embed.cfb"];

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub strength: f64,
    /// None: chosen from the scene
    pub tonal: Option<&'static str>,
    pub films: usize,
    /// the engine's new colour operators
    pub fresh: bool,
    /// every idea, alike or not
    pub all: bool,
}

impl Options {
    pub fn read(v: &Value) -> Options {
        Options { strength: v["strength"].as_f64().unwrap_or(1.0).clamp(0.0, 1.0), tonal: v["tonal"].as_str().and_then(look::tonal).map(|t| t.name), films: v["n_film"].as_f64().unwrap_or(2.0).clamp(0.0, 3.0) as usize, fresh: v["fresh"].as_bool().unwrap_or(false), all: v["all"].as_bool().unwrap_or(false) }
    }

    pub fn show(&self) -> Value {
        json!({"strength": self.strength, "tonal": self.tonal.unwrap_or("auto"), "n_film": self.films, "fresh": self.fresh, "all": self.all})
    }
}

/// One solved look: everything a full-size render needs.
#[derive(Clone)]
pub struct Look {
    pub id: usize,
    pub label: String,
    pub note: String,
    pub depth: bool,
    pub spec: Spec,
    pub params: Params,
}

#[derive(Clone)]
pub struct Preview {
    pub h: usize,
    pub w: usize,
    /// 8-bit sRGB: the photo without a look first, then look 1, 2, ...
    pub tiles: Vec<Vec<u8>>,
    pub looks: Vec<Look>,
    pub know: Know,
    strength: f64,
    /// the photo and its depth map at this size
    photo: Img,
    near: Option<(Img, f64)>,
    full: Option<Img>,
}

/// Scene light from the exposure, EV at ISO 100.
pub fn ev100(fnumber: f64, seconds: f64, iso: f64) -> Option<f64> {
    Some((fnumber * fnumber / seconds).qlog2() - (iso / 100.0).qlog2()).filter(|v| v.is_finite())
}

/// What a look did to a photo, from two 8-bit pictures; also the share of pixels with a channel at its end, and of flat strong colour.
pub fn check(neutral: &[u8], graded: &[u8], h: usize, w: usize) -> Value {
    let [a, b] = [neutral, graded].map(|t| Img { h, w, c: 3, d: t.iter().map(|v| *v as f32 / 255.0).collect() });
    let edge = |x: &Img| x.d.chunks_exact(3).filter(|p| { let (lo, hi) = (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2])); hi - lo > 0.15 && (lo <= 0.0 || hi >= 1.0) }).count() as f64 / (h * w) as f64;
    let mut v = json!(stats::Check::of(&a, &b));
    (v["edge_before"], v["edge"]) = (json!(edge(&a)), json!(edge(&b)));
    v
}

impl Engine {
    /// dir: the cineforge data folder. The two vision models may be absent; the engine then works without what they measure.
    pub fn load(dir: &Path) -> Result<Engine, String> {
        let [d, e] = VISION.map(|f| dir.join(f));
        let (depth, embed) = rayon::join(|| d.exists().then(|| vision::Depth::load(&d)).transpose(), || e.exists().then(|| vision::Embed::load(&e)).transpose());
        Ok(Engine { lib: film::Library::load(dir)?, models: film::Models::load(dir)?, depth: depth?, embed: embed? })
    }

    pub fn preview(&self, scene: &Img, ev100: Option<f64>, o: &Options) -> Preview {
        let im = proxy(scene, SIDE);
        let small = proxy(&im, 384.0);
        let s = Stats::of(&small);
        let k = o.strength;
        let base = grade::render(&im, &Params::neutral(&small), None);
        let (near, seen) = rayon::join(|| self.depth.as_ref().map(|d| d.nearness(&base)), || self.embed.as_ref().filter(|_| k > 0.0 || o.films > 0).map(|e| e.run(&critic::eight(&base))));
        let seen = seen.as_deref();

        let (tonal, palette) = look::recommend(&s, ev100, o.tonal);
        let plain = Spec { fresh: o.fresh, ..look::compose(tonal, &palette) };
        let mut deep = Spec { cine: DEEP, ..plain.clone() };
        let tag = if k > 0.0 { self.models.refine(&mut deep, tonal, seen).map_or(String::new(), |m| format!(" [ML prior: {m}]")) } else { String::new() };
        let name = format!("{} + {}", tonal.name, palette.name);
        let mut c: Vec<(String, String, bool, Spec)> = vec![];
        if near.is_some() { c.push((format!("cinema deep + depth: {name}"), format!("recommended: cinema-deep tone and colour with background lowered, cooled and quietened behind the subject{tag}"), true, deep.clone())) }
        c.push((format!("cinema deep: {name}"), format!("the photo's own colours; tone and colourfulness 80% of the way to film{tag}"), false, deep));
        c.push((format!("cinema: {name}"), "lighter: tone and colourfulness 40% of the way to film".into(), false, Spec { cine: LIGHT, ..plain }));
        for l in self.lib.pick(tonal.name, seen, o.films) {
            c.push((format!("film colour {}: {}", l.id, l.name), format!("cinema-deep tone + colour seen in {} films", l.films), false, Spec { fresh: o.fresh, ..film::spec(tonal, l, DEEP) }));
        }

        let full = near.as_ref().map(|(n, _)| grade::full_map(n, &im));
        let mut done: Vec<(Look, Vec<u8>)> = c.into_par_iter().enumerate().map(|(i, (label, mut note, depth, mut spec))| {
            let near = near.as_ref().filter(|_| depth).map(|(n, r)| (n, *r));
            let params = if i == 0 && k > 0.0 {
                let (y, p, recipe, lead) = critic::select(&critic::Scene { proxy: &small, stats: &s, near, seen }, &spec, k, &self.models, Some(&self.lib), self.embed.as_ref());
                note += &format!(" [CineCritic: {recipe}, d={lead:+.2}]");
                spec = y;
                p
            } else {
                let mut p = plan::solve(&small, &s, &spec, k, 3);
                if let Some((n, r)) = near { plan::Depth::plan(&small, n, r, k, o.fresh).put(&mut p, 1.0) }
                p
            };
            let tile = to8(&grade::render(&im, &params, full.as_ref().filter(|_| depth)));
            (Look { id: i + 1, label, note, depth, spec, params }, tile)
        }).collect();
        if o.fresh && k > 0.0 { done = self.choices(done, &im, &critic::Scene { proxy: &small, stats: &s, near: near.as_ref().map(|(n, r)| (n, *r)), seen }, tonal, k, full.as_ref(), o.all) }
        let (looks, mut tiles): (Vec<_>, Vec<_>) = done.into_iter().unzip();
        tiles.insert(0, to8(&base));
        let know = Know { peak: grade::scene_white(&small), depth: near.as_ref().map(|(n, r)| plan::Depth::plan(&small, n, *r, 1.0, o.fresh)).unwrap_or_default(), lights: adjust::Lights::of(&im) };
        Preview { h: im.h, w: im.w, tiles, looks, know, strength: k, photo: im, near, full }
    }

    /// One recipe solved for a new photo, for a render at full size.
    pub fn cook(&self, scene: &Img, kept: &Recipe, strength: f64) -> (Look, Know) {
        let im = proxy(scene, SIDE);
        let small = proxy(&im, 384.0);
        let peak = grade::scene_white(&small);
        let near = self.depth.as_ref().map(|d| d.nearness(&grade::render(&im, &Params::neutral(&small), None)));
        let params = kept.cook(&critic::Scene { proxy: &small, stats: &Stats::of(&small), near: near.as_ref().map(|(n, r)| (n, *r)), seen: None }, strength);
        let depth = near.as_ref().map(|(n, r)| plan::Depth::plan(&small, n, *r, 1.0, kept.spec.fresh)).unwrap_or_default();
        (Look { id: 0, label: kept.name.clone(), note: String::new(), depth: !params.no_depth(), spec: kept.spec.clone(), params }, Know { peak, depth, lights: adjust::Lights::of(&im) })
    }

    /// The recommended look, its gentle version, really different looks, the film colours, and black and white last.
    fn choices(&self, done: Vec<(Look, Vec<u8>)>, im: &Img, c: &critic::Scene, t: &look::Tonal, strength: f64, full: Option<&Img>, all: bool) -> Vec<(Look, Vec<u8>)> {
        let gentle = done[1..].iter().position(|l| l.0.spec.cine == LIGHT).map(|i| i + 1);
        let films: Vec<usize> = (1..done.len()).filter(|&i| done[i].0.label.starts_with("film colour")).collect();
        let shown: Vec<&Params> = std::iter::once(0).chain(gentle).chain(films.iter().copied()).map(|i| &done[i].0.params).collect();
        let mut more: Vec<(Look, Vec<u8>)> = critic::others(c, t, strength, &self.models, &shown, all).into_par_iter().map(|(label, note, spec, params)| {
            let depth = full.is_some();
            let tile = to8(&grade::render(im, &params, full));
            (Look { id: 0, label, note, depth, spec, params }, tile)
        }).collect();
        let mono = more.iter().position(|l| l.0.params.mono.is_some()).map(|i| more.remove(i));
        let (mut out, mut films_out) = (vec![], vec![]);
        for (i, mut l) in done.into_iter().enumerate() {
            if i == 0 { l.0.label = "Recommended".into(); l.0.note = look::reason(c.stats, t, &l.0.spec, l.0.depth); out.push(l) }
            else if Some(i) == gentle { l.0.label = "Gentle".into(); l.0.note = "the photo's own colours, lighter and closer to what the camera saw".into(); out.push(l) }
            else if films.contains(&i) { films_out.push(l) }
        }
        out.extend(more);
        out.extend(films_out);
        out.extend(mono);
        out.iter_mut().enumerate().for_each(|(i, l)| l.0.id = i + 1);
        out
    }

    /// The look at the photo's full size, display-coded sRGB 0..1.
    pub fn finish(&self, scene: &Img, l: &Look) -> Img { self.develop(scene, l, &Know::default(), &Adjust::default(), Out::Srgb) }

    /// The same with the user's controls, for any kind of file.
    pub fn develop(&self, scene: &Img, l: &Look, k: &Know, a: &Adjust, out: Out) -> Img {
        let p = a.params(&l.params, k);
        let near = self.depth.as_ref().filter(|_| !p.no_depth()).map(|d| {
            let base = grade::render(&proxy(scene, SIDE), &Params::neutral(&proxy(scene, 384.0)), None);
            grade::full_map(&d.nearness(&base).0, scene)
        });
        develop(scene, &p, near.as_ref(), k, a, out)
    }
}

fn develop(x: &Img, p: &Params, near: Option<&Img>, k: &Know, a: &Adjust, out: Out) -> Img {
    if a.is_off() {
        let mut o = grade::linear(x, p, near);
        grade::show(&mut o, &p.display, out);
        return o;
    }
    let mut lit = x.clone();
    a.relight(&mut lit, k);
    let mut o = grade::linear(&lit, p, near);
    a.light(&mut o, true);
    grade::show(&mut o, &p.display, out);
    o
}

impl Preview {
    /// A look with the user's controls, 8-bit, at this size. Look 0 is the photo without a look.
    pub fn tile(&self, id: usize, a: &Adjust) -> Option<Vec<u8>> {
        if a.is_off() { return self.tiles.get(id).cloned() }
        let plain = Params { display: grade::Display { peak_in: self.know.peak, ..Default::default() }, ..Default::default() };
        let p = a.params(if id == 0 { &plain } else { &self.looks.iter().find(|l| l.id == id)?.params }, &self.know);
        Some(to8(&develop(&self.photo, &p, self.full.as_ref().filter(|_| !p.no_depth()), &self.know, a, Out::Srgb)))
    }

    /// A kept look, or one measured in a picture, added as the last look. Returns its number.
    pub fn add(&mut self, r: &Recipe, note: &str) -> usize {
        let small = proxy(&self.photo, 384.0);
        let params = r.cook(&critic::Scene { proxy: &small, stats: &Stats::of(&small), near: self.near.as_ref().map(|(n, r)| (n, *r)), seen: None }, self.strength);
        let depth = !params.no_depth();
        self.tiles.push(to8(&grade::render(&self.photo, &params, self.full.as_ref().filter(|_| depth))));
        let id = self.looks.len() + 1;
        self.looks.push(Look { id, label: r.name.clone(), note: note.into(), depth, spec: r.spec.clone(), params });
        id
    }

    /// A look of this photo as a recipe for other photos.
    pub fn recipe(&self, id: usize, name: &str, a: &Adjust) -> Option<Recipe> {
        let l = self.looks.iter().find(|l| l.id == id)?;
        let mine = self.know.depth.ev * self.strength;
        Some(Recipe { name: name.into(), spec: l.spec.clone(), depth: if !l.depth { 0.0 } else if mine > 1e-3 { (l.params.depth_ev / mine).clamp(0.0, 1.5) } else { 1.0 }, mono: l.params.mono, grade: Value::Object(a.show()) })
    }

    /// The look as a colour table for other editors, from this app's plain sRGB picture to the graded one. A table knows only a
    /// pixel's colour: what follows regions, depth or the two lights is left out.
    pub fn cube(&self, l: &Look, a: &Adjust) -> String {
        const N: usize = 33;
        let (plain, back) = (grade::Display { peak_in: self.know.peak, ..Default::default() }, cf_core::color::inv(&color::K.srgb));
        let c = grade::Curve2::new(&plain);
        // the scene light that the plain picture shows as this colour
        let scene = |v: [f64; 3]| {
            let v = cf_core::color::apply(&back, v.map(color::eotf));
            let t = color::luma(v).clamp(1e-9, 1.0);
            let (mut lo, mut hi) = (1e-7f64, plain.peak_in);
            for _ in 0..50 { let m = (lo * hi).sqrt(); if c.at(m) < t { lo = m } else { hi = m } }
            let [l, a, b] = color::to_lab(v);
            let k = 1.0 / (1.0 - color::smooth(t, plain.white_desat_start, 1.0)).max(0.35);
            color::from_lab([l, a * k, b * k]).map(|v| (v * (lo * hi).sqrt() / t) as f32)
        };
        let at = |i: usize| i as f64 / (N - 1) as f64;
        let mut x = Img { h: N * N, w: N, c: 3, d: (0..N * N * N).flat_map(|i| scene([at(i % N), at(i / N % N), at(i / N / N)])).collect() };
        let p = Params { local_tone: 0.0, local_contrast: 1.0, ..a.params(&l.params, &self.know) };
        x = grade::linear(&x, &p, None);
        a.light(&mut x, false);
        grade::display(&mut x, &p.display);
        let rows: String = x.d.chunks_exact(3).map(|p| format!("{:.6} {:.6} {:.6}\n", p[0], p[1], p[2])).collect();
        format!("# {} by ColorForge CineForge. For sRGB pictures.\nTITLE \"{}\"\nLUT_3D_SIZE {N}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n{rows}", l.label, l.label.replace('"', "'"))
    }
}
