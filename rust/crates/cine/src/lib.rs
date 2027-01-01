//! CineForge: reads a photo's scene, offers about five cinematic looks with the recommended one first, and renders the chosen one.
//! The engine is the CineForge engine of ColorForge 2.0. Models measure the scene; fixed operators make every pixel.
mod color;
mod critic;
mod film;
mod grade;
mod look;
mod plan;
mod stats;
pub mod vision;

use cf_core::fast::Fast;
use cf_core::{wheels::Wheels, Img};
pub use grade::{to8, Params};
pub use look::Spec;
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
}

impl Options {
    pub fn read(v: &Value) -> Options {
        Options { strength: v["strength"].as_f64().unwrap_or(1.0).clamp(0.0, 1.0), tonal: v["tonal"].as_str().and_then(look::tonal).map(|t| t.name), films: v["n_film"].as_f64().unwrap_or(2.0).clamp(0.0, 3.0) as usize, fresh: v["fresh"].as_bool().unwrap_or(false) }
    }

    pub fn show(&self) -> Value {
        json!({"strength": self.strength, "tonal": self.tonal.unwrap_or("auto"), "n_film": self.films})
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

pub struct Preview {
    pub h: usize,
    pub w: usize,
    /// 8-bit sRGB: the photo without a look first, then look 1, 2, ...
    pub tiles: Vec<Vec<u8>>,
    pub looks: Vec<Look>,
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
                if let Some((n, r)) = near { plan::Depth::plan(&small, n, r, k).put(&mut p, 1.0) }
                p
            };
            let tile = to8(&grade::render(&im, &params, full.as_ref().filter(|_| depth)));
            (Look { id: i + 1, label, note, depth, spec, params }, tile)
        }).collect();
        if o.fresh && k > 0.0 { done = self.choices(done, &im, &critic::Scene { proxy: &small, stats: &s, near: near.as_ref().map(|(n, r)| (n, *r)), seen }, tonal, k, full.as_ref()) }
        let (looks, mut tiles): (Vec<_>, Vec<_>) = done.into_iter().unzip();
        tiles.insert(0, to8(&base));
        Preview { h: im.h, w: im.w, tiles, looks }
    }

    /// The recommended look, its gentle version, really different looks, the film colours, and black and white last.
    fn choices(&self, done: Vec<(Look, Vec<u8>)>, im: &Img, c: &critic::Scene, t: &look::Tonal, strength: f64, full: Option<&Img>) -> Vec<(Look, Vec<u8>)> {
        let gentle = done[1..].iter().position(|l| l.0.spec.cine == LIGHT).map(|i| i + 1);
        let films: Vec<usize> = (1..done.len()).filter(|&i| done[i].0.label.starts_with("film colour")).collect();
        let shown: Vec<&Params> = std::iter::once(0).chain(gentle).chain(films.iter().copied()).map(|i| &done[i].0.params).collect();
        let mut more: Vec<(Look, Vec<u8>)> = critic::others(c, t, strength, &self.models, &shown).into_par_iter().map(|(label, note, spec, params)| {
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
    pub fn finish(&self, scene: &Img, l: &Look) -> Img {
        let near = self.depth.as_ref().filter(|_| l.depth).map(|d| {
            let base = grade::render(&proxy(scene, SIDE), &Params::neutral(&proxy(scene, 384.0)), None);
            grade::full_map(&d.nearness(&base).0, scene)
        });
        grade::render(scene, &l.params, near.as_ref())
    }
}

/// The user's own grade on a look: exposure in stops, the rest -100..100, and three colour wheels.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Grade {
    v: [f64; 8],
    wheels: Wheels,
}

const SLIDERS: [&str; 8] = ["exposure", "temp", "tint", "contrast", "highlights", "midtones", "shadows", "saturation"];
const WHEELS: [[&str; 2]; 3] = [["hl_hue", "hl_amt"], ["mid_hue", "mid_amt"], ["sh_hue", "sh_amt"]];
/// Centre and width in stops about grey (`assumption`, by eye): highlights, midtones, shadows.
const ZONES: [(f32, f32); 3] = [(2.0, 1.2), (0.0, 1.2), (-3.0, 1.5)];

impl Grade {
    pub fn read(v: &Value) -> Grade {
        let n = |k: &str, hi: f64| v[k].as_f64().filter(|v| v.is_finite()).unwrap_or(0.0).clamp(-100.0, hi);
        Grade { v: SLIDERS.map(|k| n(k, 100.0)), wheels: Wheels(WHEELS.map(|[h, a]| (n(h, 360.0), n(a, 100.0)))) }
    }

    /// Every control by name.
    pub fn show(&self) -> serde_json::Map<String, Value> {
        SLIDERS.iter().copied().zip(self.v).chain(WHEELS.iter().zip(self.wheels.0).flat_map(|(k, w)| [(k[0], w.0), (k[1], w.1)])).map(|(k, v)| (k.to_string(), json!(v))).collect()
    }

    pub fn is_off(&self) -> bool { self.v == [0.0; 8] && self.wheels.0.iter().all(|w| w.1 == 0.0) }

    /// x: display-coded sRGB 0..1. Works on log light about 18 % grey.
    pub fn apply(&self, x: &mut Img) {
        if self.is_off() { return }
        let [ev, temp, tint, contrast, hi, mid, sh, sat] = self.v.map(|v| v as f32);
        let wb = [ev + 0.005 * (temp + 0.5 * tint), ev - 0.005 * tint, ev + 0.005 * (0.5 * tint - temp)];
        let lift = [hi, mid, sh].map(|v| 0.0075 * v);
        x.each_px(|p| {
            for (v, w) in p.iter_mut().zip(wb) { *v = ((color::eotf(*v as f64).max(1e-6) / 0.18).qlog2().max(-12.0)) as f32 + w }
            let y = (p[0] + p[1] + p[2]) / 3.0;
            let d = y * 0.005 * contrast + ZONES.iter().zip(lift).map(|((c, w), k)| if k == 0.0 { 0.0 } else { (-0.5 * ((y - c) / w).powi(2)).qexp() * k }).sum::<f32>();
            p.iter_mut().for_each(|v| *v += d);
        });
        if self.wheels.0.iter().any(|w| w.1 != 0.0) { *x = self.wheels.apply(x, 0.0, ZONES, 0.35) }
        x.each_px(|p| {
            let m = (p[0] + p[1] + p[2]) / 3.0;
            p.iter_mut().for_each(|v| *v = color::oetf((0.18 * ((m + (*v - m) * (1.0 + sat / 100.0)) as f64).qexp2()).clamp(0.0, 1.0)) as f32);
        });
    }
}
