//! One frame from scan densities to a positive, at preview size, full size or any part of it.
use cf_core::fast::Fast;
use crate::atc::{self, Levels, Model, Noise, Place};
use crate::film::{is_cinema_cross, Data, Inverter};
use crate::roll::{add, grey_line, reanchor, Grey, Kind, Roll};
use crate::tri::{mean_img, meter, quality, render, Meter, Quality, Tri, MID, SEPARATION};
use cf_core::color::V3;
use cf_core::grade::Grade;
use cf_core::morph::box_mean;
use cf_core::ops::{fit_side, gaussian, percentile, Border};
use cf_core::Img;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::sync::OnceLock;

pub const PREVIEW: usize = 1400;
const FILM_UM: f64 = 36000.0;
const SHARPEN_UM: f64 = 8.8;
const NOISE_WIN: usize = 1536;

/// Scan pixels per micrometre of a 35 mm frame.
pub fn px_per_um(h: usize, w: usize) -> f64 {
    h.max(w) as f64 / FILM_UM
}

#[derive(Clone, Debug)]
pub struct Options {
    /// None: as the roll says
    pub kind: Option<Kind>,
    pub film: Option<String>,
    pub sharpen: f64,
    pub chroma: bool,
}

impl Options {
    pub fn read(p: &Value) -> Options {
        let s = |k: &str| p[k].as_str().unwrap_or("auto");
        Options { kind: Kind::parse(s("kind")), film: Some(s("film")).filter(|f| *f != "auto").map(String::from), sharpen: match s("sharpen") { "off" => 0.0, "low" => 0.3, "high" => 0.9, _ => 0.5 }, chroma: s("chroma") == "auto" }
    }
}

/// What the scan says about the frame itself.
#[derive(Clone, Debug)]
pub struct Base {
    pub base_t: V3,
    pub measured: bool,
    pub light: V3,
    pub model: String,
}

pub struct Positive {
    pub d: Img,
    pub small: Img,
    pub film: String,
    pub cinema: bool,
    pub camera: String,
    pub grey: Grey,
    pub quality: Quality,
    pub tri: Tri,
    chroma: bool,
    strength: f64,
    way: Way,
}

enum Way {
    /// Colour negatives: the frame model, the preview's scene after the colour filter, and what the filter needs at full size.
    Adaptive { model: Box<Model>, scene: Img, levels: Levels, noise: Option<Noise>, full: OnceLock<Noise>, range: [f64; 3] },
    Plain(Meter),
}

/// Colour noise of a slide, with a guided filter; the neutral part stays. Thin parts are smoothed wider.
fn chroma_clean(d: &Img) -> Img {
    let rad = ((58.0 * px_per_um(d.h, d.w)).round_ties_even() as usize).max(2);
    let wide = (rad + 2).max((rad as f64 * 1.9).round_ties_even() as usize);
    let y = mean_img(d);
    let g = |s: f64| gaussian(&y, s, Border::Reflect101);
    let b = g((0.25 * rad as f64).max(1.0));
    let n = 1.4826 * percentile(&y.d.par_iter().zip(&b.d).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>(), 50.0);
    let eps = (3.0 * n).max(1e-4).powi(2) as f32;
    let i = g((0.12 * rad as f64).max(0.7));
    let mean = |x: &Img, r: usize| box_mean(x, r, Border::Reflect);
    let pair = |a: &Img, b: &Img, f: &(dyn Fn(f32, f32) -> f32 + Sync)| Img { h: a.h, w: a.w, c: 1, d: a.d.par_iter().zip(&b.d).map(|(x, y)| f(*x, *y)).collect() };
    let of = |r: usize, eps: f32| {
        let m = mean(&i, r);
        let v = pair(&mean(&pair(&i, &i, &|a, b| a * b), r), &m, &|s, m| (s - m * m).max(0.0) + eps);
        (r, m, v)
    };
    let guides = [of(rad, eps), of(wide, eps * 4.5)];
    let mut o = d.clone();
    for c in 0..3 {
        let p = pair(&d.plane(c), &y, &|a, b| a - b);
        let f: Vec<Img> = guides.iter().map(|(r, m, v)| {
            let mp = mean(&p, *r);
            let cov = pair(&mean(&pair(&i, &p, &|a, b| a * b), *r), &pair(m, &mp, &|a, b| a * b), &|a, b| a - b);
            let a = pair(&cov, v, &|a, b| a / b);
            let b = pair(&mp, &pair(&a, m, &|a, b| a * b), &|a, b| a - b);
            pair(&pair(&mean(&a, *r), &i, &|a, b| a * b), &mean(&b, *r), &|a, b| a + b)
        }).collect();
        o.d.par_iter_mut().skip(c).step_by(3).enumerate().for_each(|(k, v)| { let w = (-y.d[k].max(0.0) / 0.14).qexp(); *v = y.d[k] + (1.0 - w) * f[0].d[k] + w * f[1].d[k] });
    }
    o
}

/// Unsharp mask on the neutral part, sized on the film.
fn sharpen(d: &mut Img, amount: f64) {
    let y = mean_img(d);
    let b = gaussian(&y, (SHARPEN_UM * px_per_um(d.h, d.w)).max(0.5), Border::Reflect101);
    d.d.par_chunks_exact_mut(3).zip(&y.d).zip(&b.d).for_each(|((p, y), b)| { let e = amount as f32 * (y - b); p.iter_mut().for_each(|v| *v += e) });
}

/// A frame that still dips below the film base is lifted a little.
fn lift_floor(d: &mut Img) {
    let (my, mx) = ((d.h / 20).max(1), (d.w / 20).max(1));
    let g = if d.h > 40 && d.w > 40 { d.crop(my, mx, d.h - 2 * my, d.w - 2 * mx).plane(1) } else { d.plane(1) };
    let low = percentile(&g.d, 1.0);
    if g.d.len() >= 100 && low < 0.0 { add(d, [(-low).min(0.04) as f32; 3]) }
}

impl Positive {
    /// d: the framed scan's densities above its own base.
    pub fn new(data: &Data, roll: &Roll, base: &Base, mut d: Img, o: &Options) -> Result<Positive, String> {
        let kind = o.kind.unwrap_or(roll.kind);
        // cinema negative developed as C-41 is known by its pale mask and kinked grey line
        let cinema = kind.is_colour() && is_cinema_cross(roll.base_t, grey_line(roll, 0.53).kink);
        let film = o.film.clone().unwrap_or_else(|| if cinema { "kodak_vision3_50d".into() } else { roll.film.film_id.clone() });
        let profile = data.profile(&film)?;
        let (ssf, camera) = data.camera(&base.model);
        let inv = Inverter::new(profile, ssf, &data.scan_light(ssf, base.light));
        let gamma = inv.sheet_line(profile).1;
        let grey = grey_line(roll, gamma);
        if kind == Kind::Slide {
            let clear = if roll.kind == Kind::Slide { roll.slide_clear } else { [0.0; 3] };
            add(&mut d, std::array::from_fn(|c| -(base.base_t[c].max(1e-6).qlog10() + clear[c]) as f32));
        } else if !base.measured && kind.is_colour() {
            reanchor(&mut d, base.base_t, roll.base_t);
            add(&mut d, roll.d_min.map(|v| -v as f32));
            lift_floor(&mut d);
        }
        if o.chroma && kind == Kind::Slide { d = chroma_clean(&d) }
        if o.sharpen > 0.0 { sharpen(&mut d, o.sharpen) }
        let small = fit_side(&d, PREVIEW);
        let y = mean_img(&small);
        let b = gaussian(&y, 1.5, Border::Reflect101);
        let noise = (1.4826 * percentile(&y.d.iter().zip(&b.d).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>(), 50.0)).clamp(0.005, 0.04);
        let tri = Tri::new(kind, &inv, &grey, gamma, noise);
        let q = quality(&small);
        let (strength, way);
        if kind.is_colour() {
            strength = if q.recoverable { SEPARATION } else { 0.0 };
            let h = tri.expose(tri.separate(&small, strength));
            let model = Box::new(Model::new(&h, data.locus(&film)?));
            let s = model.scene(h, None);
            let lv = atc::levels(&s);
            let ppu = px_per_um(small.h, small.w);
            let (scene, noise) = if o.chroma { let n = atc::chroma_noise(&s, ppu, lv); (atc::chroma_denoise(s, ppu, lv, n), Some(n)) } else { (s.map(|v| v.max(0.0)), None) };
            way = Way::Adaptive { range: atc::contrast_range(&scene), model, scene, levels: lv, noise, full: OnceLock::new() };
        } else {
            strength = if !q.recoverable { 0.0 } else if q.has_leak { 0.30 } else { SEPARATION };
            way = Way::Plain(if kind == Kind::Slide { Meter::default() } else { meter(&tri.expose(mono(tri.separate(&small, strength)))) });
        }
        Ok(Positive { d, small, film, cinema, camera, grey, quality: q, tri, chroma: o.chroma, strength, way })
    }

    /// The preview.
    pub fn view(&self, adj: &Value) -> Img {
        match &self.way {
            Way::Adaptive { scene, .. } => self.print(scene.clone(), adj, px_per_um(self.small.h, self.small.w)),
            Way::Plain(_) => self.plain(&self.small, adj),
        }
    }

    /// The full picture.
    pub fn full(&self, adj: &Value) -> Img {
        self.part(&self.d, None, adj)
    }

    /// Rows and columns of the full picture, the same pixels as in `full`: done with a margin wider than the local filters.
    pub fn region(&self, adj: &Value, y0: usize, x0: usize, h: usize, w: usize) -> Img {
        let (fh, fw) = (self.d.h, self.d.w);
        let pad = (2.5 * atc::DETAIL_UM[2].max(4.0 * atc::CHROMA_UM) * px_per_um(fh, fw)).ceil() as usize;
        let (a, b) = (y0.saturating_sub(pad), x0.saturating_sub(pad));
        let (c, e) = ((y0 + h + pad).min(fh), (x0 + w + pad).min(fw));
        self.part(&self.d.crop(a, b, c - a, e - b), Some(Place { y0: a, x0: b, h: fh, w: fw }), adj).crop(y0 - a, x0 - b, h, w)
    }

    fn part(&self, d: &Img, place: Option<Place>, adj: &Value) -> Img {
        let Way::Adaptive { model, levels, .. } = &self.way else { return self.plain(d, adj) };
        let ppu = px_per_um(self.d.h, self.d.w);
        let s = model.scene(self.tri.expose(self.tri.separate(d, self.strength)), place);
        let s = if self.chroma { atc::chroma_denoise(s, ppu, *levels, self.full_noise()) } else { s.map(|v| v.max(0.0)) };
        self.print(s, adj, ppu)
    }

    /// The colour filter's strength at full size, measured once on a central window, so the export and every part are filtered alike.
    fn full_noise(&self) -> Noise {
        let Way::Adaptive { model, levels, full, .. } = &self.way else { unreachable!() };
        *full.get_or_init(|| {
            let (h, w) = (self.d.h.min(NOISE_WIN), self.d.w.min(NOISE_WIN));
            let p = Place { y0: (self.d.h - h) / 2, x0: (self.d.w - w) / 2, h: self.d.h, w: self.d.w };
            let s = model.scene(self.tri.expose(self.tri.separate(&self.d.crop(p.y0, p.x0, h, w), self.strength)), Some(p));
            atc::chroma_noise(&s, px_per_um(p.h, p.w), *levels)
        })
    }

    fn print(&self, mut s: Img, adj: &Value, ppu: f64) -> Img {
        let Way::Adaptive { model, range, .. } = &self.way else { unreachable!() };
        adjust(&mut s, adj, model.meter.ev);
        atc::print_contrast(render(&s, &model.meter), &s, ppu, *range)
    }

    fn plain(&self, d: &Img, adj: &Value) -> Img {
        let Way::Plain(m) = &self.way else { unreachable!() };
        let mut e = self.tri.separate(d, self.strength);
        if self.tri.kind == Kind::Slide {
            e.d.par_iter_mut().for_each(|v| *v = cf_core::fast::exp10(-v.min(4.0)));
            adjust(&mut e, adj, 1.0);
            return e.map(|v| v.clamp(0.0, 1.0));
        }
        if self.tri.kind == Kind::BwNegative { e = mono(e) }
        let mut h = self.tri.expose(e);
        adjust(&mut h, adj, m.ev);
        render(&h, m)
    }

    pub fn report(&self) -> Value {
        let mut r = match &self.way {
            Way::Adaptive { model, levels, noise, full, range, .. } => { let mut r = model.report(); r["levels"] = json!(levels); r["chroma"] = json!(full.get().or(noise.as_ref())); r["contrast_range"] = json!(range); r }
            Way::Plain(m) => json!({"meter": m}),
        };
        r["quality"] = json!(self.quality);
        r["eff_sep"] = json!(self.strength);
        r
    }
}

fn mono(mut e: Img) -> Img {
    e.each_px(|p| { let m = (p[0] + p[1] + p[2]) / 3.0; p.fill(m) });
    e
}

/// Print exposure, printer lights and grading, in scene exposure about mid grey.
fn adjust(h: &mut Img, adj: &Value, ev: f64) {
    let n = |k: &str| adj[k].as_f64().filter(|v| v.is_finite()).unwrap_or(0.0);
    let gain: V3 = ["red", "green", "blue"].map(|k| cf_core::fast::wide::exp2(-n("print_ev")) * cf_core::fast::wide::exp10(-0.025 * n(k)));
    let g = Grade::read(adj);
    if g == Grade::default() {
        if gain != [1.0; 3] { h.each_px(|p| (0..3).for_each(|c| p[c] *= gain[c] as f32)) }
        return;
    }
    h.each_px(|p| {
        let x: V3 = std::array::from_fn(|c| -(p[c] as f64 * gain[c] * ev / MID).max(1e-6).qlog10());
        let o = g.apply(x, [0.0; 3]);
        (0..3).for_each(|c| p[c] = (cf_core::fast::wide::exp10(-o[c]) * MID / ev) as f32);
    });
}
