//! A film card: its stock, its look if it has one, and the order its physics runs in.
use rayon::prelude::*;
use crate::{exposure, grain, legacy, physics, stock::*, view::Tables};
use cf_core::{ops::*, Img};
use serde_json::{json, Value};
use std::{path::Path, sync::Arc};

/// The Film grain slider's middle gives 1.5 times the sheet's RMS (user choice).
const GRAIN_GAIN: f64 = 1.5;
const FRAME_MM: f64 = 36.0;

/// The settings that need the film developed again.
#[derive(Clone, Debug, PartialEq)]
pub struct Physics {
    pub film: String,
    pub lens: bool,
    pub denoise: bool,
    pub deblur: bool,
    pub camera_sharp: bool,
    pub texture: bool,
    pub grain: f64,
    pub micro: f64,
    pub clarity: f64,
    pub interimage: f64,
}

impl Default for Physics {
    fn default() -> Self {
        Physics { film: "k14".into(), lens: true, denoise: true, deblur: true, camera_sharp: false, texture: false, grain: 0.5, micro: 1.0, clarity: 0.0, interimage: 0.6 }
    }
}

impl Physics {
    /// Missing values take their defaults.
    pub fn parse(v: &Value) -> Physics {
        let d = Physics::default();
        let (b, n) = (|k: &str, d: bool| v[k].as_bool().unwrap_or(d), |k: &str, d: f64| v[k].as_f64().filter(|v| v.is_finite()).unwrap_or(d));
        Physics { film: v["film"].as_str().unwrap_or(&d.film).into(), lens: b("lens", d.lens), denoise: v["denoise"].as_str().map_or(d.denoise, |s| s == "auto"), deblur: b("deblur", d.deblur), camera_sharp: b("camera_sharp", d.camera_sharp),
            texture: b("real_film_texture", d.texture), grain: n("grain", d.grain), micro: n("micro", d.micro), clarity: n("clarity", d.clarity), interimage: n("interimage", d.interimage) }
    }

    pub fn json(&self) -> Value {
        json!({"film": self.film, "lens": self.lens, "camera_sharp": self.camera_sharp, "grain": self.grain, "micro": self.micro, "clarity": self.clarity, "deblur": self.deblur, "interimage": self.interimage, "denoise": if self.denoise { "auto" } else { "off" }, "real_film_texture": self.texture})
    }
}

pub struct Card {
    pub id: String,
    pub tag: String,
    pub tables: Tables,
    /// a film's physics with a fitted look on top
    pub graded: bool,
    emulsion: Option<physics::Emulsion>,
    /// (A, K in um) for graded cards
    acutance: (f64, [f64; 3]),
    /// grey balance of red and blue, in log exposure
    neutral: Option<[f32; 2]>,
    cloud_um: Option<f64>,
}

pub fn um_per_px(x: &Img) -> f64 {
    FRAME_MM * 1000.0 / x.h.max(x.w) as f64
}

fn three(v: &Value) -> Option<[f64; 3]> {
    Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?])
}

/// What came out of the darkroom.
pub struct Developed {
    pub log_h: Img,
    pub ev: f64,
    pub metered: Value,
    pub pitch: f64,
    pub resolution: Option<Value>,
}

impl Card {
    /// cards: data/chromeforge/cards.json
    pub fn load(dir: &Path, cards: &Value, common: Arc<Common>, id: &str) -> Result<Card, String> {
        let c = &cards["cards"][id];
        let text = |k: &str| c[k].as_str().map(str::to_string).ok_or(format!("film card {id}: {k} is missing"));
        let st = Stock::load(dir, &text("stock")?)?;
        let w = &cards["scanner_weights"][if st.k14 { "K14" } else { "E6" }];
        let look = Look::parse(&c["look"]);
        let (graded, prof, a) = (look.is_some(), &c["profile"], &c["acutance"]);
        let offset = if graded && !prof["neutral_offset_previous"].is_null() { &prof["neutral_offset_previous"] } else { &prof["neutral_offset"] };
        let e = &prof["acutance"];
        Ok(Card {
            id: id.into(),
            tag: text("tag")?,
            emulsion: three(&e["K_um"]).and_then(|k_um| Some(physics::Emulsion { a: e["A"].as_f64()?, k_um, interimage: prof["interimage"].as_f64()? })),
            acutance: (a["A"].as_f64().unwrap_or(0.0), three(&a["K_um"]).unwrap_or_default()),
            neutral: offset[0].as_f64().zip(offset[1].as_f64()).map(|(r, b)| [r as f32, b as f32]),
            cloud_um: prof["grain"]["cloud_um"].as_f64(),
            tables: Tables::new(st, common.clone(), look, (w[0].as_f64().unwrap_or(0.0), w[1].as_f64().unwrap_or(0.0))),
            graded,
        })
    }

    /// Real Film Texture runs its whole physics on film cards; on graded cards it only reduces the resolution.
    pub fn full_texture(&self, p: &Physics) -> bool {
        p.texture && !self.graded
    }

    fn params(&self, p: &Physics, texture: bool) -> physics::Params {
        physics::params(&self.tables.st, self.emulsion, texture, p.interimage, p.micro, p.camera_sharp)
    }

    pub fn meter(&self, scene: &Img, p: &Physics) -> (f64, Value) {
        let r = |v: f64| (v * 100.0).round() / 100.0;
        if self.full_texture(p) {
            let m = exposure::slide_meter(scene);
            return (m.ev, json!({"ev": r(m.ev), "mode": "slide meter, centre-weighted, no highlight pull-down"}));
        }
        let m = exposure::auto_exposure(scene, &self.tables.st);
        (m.ev, json!({"ev": r(m.ev), "ev_key": m.key.map(r), "ev_highlight": m.highlight.map(r), "limited_by": if m.highlight < m.key { "highlights" } else { "key" }}))
    }

    /// Brings the scene to the film's resolution if asked, exposes and develops. `meter` is the reading of the scene as
    /// the camera gave it: removing the phone's blur must not move the exposure.
    pub fn develop(&self, common: &Common, scene: &Img, p: &Physics, (ev, metered): (f64, Value)) -> Developed {
        let (mut small, mut resolution) = (None, None);
        if p.texture {
            let plain = Physics { interimage: 1.0, micro: 1.0, camera_sharp: false, ..p.clone() };
            let (px, f10) = physics::film_resolution(&self.tables.st, &self.params(if self.graded { &plain } else { p }, true));
            let k = px as f64 / scene.h.max(scene.w) as f64;
            let size = |n: usize| ((n as f64 * k).round_ties_even() as usize).max(1);
            if k < 1.0 { small = Some(resize_area(scene, size(scene.h), size(scene.w))) }
            let o = small.as_ref().unwrap_or(scene);
            resolution = Some(json!({"film_px_long": px, "f10_cy_mm": (f10 * 10.0).round() / 10.0, "input": [scene.h, scene.w], "output": [o.h, o.w], "reduced": k < 1.0, "provenance": "engine-profile (green MTF 10 % of the sheet's MTF fit, 36 mm frame)"}));
        }
        let scene = small.as_ref().unwrap_or(scene);
        let pitch = um_per_px(scene);
        Developed { log_h: self.expose(common, scene, p, ev, pitch), ev, metered, pitch, resolution }
    }

    /// The scene to the film's developed record: log exposure per layer. pitch: um on the film per pixel.
    pub fn expose(&self, common: &Common, scene: &Img, p: &Physics, ev: f64, pitch: f64) -> Img {
        let (st, tex) = (&self.tables.st, self.full_texture(p));
        let balance = |mut x: Img| { if let Some([r, b]) = self.neutral { x.each_px(|p| { p[0] += r; p[2] += b }) } x };
        if self.graded {
            // these looks were fitted on the older physics and its order: the grey balance comes before interimage
            let mut x = balance(exposure::matrix(scene, st, ev));
            if p.interimage > 0.0 { x = legacy::interimage(st, &x, p.interimage, pitch) }
            x = clarity(x, p.clarity, pitch);
            let (a, k) = self.acutance;
            x = legacy::acutance(st, &x, a, if p.camera_sharp { [0.0; 3] } else { k }, p.micro, pitch);
            return match self.cloud_um {
                _ if p.grain <= 0.0 => x,
                Some(um) => legacy::dye_clouds(st, &x, pitch, um, GRAIN_GAIN * p.grain / 0.5),
                None => legacy::k14_grain(st, &x, pitch, GRAIN_GAIN * p.grain),
            };
        }
        let x = balance(physics::apply(st, exposure::spectral(scene, st, ev), &self.params(p, tex), pitch));
        let x = clarity(x, p.clarity, pitch);
        if p.grain <= 0.0 {
            return x;
        }
        let um = self.cloud_um.unwrap_or(if st.k14 { 3.0 } else { 5.0 });
        let um = if !tex { um } else if st.k14 { 3.6 } else { (1.25 * um).max(4.4) };
        grain::apply(st, common, &x, pitch, um, GRAIN_GAIN * p.grain / 0.5 * if tex { 1.10 } else { 1.0 }, 0)
    }
}

/// Creative: wide local contrast at 200 um on the film. 0 is pure film.
fn clarity(mut x: Img, amount: f64, pitch: f64) -> Img {
    if amount != 0.0 {
        let m = Img { h: x.h, w: x.w, c: 1, d: x.d.par_chunks_exact(3).with_min_len(4096).map(|p| (p[0] + p[1] + p[2]) / 3.0).collect() };
        let b = gaussian(&m, 200.0 / pitch, Border::Reflect101);
        let k = (amount * 0.5) as f32;
        x.d.par_chunks_exact_mut(3).zip(m.d.par_iter().zip(&b.d)).with_min_len(4096).for_each(|(p, (m, b))| p.iter_mut().for_each(|v| *v += k * (m - b)));
    }
    x
}
