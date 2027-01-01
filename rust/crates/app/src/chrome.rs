//! ChromeForge behind the page.
use crate::server::{number, Engine, Query, Status};
use cf_chrome::card::Physics;
use cf_chrome::studio::{Frame, Studio};
use cf_raw::denoise::Net;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

pub struct Chrome(Studio);

impl Chrome {
    pub fn new(data: &Path, net: Arc<Net>) -> Result<Chrome, String> {
        Ok(Chrome(Studio::new(&data.join("chromeforge"), net)?))
    }

    pub fn lists(&self) -> Value {
        let (films, formats) = self.0.films();
        json!({"films": films, "formats": formats})
    }

    fn report(f: &Frame) -> Value {
        let (r, s, o) = (&f.input.report, &f.input.scene, &f.film.log_h);
        let c = &r["capture"];
        json!({"physics": f.physics.json(), "plan": f.input.plan, "auto_ev": (f.film.ev * 100.0).round() / 100.0, "exposure_info": f.film.metered, "seconds": f.seconds(),
            "capture": {"make": r["make"], "model": r["model"], "width": o.w, "height": o.h, "input_width": s.w, "input_height": s.h, "film_resolution": f.film.resolution, "iso": c["iso"], "exposure_s": c["exposure_s"], "fnumber": c["fnumber"], "focal_mm": c["focal_mm"],
                "white_k": r["colour"]["cct_K"], "source_class": r["source_class"], "wb_source": r["colour"]["wb_source"], "note": r["note"], "clipped_pct": r["stats"]["clipped_pixels_pct"]}})
    }
}

impl Engine for Chrome {
    fn select(&self) -> Value {
        json!({"physics": Physics::default().json()})
    }

    fn open(&self, path: &Path, physics: &Value, status: Status) -> Result<Value, String> {
        Ok(Self::report(&*self.0.open(path, Physics::parse(physics), status)?))
    }

    fn physics(&self, v: &Value, status: Status) -> Result<Value, String> {
        let path = self.0.current().ok_or("no photo open")?.input.path.clone();
        self.open(&path, v, status)
    }

    fn export(&self, v: &Value, dir: &Path) -> Result<Value, String> {
        self.0.current().ok_or("no photo open")?.export(&v["adjust"], v["format"].as_str().unwrap_or("jpeg_hdr"), dir)
    }

    fn image(&self, name: &str, q: &Query) -> Option<Result<Vec<u8>, String>> {
        let f = self.0.current()?;
        let a = q.adjust();
        Some(match name {
            "view.jpg" => f.preview(&a),
            "before.jpg" => f.before(&a),
            "crop.jpg" => f.crop(&a, number(q, "x"), number(q, "y"), number(q, "w"), number(q, "h"), q.get("which") == Some("before")),
            _ => return None,
        })
    }

    fn is_open(&self) -> bool {
        self.0.current().is_some()
    }

    fn purge(&self) {
        self.0.purge()
    }
}
