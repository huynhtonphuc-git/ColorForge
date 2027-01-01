//! NegaForge behind the page.
use crate::server::{number, Engine, Query, Status};
use cf_nega::studio::{Frame, Physics, Studio};
use cf_raw::denoise::Net;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

pub struct Nega(Studio);

impl Nega {
    pub fn new(data: &Path, net: Arc<Net>) -> Result<Nega, String> {
        Ok(Nega(Studio::new(&data.join("negaforge"), net)?))
    }

    fn report(f: &Frame) -> Value {
        let (r, s) = (&f.input.report, &f.input.scene);
        let c = &r["capture"];
        json!({"physics": f.physics.json(), "plan": f.input.plan, "auto_ev": (f.input.ev * 100.0).round() / 100.0, "exposure_info": null, "seconds": f.seconds(),
            "capture": {"make": r["make"], "model": r["model"], "width": s.w, "height": s.h, "input_width": s.w, "input_height": s.h, "film_resolution": null, "iso": c["iso"], "exposure_s": c["exposure_s"], "fnumber": c["fnumber"], "focal_mm": c["focal_mm"],
                "white_k": r["colour"]["cct_K"], "source_class": r["source_class"], "wb_source": r["colour"]["wb_source"], "note": r["note"], "clipped_pct": r["stats"]["clipped_pixels_pct"]}})
    }
}

impl Engine for Nega {
    fn select(&self) -> Value {
        json!({"physics": Physics::default().json(), "nega": self.0.lists()})
    }

    fn open(&self, path: &Path, physics: &Value, status: Status) -> Result<Value, String> {
        Ok(Self::report(&*self.0.open(path, Physics::parse(physics), status)?))
    }

    fn physics(&self, v: &Value, status: Status) -> Result<Value, String> {
        let path = self.0.current().ok_or("no photo open")?.input.path.clone();
        self.open(&path, v, status)
    }

    fn export(&self, v: &Value, dir: &Path, _: Status) -> Result<Value, String> {
        self.0.current().ok_or("no photo open")?.export(&v["adjust"], v["format"].as_str().unwrap_or("jpeg"), dir)
    }

    fn image(&self, name: &str, q: &Query) -> Option<Result<Vec<u8>, String>> {
        let f = self.0.current()?;
        let a = q.adjust();
        Some(match name {
            "view.jpg" => f.preview(&a),
            "before.jpg" => f.before(),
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
