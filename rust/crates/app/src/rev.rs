//! ReversalForge behind the page.
use crate::server::{number, Engine, Query, Status};
use cf_raw::denoise::Net;
use cf_rev::studio::{Frame, Studio};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

pub struct Rev(Studio);

impl Rev {
    pub fn new(data: &Path, net: Arc<Net>) -> Result<Rev, String> {
        Ok(Rev(Studio::new(&data.join("reversalforge"), net, dirs::cache_dir().map(|d| d.join("ColorForge").join("rolls")))?))
    }

    /// The lists of the page and the open scan.
    fn state(&self, f: Option<&Frame>) -> Value {
        let mut l = self.0.lists().clone();
        l["photo"] = json!(f.map(Frame::photo));
        l
    }
}

impl Engine for Rev {
    fn select(&self) -> Value {
        json!({"physics": self.0.lists()["physics"], "rev": self.state(None)})
    }

    fn open(&self, path: &Path, physics: &Value, status: Status) -> Result<Value, String> {
        let f = self.0.open(path, physics, status).map_err(|e| {
            self.0.close();
            format!("{} could not be turned positive ({e})", path.file_name().unwrap_or_default().to_string_lossy())
        })?;
        Ok(json!({"physics": f.physics.json(), "seconds": f.seconds(), "rev": self.state(Some(&f))}))
    }

    fn physics(&self, v: &Value, status: Status) -> Result<Value, String> {
        let path = self.0.current().ok_or("no photo open")?.scan.path.clone();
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
            "rev/frame.jpg" => f.framing(&json!({"mirror": number(q, "mirror") == 1, "turns": number(q, "turns"), "angle": a["angle"]})),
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
