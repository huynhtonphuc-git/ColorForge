//! The local server the page talks to (127.0.0.1 only). Heavy work runs one job at a time on a worker; previews are answered straight away.
use crate::{chrome::Chrome, cine::Cine, nega::Nega, rev::Rev};
use crate::files::{is_raw, Files};
use cf_raw::denoise::Net;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{spawn, JoinHandle};
use tiny_http::{Header, Method, Request, Response};

pub const ICON: &[u8] = include_bytes!("../../../../assets/icon_256.png");
const PAGE: &str = include_str!("../../../../src/colorforge_app/index.html");
const REVERSAL: &str = include_str!("../../../../src/colorforge_app/reversal.html");
const CINE: &str = include_str!("../../../../src/colorforge_app/cine.html");
/// The page tells how long 2.0 took and what it ran on.
const FASTER: [(&str, &str); 4] = [("'CPU · OpenVINO'", "S.device"), ("usually 30 to 40 s", "usually 5 to 15 s"), ("usually 15 to 20 s", "usually 5 to 10 s"), ("usually 11 to 20 s", "usually 6 to 15 s")];
const MODULE_BAR: &str = include_str!("../../../../src/colorforge_app/modulebar.js");
const WHEELS: &str = include_str!("../../../../src/colorforge_app/wheels.js");

pub type Status<'a> = &'a (dyn Fn(&str, &str) + Sync);

/// One module of the app. Each call returns what changes in the state the page reads.
pub trait Engine: Send + Sync {
    /// The module was chosen: its defaults, and the lists its page shows.
    fn select(&self) -> Value;
    fn open(&self, path: &Path, physics: &Value, status: Status) -> Result<Value, String>;
    fn physics(&self, v: &Value, status: Status) -> Result<Value, String>;
    fn export(&self, v: &Value, dir: &Path, status: Status) -> Result<Value, String>;
    /// What else an export changed.
    fn exported(&self) -> Value { Value::Null }
    /// None: nothing to show yet.
    fn image(&self, name: &str, q: &Query) -> Option<Result<Vec<u8>, String>>;
    fn is_open(&self) -> bool;
    fn purge(&self);
}

/// (id, name, summary, page)
const MODULES: [(&str, &str, &str, &str); 4] = [
    ("chromeforge", "ChromeForge", "Slide film emulation", "/"),
    ("negaforge", "NegaForge", "Negative film emulation", "/negaforge"),
    ("reversalforge", "ReversalForge", "Scanned film to colour", "/reversalforge"),
    ("cineforge", "CineForge", "Automatic cinematic grading", "/cineforge"),
];

pub struct Query(Vec<(String, String)>);

fn decode(s: &str) -> String {
    let b = s.as_bytes();
    let (mut o, mut i) = (vec![], 0);
    while i < b.len() {
        let hex = |q: u8| (q as char).to_digit(16);
        match b[i] {
            b'+' => o.push(b' '),
            b'%' if i + 2 < b.len() && hex(b[i + 1]).is_some() && hex(b[i + 2]).is_some() => { o.push((hex(b[i + 1]).unwrap() * 16 + hex(b[i + 2]).unwrap()) as u8); i += 2 }
            c => o.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&o).into_owned()
}

impl Query {
    fn parse(s: &str) -> Query {
        Query(s.split('&').filter(|p| !p.is_empty()).map(|p| { let (k, v) = p.split_once('=').unwrap_or((p, "")); (decode(k), decode(v)) }).collect())
    }

    pub fn get(&self, k: &str) -> Option<&str> {
        self.0.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }

    /// The Calibrate settings, as the export request sends them.
    pub fn adjust(&self) -> Value {
        Value::Object(self.0.iter().map(|(k, v)| (k.clone(), v.parse::<f64>().ok().filter(|n| n.is_finite()).map_or_else(|| json!(v), |n| json!(n)))).collect())
    }
}

pub fn number(q: &Query, k: &str) -> i64 {
    q.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) as i64
}

enum Job {
    Open { path: PathBuf, physics: Value, purge: bool },
    Physics(Value),
    Export(Value),
    Module(String),
}

struct App {
    data: PathBuf,
    out: PathBuf,
    inbox: PathBuf,
    state: RwLock<Value>,
    jobs: Mutex<Sender<Job>>,
    waiting: std::sync::atomic::AtomicUsize,
    /// The modules used so far; each loads its film data when first chosen.
    engines: RwLock<HashMap<&'static str, Arc<dyn Engine>>>,
    files: Files,
    browse: Box<dyn Fn() -> Option<PathBuf> + Send + Sync>,
}

fn merge(a: &mut Value, b: Value) {
    if let (Some(a), Value::Object(b)) = (a.as_object_mut(), b) { a.extend(b) }
}

fn panic_text(e: Box<dyn std::any::Any + Send>) -> String {
    let t = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
    format!("Something went wrong inside ColorForge: {}", t.chars().take(200).collect::<String>())
}

impl App {
    fn set(&self, v: Value) {
        merge(&mut self.state.write().unwrap(), v)
    }

    /// The engine of the module in use.
    fn engine(&self) -> Option<Arc<dyn Engine>> {
        let id = self.state.read().unwrap()["module"].as_str().unwrap_or("").to_string();
        self.engines.read().unwrap().get(id.as_str()).cloned()
    }

    /// Loads a module's engine if this is its first use.
    fn load(&self, id: &str, net: &Arc<Net>) -> Result<Arc<dyn Engine>, String> {
        let id = MODULES.iter().find(|m| m.0 == id).ok_or("unknown module")?.0;
        if let Some(e) = self.engines.read().unwrap().get(id) { return Ok(e.clone()) }
        let e: Arc<dyn Engine> = match id {
            "chromeforge" => Arc::new(Chrome::new(&self.data, net.clone())?),
            "negaforge" => Arc::new(Nega::new(&self.data, net.clone())?),
            "reversalforge" => Arc::new(Rev::new(&self.data, net.clone())?),
            _ => Arc::new(Cine::new(&self.data, net.clone())?),
        };
        self.engines.write().unwrap().insert(id, e.clone());
        Ok(e)
    }

    fn submit(&self, j: Job, mut change: Value) {
        merge(&mut change, json!({"busy": true, "error": null}));
        self.waiting.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.set(change);
        self.jobs.lock().unwrap().send(j).ok();
    }

    fn work(&self, jobs: Receiver<Job>) {
        let started = Net::load(&self.data.join("models/pmrid.cfb")).and_then(|n| { let n = Arc::new(n); Ok((self.load("chromeforge", &n)?, n)) });
        let net = match started {
            Ok((e, net)) => {
                let mut s = e.select();
                merge(&mut s, json!({"ready": true, "message": ""}));
                self.set(s);
                net
            }
            Err(e) => return self.set(json!({"error": format!("The engine could not start: {e}"), "message": ""})),
        };
        for j in jobs {
            self.set(json!({"busy": true, "error": null}));
            let r = catch_unwind(AssertUnwindSafe(|| self.run(j, &net))).unwrap_or_else(|e| Err(panic_text(e)));
            if let Err(e) = r { self.set(json!({"error": e})) }
            let left = self.waiting.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) - 1;
            self.set(json!({"busy": left > 0, "engine": null, "message": ""}));
        }
    }

    fn run(&self, j: Job, net: &Arc<Net>) -> Result<(), String> {
        let e = self.engine().ok_or("The engine is not ready")?;
        let status = |engine: &str, message: &str| self.set(json!({"engine": engine, "message": message}));
        let next = || json!({"generation": self.state.read().unwrap()["generation"].as_u64().unwrap_or(0) + 1});
        match j {
            Job::Open { path, physics, purge } => {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
                if purge { e.purge() }
                for m in ["rev", "cine"] { if let Some(r) = self.state.write().unwrap()[m].as_object_mut() { r.insert("photo".into(), Value::Null); } }
                self.set(json!({"file": name, "plan": null, "capture": null, "seconds": {}}));
                let physics = if !physics.is_null() { physics } else if purge { e.select()["physics"].clone() } else { self.state.read().unwrap()["physics"].clone() };
                let r = e.open(&path, &physics, &status);
                if r.is_err() && !e.is_open() { self.set(json!({"file": null})) }
                self.set(r?);
                self.files.opened(&path, &self.inbox);
                self.set(next());
            }
            Job::Physics(v) => {
                self.set(e.physics(&v, &status)?);
                self.set(next());
            }
            Job::Export(v) => {
                status("output", "Developing at full resolution");
                // one file, or those of a set of photos
                let made = match e.export(&v, &self.out, &status)? { Value::Array(a) => a, r => vec![r] };
                let (failed, made): (Vec<Value>, Vec<Value>) = made.into_iter().partition(|r| r["error"].is_string());
                for mut r in made {
                    r["when"] = json!(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
                    // the settings of every export, for making it again later
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(self.out.join("history.jsonl")) { writeln!(f, "{r}").ok(); }
                    let mut s = self.state.write().unwrap();
                    s["seconds"]["output"] = r["seconds"].clone();
                    let list = s["exports"].as_array_mut().unwrap();
                    list.insert(0, r);
                    list.truncate(20);
                }
                self.set(e.exported());
                if !failed.is_empty() { return Err(failed.iter().filter_map(|r| r["error"].as_str()).collect::<Vec<_>>().join("; ")) }
            }
            Job::Module(id) => {
                // the other module's photos are freed first
                e.purge();
                status("input", "Loading the film data");
                let mut s = json!({"module": id, "file": null, "capture": null, "plan": null, "seconds": {}, "nega": null, "cine": null, "rev": null});
                merge(&mut s, self.load(&id, net)?.select());
                self.set(s);
            }
        }
        Ok(())
    }

    fn get(&self, path: &str, q: &Query) -> Reply {
        match path {
            "/" | "/negaforge" => Reply::page(PAGE),
            "/reversalforge" => Reply::page(REVERSAL),
            "/cineforge" => Reply::page(&FASTER.iter().fold(CINE.to_string(), |p, (a, b)| p.replace(a, b))),
            "/modulebar.js" => Reply::text(MODULE_BAR.into(), "text/javascript; charset=utf-8"),
            "/wheels.js" => Reply::text(WHEELS.into(), "text/javascript; charset=utf-8"),
            "/favicon.png" => Reply::ok(ICON.to_vec(), "image/png"),
            "/api/modules" => Reply::json(json!(MODULES.map(|(id, name, summary, url)| json!({"id": id, "name": name, "summary": summary, "url": url, "status": "active"})))),
            "/api/state" => Reply::json(self.state.read().unwrap().clone()),
            "/api/files" => {
                let samples = self.data.join("../../samples");
                Reply::json(self.files.list(q.get("near").filter(|n| !n.is_empty()).map(Path::new), q.get("scans") == Some("1"), samples.is_dir().then_some(&*samples)))
            }
            "/api/thumb" => match q.get("path").map(Path::new).filter(|p| is_raw(p) && p.is_file()).and_then(|p| self.files.thumb(p)) {
                Some(b) => Reply::ok(b.to_vec(), "image/jpeg"),
                None => Reply::error(404, ""),
            },
            p => match p.strip_prefix("/api/").filter(|n| n.ends_with(".jpg")) {
                Some(n) => match catch_unwind(AssertUnwindSafe(|| self.engine().and_then(|e| e.image(n, q)))) {
                    Ok(Some(Ok(b))) => Reply::ok(b, "image/jpeg"),
                    Ok(Some(Err(e))) => Reply::error(500, &e),
                    Ok(None) if n.starts_with("cine/") => Reply::error(404, "no such look"),
                    Ok(None) => Reply::error(409, "nothing to show yet"),
                    Err(e) => Reply::error(500, &panic_text(e)),
                },
                None => Reply::error(404, "not found"),
            },
        }
    }

    fn upload(&self, q: &Query, body: &mut dyn Read) -> Reply {
        let name = q.get("name").and_then(|n| n.rsplit(['/', '\\']).next()).unwrap_or("").to_string();
        let p = self.inbox.join(&name);
        if name.contains(':') || !is_raw(&p) {
            std::io::copy(body, &mut std::io::sink()).ok();
            self.set(json!({"error": cf_raw::RAW_ONLY}));
            return Reply::status(415, json!({"error": cf_raw::RAW_ONLY}));
        }
        let saved = std::fs::create_dir_all(&self.inbox).and_then(|_| std::fs::File::create(&p)).and_then(|mut f| std::io::copy(body, &mut f));
        if let Err(e) = saved {
            return Reply::status(500, json!({"error": format!("The photo could not be copied: {e}")}));
        }
        self.files.add(&p);
        self.submit(Job::Open { path: p.clone(), physics: Value::Null, purge: true }, json!({"file": name}));
        Reply::json(json!({"ok": true, "path": p.to_string_lossy()}))
    }

    fn post(&self, path: &str, v: Value) -> Reply {
        let (open, cine) = (self.engine().is_some_and(|e| e.is_open()), self.state.read().unwrap()["module"] == "cineforge");
        let ok = || Reply::json(json!({"ok": true}));
        match path {
            "/api/browse" => {
                let p = (self.browse)();
                if let Some(p) = &p { self.files.add(p) }
                Reply::json(json!({"path": p.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()}))
            }
            "/api/open" => {
                let p = PathBuf::from(v["path"].as_str().unwrap_or(""));
                if !p.is_file() {
                    return Reply::status(404, json!({"error": "file not found"}));
                }
                if !is_raw(&p) {
                    self.set(json!({"error": cf_raw::RAW_ONLY}));
                    return Reply::status(415, json!({"error": cf_raw::RAW_ONLY}));
                }
                let file = json!({"file": p.file_name().map(|n| n.to_string_lossy())});
                self.submit(Job::Open { path: p, physics: v["physics"].clone(), purge: v["purge"] == true }, file);
                ok()
            }
            "/api/module" => match MODULES.iter().find(|m| Some(m.0) == v["id"].as_str()) {
                None => Reply::status(404, json!({"error": "unknown module"})),
                Some(m) => {
                    if self.state.read().unwrap()["module"] != m.0 { self.submit(Job::Module(m.0.into()), json!({})) }
                    ok()
                }
            },
            "/api/cine/preview" | "/api/cine/render" | "/api/cine/look" if !(cine && open) => Reply::status(409, json!({"error": "no photo open in CineForge"})),
            "/api/cine/preview" | "/api/cine/look" => { self.submit(Job::Physics(v), json!({})); ok() }
            "/api/cine/render" => { self.submit(Job::Export(v), json!({})); ok() }
            "/api/physics" | "/api/export" if cine => Reply::status(409, json!({"error": "CineForge renders a chosen look; use its page"})),
            "/api/physics" | "/api/export" if !open => Reply::status(409, json!({"error": "no photo open"})),
            "/api/physics" => { self.submit(Job::Physics(v), json!({})); ok() }
            "/api/export" => { self.submit(Job::Export(v), json!({})); ok() }
            "/api/reveal" => {
                std::fs::create_dir_all(&self.out).ok();
                let program = if cfg!(target_os = "windows") { "explorer" } else if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
                std::process::Command::new(program).arg(&self.out).spawn().ok();
                ok()
            }
            _ => Reply::status(404, json!({"error": "not found"})),
        }
    }

    fn answer(&self, mut r: Request) {
        let url = r.url().to_string();
        let (path, q) = url.split_once('?').unwrap_or((&url, ""));
        let (path, q) = (path.to_string(), Query::parse(q));
        let head = |n: &str| r.headers().iter().find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(n)).map(|h| h.value.as_str().to_string());
        let host = head("Host").unwrap_or_default();
        // a web page whose name is made to point at this computer must not read the photos
        let ours = matches!(host.rsplit_once(':').map_or(&*host, |h| h.0).trim_matches(['[', ']']).to_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1");
        // other web pages can send requests here: changes are accepted only from our own page
        let own_page = head("Origin").is_none_or(|o| o == format!("http://{host}"));
        let reply = match r.method() {
            _ if !ours => Reply::error(403, "forbidden"),
            Method::Get => self.get(&path, &q),
            Method::Post if !own_page => Reply::status(403, json!({"error": "forbidden"})),
            Method::Post if path == "/api/upload" => self.upload(&q, r.as_reader()),
            Method::Post => {
                let mut b = vec![];
                r.as_reader().take(1 << 20).read_to_end(&mut b).ok();
                self.post(&path, serde_json::from_slice(&b).unwrap_or(json!({})))
            }
            _ => Reply::error(405, ""),
        };
        let h = |k: &str, v: &str| Header::from_bytes(k, v).unwrap();
        // the page drops old previews while a slider moves: a closed connection is not an error
        r.respond(Response::from_data(reply.body).with_status_code(reply.code).with_header(h("Content-Type", reply.kind)).with_header(h("Cache-Control", "no-store"))).ok();
    }
}

struct Reply {
    code: u16,
    kind: &'static str,
    body: Vec<u8>,
}

impl Reply {
    fn ok(body: Vec<u8>, kind: &'static str) -> Reply { Reply { code: 200, kind, body } }
    fn text(s: String, kind: &'static str) -> Reply { Reply::ok(s.into_bytes(), kind) }
    fn page(s: &str) -> Reply { Reply::text(s.replace("__VERSION__", concat!("v", env!("CARGO_PKG_VERSION_MAJOR"), ".", env!("CARGO_PKG_VERSION_MINOR"))), "text/html; charset=utf-8") }
    fn json(v: Value) -> Reply { Reply::status(200, v) }
    fn status(code: u16, v: Value) -> Reply { Reply { code, kind: "application/json", body: v.to_string().into_bytes() } }
    fn error(code: u16, s: &str) -> Reply { Reply { code, kind: "text/plain; charset=utf-8", body: s.as_bytes().to_vec() } }
}

/// Starts the engines and the server. Returns its address and the thread that runs it.
pub fn start(data: PathBuf, port: u16, browse: Box<dyn Fn() -> Option<PathBuf> + Send + Sync>) -> Result<(String, JoinHandle<()>), String> {
    let server = Arc::new(tiny_http::Server::http(("127.0.0.1", port)).map_err(|e| format!("The local server could not start: {e}"))?);
    let url = format!("http://127.0.0.1:{}/", server.server_addr().to_ip().map_or(port, |a| a.port()));
    let (tx, rx) = channel();
    let out = std::env::var_os("COLORFORGE_OUTPUT").map(PathBuf::from).unwrap_or_else(|| dirs::picture_dir().or_else(dirs::home_dir).unwrap_or_default().join("ColorForge"));
    let state = json!({"ready": false, "busy": false, "engine": null, "message": "Warming up the engines", "error": null, "file": null, "generation": 0, "physics": null, "plan": null, "capture": null, "seconds": {}, "auto_ev": null, "exposure_info": null,
        "exports": [], "device": format!("CPU, {} threads", std::thread::available_parallelism().map_or(1, |n| n.get())), "films": [], "formats": [], "module": "chromeforge", "nega": null, "cine": null, "rev": null});
    let app = Arc::new(App { data, out, inbox: std::env::temp_dir().join("colorforge_inbox"), state: RwLock::new(state), jobs: Mutex::new(tx), waiting: Default::default(), engines: Default::default(), files: Files::default(), browse });
    let worker = app.clone();
    spawn(move || worker.work(rx));
    let hands: Vec<_> = (0..8).map(|_| { let (s, a) = (server.clone(), app.clone()); spawn(move || while let Ok(r) = s.recv() { a.answer(r) }) }).collect();
    Ok((url, spawn(move || hands.into_iter().for_each(|h| { h.join().ok(); }))))
}
