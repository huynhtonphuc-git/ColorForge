//! Times every module on real photos and keeps what they made, so a change to the code can be shown to leave the pictures alone.
//!   cf-bench run <data folder> <output folder> <module> <photo>...    module: raw, chrome, nega, rev, cine
//!   cf-bench compare <before> <after> [largest allowed step of 16-bit]  exits with 1 if a picture moved further
#[cfg(windows)]
mod sample;

use cf_raw::denoise::Net;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

type Res<T> = Result<T, String>;

#[cfg(windows)]
fn peak_mb() -> f64 {
    #[repr(C)]
    struct Counters { cb: u32, faults: u32, sizes: [usize; 8] }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, c: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, faults: 0, sizes: [0; 8] };
    // SAFETY: the structure has the layout and size Windows asks for
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.sizes[0] as f64 / 1048576.0
}

#[cfg(unix)]
fn peak_mb() -> f64 {
    extern "C" { fn getrusage(who: i32, r: *mut i64) -> i32; }
    let mut r = [0i64; 64];
    // SAFETY: the buffer is larger than any system's rusage; the peak follows two pairs of 8-byte times
    unsafe { getrusage(0, r.as_mut_ptr()) };
    r[4] as f64 / if cfg!(target_os = "macos") { 1048576.0 } else { 1024.0 }
}

struct Run {
    out: PathBuf,
    stem: String,
    laps: Vec<(String, f64)>,
    #[cfg(windows)]
    sampler: Option<sample::Sampler>,
}

impl Run {
    fn lap<T>(&mut self, name: &str, f: impl FnOnce() -> Res<T>) -> Res<T> {
        #[cfg(windows)]
        if let Some(s) = &self.sampler { s.lap.store(self.laps.len(), std::sync::atomic::Ordering::Relaxed) }
        let t = Instant::now();
        let r = f()?;
        self.laps.push((name.into(), t.elapsed().as_secs_f64()));
        #[cfg(windows)]
        if let Some(s) = &self.sampler { s.lap.store(usize::MAX, std::sync::atomic::Ordering::Relaxed) }
        Ok(r)
    }

    fn save(&self, name: &str, b: &[u8]) -> Res<()> {
        std::fs::write(self.out.join(format!("{}.{name}", self.stem)), b).map_err(|e| e.to_string())
    }

    /// The full f32 numbers of a stage, for the stages no file format shows.
    fn floats(&self, name: &str, x: &cf_core::Img) -> Res<()> {
        self.save(&format!("{name}.f32"), &x.d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    }
}

fn one(data: &Path, r: &mut Run, module: &str, photo: &Path) -> Res<()> {
    let net = Arc::new(Net::load(&data.join("models/pmrid.cfb"))?);
    let quiet = |_: &str, _: &str| {};
    let out = r.out.clone();
    let named = |v: &Value, out: &Path, to: String| std::fs::rename(out.join(v["file"].as_str().unwrap()), out.join(to)).map_err(|e| e.to_string());
    match module {
        "raw" => {
            let s = r.lap("load", || cf_raw::load(photo, &cf_raw::Options { denoiser: Some(&net), lens: true }))?;
            r.floats("scene", &s.img)?;
            r.save("report.json", serde_json::to_string_pretty(&s.report).unwrap().as_bytes())
        }
        "chrome" => {
            use cf_chrome::{card::Physics, studio::Studio};
            let st = r.lap("start", || Studio::new(&data.join("chromeforge"), net))?;
            for (tag, v) in [("k14", json!({})), ("velvia50", json!({"film": "velvia50"})), ("texture", json!({"real_film_texture": true}))] {
                let known = st.films().0.as_array().is_some_and(|f| v["film"].is_null() || f.iter().any(|f| f["id"] == v["film"]));
                if !known { continue }
                let f = r.lap(&format!("{tag} open"), || st.open(photo, Physics::parse(&v), &quiet))?;
                let b = r.lap(&format!("{tag} preview"), || f.preview(&json!({})))?;
                r.save(&format!("{tag}.preview.jpg"), &b)?;
                r.lap(&format!("{tag} slider"), || f.preview(&json!({"exposure": 0.3, "contrast": 20, "saturation": 15, "hl_hue": 40, "hl_amt": 30})))?;
                let e = r.lap(&format!("{tag} export dng"), || f.export(&json!({}), "dng", &out))?;
                named(&e, &out, format!("{}.{tag}.tif16", r.stem))?;
                if tag == "k14" {
                    for (k, ext) in [("jpeg", "jpg"), ("jpeg_hdr", "hdr.jpg"), ("jxl", "jxl")] {
                        let e = r.lap(&format!("{tag} export {k}"), || f.export(&json!({}), k, &out))?;
                        named(&e, &out, format!("{}.{tag}.{ext}", r.stem))?;
                    }
                }
            }
            Ok(())
        }
        "nega" => {
            use cf_nega::studio::{Physics, Studio};
            let st = r.lap("start", || Studio::new(&data.join("negaforge"), net))?;
            for tag in ["kodak_portra_400", "kodak_vision3_500t"] {
                let f = r.lap(&format!("{tag} open"), || st.open(photo, Physics::parse(&json!({"film": tag})), &quiet))?;
                let b = r.lap(&format!("{tag} preview"), || f.preview(&json!({})))?;
                r.save(&format!("{tag}.preview.jpg"), &b)?;
                r.lap(&format!("{tag} slider"), || f.preview(&json!({"print_ev": 0.3, "red": 3})))?;
                let e = r.lap(&format!("{tag} export tiff"), || f.export(&json!({}), "tiff", &out))?;
                named(&e, &out, format!("{}.{tag}.tif16", r.stem))?;
            }
            Ok(())
        }
        "rev" => {
            let st = r.lap("start", || cf_rev::studio::Studio::new(&data.join("reversalforge"), net, None))?;
            let f = r.lap("open", || st.open(photo, &json!({}), &quiet))?;
            let b = r.lap("preview", || f.preview(&json!({})))?;
            r.save("preview.jpg", &b)?;
            r.lap("slider", || f.preview(&json!({"print_ev": 0.3, "contrast": 10})))?;
            let e = r.lap("export tiff", || f.export(&json!({}), "tiff", &out))?;
            r.floats("density", &f.scan.d)?;
            named(&e, &out, format!("{}.tif16", r.stem))
        }
        "cine" => {
            let e = r.lap("start", || cf_cine::Engine::load(&data.join("cineforge")))?;
            let s = r.lap("load", || cf_raw::load(photo, &cf_raw::Options { denoiser: Some(&net), lens: true }))?;
            let n = |k: &str| s.report["capture"][k].as_f64().filter(|v| *v > 0.0);
            let ev = n("fnumber").zip(n("exposure_s")).zip(n("iso")).and_then(|((f, t), i)| cf_cine::ev100(f, t, i));
            let p = r.lap("looks", || Ok(e.preview(&s.img, ev, &cf_cine::Options::read(&json!({})))))?;
            for (i, t) in p.tiles.iter().enumerate() { r.save(&format!("tile{i}.u8"), t)? }
            r.save("looks.txt", p.looks.iter().map(|l| format!("{} | {}\n", l.label, l.note)).collect::<String>().as_bytes())?;
            for l in p.looks.iter().take(2) {
                let x = r.lap(&format!("look {} full size", l.id), || Ok(e.finish(&s.img, l)))?;
                let b = r.lap(&format!("look {} tiff", l.id), || Ok(cf_out::srgb_tiff(&x)))?;
                r.save(&format!("look{}.tif16", l.id), &b)?;
                if l.id == 1 { r.lap("png", || cf_out::srgb_png(&x))?; }
            }
            Ok(())
        }
        m => Err(format!("unknown module {m}")),
    }
}

/// Numbers of a kept file on the scale of its comparison.
fn numbers(p: &Path, b: &[u8]) -> Option<(Vec<f64>, &'static str)> {
    let le = |i: usize, n: usize| b[i..i + n].iter().rev().fold(0usize, |a, v| a << 8 | *v as usize);
    match p.extension()?.to_str()? {
        "f32" => Some((b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(), "")),
        "u8" => Some((b.iter().map(|v| *v as f64).collect(), "/255")),
        "tif16" => {
            // our own files: one strip of 16-bit samples
            let at = le(4, 4);
            let tag = |id: usize| (0..le(at, 2)).map(|i| at + 2 + i * 12).find(|e| le(*e, 2) == id).map(|e| le(e + 8, 4));
            let (o, n) = (tag(273)?, tag(279)?);
            Some((b.get(o..o + n)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f64).collect(), "/65535"))
        }
        _ => None,
    }
}

fn compare(a: &Path, b: &Path, limit: f64) -> Res<bool> {
    let mut names: Vec<_> = std::fs::read_dir(a).map_err(|e| e.to_string())?.flatten().map(|e| e.file_name()).filter(|n| !n.to_string_lossy().ends_with(".times.json")).collect();
    names.sort();
    let (mut good, mut same) = (true, 0);
    for n in names {
        let (pa, pb) = (a.join(&n), b.join(&n));
        let (x, Ok(y)) = (std::fs::read(&pa).map_err(|e| e.to_string())?, std::fs::read(&pb)) else { println!("{:60} only in the first folder", n.to_string_lossy()); continue };
        if x == y { same += 1; continue }
        match numbers(&pa, &x).zip(numbers(&pb, &y)) {
            Some(((x, unit), (y, _))) if x.len() == y.len() => {
                let (mut sum, mut top, mut count) = (0.0, 0f64, 0usize);
                let mut hist = [0usize; 6];
                for d in x.iter().zip(&y).map(|(a, b)| (a - b).abs()) {
                    sum += d * d;
                    top = top.max(d);
                    count += (d > 0.0) as usize;
                    if unit == "/65535" { hist[[1.5, 4.5, 16.5, 64.5, 256.5].iter().position(|l| d < *l).unwrap_or(5)] += 1 }
                }
                let n = n.to_string_lossy();
                println!("{n:60} differ {:7.3} %  rms {:.3e}  largest {top:.3e} {unit} {}", 100.0 * count as f64 / x.len() as f64, (sum / x.len() as f64).sqrt(), if unit == "/65535" { format!("above 1, 4, 16, 64, 256: {:?}", (1..6).map(|i| hist[i..].iter().sum::<usize>()).collect::<Vec<_>>()) } else { String::new() });
                good &= unit != "/65535" || top <= limit;
            }
            Some(_) => { good = false; println!("{:60} another size", n.to_string_lossy()) }
            None => println!("{:60} other bytes ({} and {})", n.to_string_lossy(), x.len(), y.len()),
        }
    }
    println!("{same} files identical");
    Ok(good)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let fail = |e: String| -> ! { eprintln!("{e}"); std::process::exit(1) };
    match a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["run", data, out, module, ref photos @ ..] => {
            std::fs::create_dir_all(out).unwrap_or_else(|e| fail(e.to_string()));
            for p in photos {
                let p = Path::new(p);
                let stem = format!("{}.{module}", p.file_stem().unwrap_or_default().to_string_lossy());
                let mut r = Run { out: out.into(), stem, laps: vec![], #[cfg(windows)] sampler: sample::Sampler::start() };
                if let Err(e) = one(Path::new(data), &mut r, module, p) { fail(format!("{}: {e}", r.stem)) }
                #[cfg(windows)]
                if let Some(s) = r.sampler.take() { s.finish(&r.laps) }
                println!("{}  peak {:.0} MB", r.stem, peak_mb());
                r.laps.iter().for_each(|(n, s)| println!("  {n:32} {s:7.3} s"));
                let t = json!({"peak_mb": peak_mb(), "laps": r.laps});
                r.save("times.json", t.to_string().as_bytes()).unwrap_or_else(|e| fail(e));
            }
        }
        ["compare", x, y, ref rest @ ..] => {
            let limit = rest.first().and_then(|v| v.parse().ok()).unwrap_or(f64::INFINITY);
            if !compare(Path::new(x), Path::new(y), limit).unwrap_or_else(|e| fail(e)) { std::process::exit(1) }
        }
        _ => fail("cf-bench run <data> <out> <raw|chrome|nega|rev|cine> <photo>...\ncf-bench compare <before> <after> [limit]".into()),
    }
}
