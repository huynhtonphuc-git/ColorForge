//! CineForge against the Python engine's output (rust/tools/golden_cine.py). Skipped where those private files are absent.
use cf_cine::*;
use cf_core::{cfb::Cfb, Img};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn root() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..") }

/// Largest and mean difference; prints, and false outside the limits.
fn near(what: &str, a: &[f32], b: &[f32], mean: f64, max: f64) -> bool {
    assert_eq!(a.len(), b.len(), "{what}");
    let (s, x) = a.iter().zip(b).map(|(a, b)| (a - b).abs() as f64).fold((0.0, 0f64), |(s, x), d| (s + d, x.max(d)));
    let m = s / a.len() as f64;
    let ok = m <= mean && x <= max;
    println!("  {what:28} mean {m:.2e} max {x:.2e}{}", if ok { "" } else { "  <<<" });
    ok
}

/// Numbers of `a` that differ from those of `b` by name.
fn differ(path: &str, a: &Value, b: &Value, tol: f64, out: &mut Vec<String>) {
    match a {
        Value::Object(m) => m.iter().for_each(|(k, v)| differ(&format!("{path}.{k}"), v, &b[k], tol, out)),
        Value::Array(v) => {
            if b.as_array().map_or(0, |b| b.len()) != v.len() { return out.push(format!("{path}: {a} / {b}")) }
            v.iter().enumerate().for_each(|(i, v)| differ(&format!("{path}[{i}]"), v, &b[i], tol, out))
        }
        Value::Number(n) => {
            let (x, y) = (n.as_f64().unwrap(), b.as_f64().unwrap_or(f64::NAN));
            // hues are in degrees
            let t = if y.abs() > 10.0 { 400.0 * tol } else { tol };
            if !((x - y).abs() <= t) { out.push(format!("{path}: {x:.5} / {y:.5}")) }
        }
        _ => if a != b { out.push(format!("{path}: {a} / {b}")) },
    }
}

fn floats(v: &[u8]) -> Vec<f32> { v.iter().map(|v| *v as f32).collect() }

fn stats(mut s: Value, want: &Value) -> Vec<String> {
    let m = s.as_object_mut().unwrap();
    let p = json!({"p5": m.remove("p5"), "p95": m.remove("p95"), "p99": m.remove("p99")});
    m.insert("stops".into(), p);
    let mut out = vec![];
    differ("stats", &s, want, 2e-3, &mut out);
    out
}

#[test]
fn photos() {
    let dir = root().join("output/rust_golden");
    let mut files: Vec<_> = std::fs::read_dir(&dir).map(|d| d.flatten().map(|f| f.path()).filter(|f| f.file_name().unwrap().to_string_lossy().starts_with("cine_")).collect()).unwrap_or_default();
    files.sort();
    if files.is_empty() { eprintln!("SKIPPED: no golden files in {}", dir.display()); return }
    let data = root().join("rust/data/cineforge");
    let full = Engine::load(&data).unwrap();
    let mut blind = Engine::load(&data).unwrap();
    blind.depth = None;
    blind.embed = None;
    let only = std::env::var("CASE").unwrap_or_default();
    let mut ok = true;
    for f in files {
        let name = f.file_stem().unwrap().to_string_lossy()[5..].to_string();
        if !only.is_empty() && name != only { continue }
        let g = Cfb::open(&f).unwrap();
        println!("{name}");
        let e = if g.meta["vision"] == true { &full } else { &blind };
        if e.embed.is_none() && g.meta["vision"] == true { eprintln!("SKIPPED {name}: the vision models are absent"); continue }
        let x = g.img("scene").unwrap();
        let im = proxy(&x, SIDE);
        for d in stats(serde_json::to_value(Stats::of(&proxy(&im, 384.0))).unwrap(), &g.meta["stats"]) { println!("  {d}"); ok = false }
        let t = std::time::Instant::now();
        let r = e.preview(&x, g.meta["ev100"].as_f64(), &Options::read(&g.meta["options"]));
        println!("  preview {:.1} s", t.elapsed().as_secs_f64());
        ok &= near("neutral", &floats(&r.tiles[0]), &g.f32("neutral").unwrap(), 0.01, 1.0);
        if e.embed.is_some() {
            let base = Img { h: r.h, w: r.w, c: 3, d: r.tiles[0].iter().map(|v| *v as f32 / 255.0).collect() };
            let (n, relief) = e.depth.as_ref().unwrap().nearness(&base);
            ok &= near("nearness", &n.d, &g.f32("near").unwrap(), 2e-3, 0.1) & near("relief", &[relief as f32], &[g.num("relief").unwrap() as f32], 3e-3, 3e-3);
            let (a, b) = (e.embed.as_ref().unwrap().run(&base), g.f32("seen").unwrap());
            ok &= near("seen: 1 - likeness", &[a.iter().zip(&b).map(|(a, b)| a * b).sum()], &[1.0], 1e-3, 1e-3);
        }
        let want = g.meta["looks"].as_array().unwrap();
        assert_eq!(r.looks.len(), want.len());
        for (l, w) in r.looks.iter().zip(want) {
            // without the example titles, and without the lead's second decimal
            let plain = |s: &str| { let s = s.split(", e.g.").next().unwrap(); s.split_once(", d=").map_or(s, |v| v.0).to_string() };
            let note = plain(w["note"].as_str().unwrap());
            println!("  {} {}", l.id, l.label);
            if (&l.label[..], plain(&l.note)) != (w["label"].as_str().unwrap(), note.clone()) { println!("  {} {}\n   NOT {note}", l.label, l.note); ok = false }
            let mut d = vec![];
            differ("spec", &serde_json::to_value(&l.spec).unwrap(), &w["spec"], 2e-3, &mut d);
            differ("params", &serde_json::to_value(&l.params).unwrap(), &w["params"], 1e-2, &mut d);
            d.iter().for_each(|d| println!("  {d}"));
            ok &= near(&format!("look {}", l.id), &floats(&r.tiles[l.id]), &g.f32(&format!("look{}", l.id)).unwrap(), 0.5, 12.0);
        }
        let code = |x: &Img| x.d.iter().map(|v| v * 65535.0).collect::<Vec<f32>>();
        ok &= near("full size", &code(&e.finish(&x, &r.looks[0])), &g.f32("finish").unwrap(), 130.0, 3000.0);
        let mut m = g.img("look1").unwrap().map(|v| v / 255.0);
        Grade::read(&g.meta["moved"]).apply(&mut m);
        ok &= near("user's grade", &code(&m), &g.f32("moved").unwrap(), 1.0, 40.0);
    }
    assert!(ok);
}
