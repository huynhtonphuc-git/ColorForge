//! From raw files to the positive against the Python engine, on artificial scans (rust/tools/golden_scan.py). Skipped where those private files are absent.
//! The demosaic is another one than Python's, so single pixels of grain differ: levels are compared over cells, dust masks and the positive loosely.
//! Against the true pictures behind these scans both come out alike (mean error of the positive: Python 0.0154, here 0.0149).
use cf_core::{cfb::Cfb, Img};
use cf_rev::studio::Studio;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn root() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..") }

fn every(x: &Img, k: usize) -> Img {
    let (h, w) = (x.h.div_ceil(k), x.w.div_ceil(k));
    Img { h, w, c: x.c, d: (0..h * w).flat_map(|i| x.d[(i / w * k * x.w + i % w * k) * x.c..][..x.c].to_vec()).collect() }
}

/// Means over 16x16 pixels.
fn cells(x: &Img) -> Img { cf_core::ops::resize_area(&x.crop(0, 0, x.h / 16 * 16, x.w / 16 * 16), x.h / 16, x.w / 16) }

/// Mean and 99.9th percentile of the difference, printed.
fn near(what: &str, a: &Img, b: &Img, mean: f64, most: f64) -> bool {
    if (a.h, a.w) != (b.h, b.w) { println!("  {what}: {}x{} against {}x{}", a.h, a.w, b.h, b.w); return false }
    let e: Vec<f32> = a.d.iter().zip(&b.d).map(|(x, y)| (x - y).abs()).collect();
    let (m, p) = (e.iter().map(|v| *v as f64).sum::<f64>() / e.len() as f64, cf_core::ops::percentile(&e, 99.9));
    println!("  {what:8} mean {m:.2e} p99.9 {p:.2e}");
    m <= mean && p <= most
}

fn check(name: &str) {
    let gold = root().join("output/rust_golden");
    let first = gold.join(format!("scan_{name}_off.cfb"));
    if !first.exists() { eprintln!("SKIPPED: {} is absent", first.display()); return }
    let net = cf_raw::denoise::Net::load(&root().join("rust/data/models/pmrid.cfb")).unwrap();
    let st = Studio::new(&root().join("rust/data/reversalforge"), Arc::new(net), None).unwrap();
    let mut ok = true;
    for tag in ["off", "on", "cut"] {
        let g = Cfb::open(gold.join(format!("scan_{name}_{tag}.cfb"))).unwrap();
        let m = &g.meta;
        let t = std::time::Instant::now();
        let f = st.open(&gold.join(m["file"].as_str().unwrap()), &m["phys"], &|_, _| ()).unwrap();
        let (s, r) = (&f.scan, &f.scan.roll.roll);
        println!("{name} {tag}: {:.1} s, {}", t.elapsed().as_secs_f64(), s.cal.source);
        for (k, a) in [("light", s.cal.light), ("base_T", s.cal.base_t), ("roll_base", r.base_t)] {
            println!("  {k:9} {a:.5?} python {}", m[k]);
            ok &= (0..3).all(|c| (a[c] / m[k][c].as_f64().unwrap()).log10().abs() < 0.002);
        }
        println!("  skew {} {}  box {:?} {}  neutral {} {}\n  dust {} {}\n  film {} {:?} {:?}\n       {} {}", s.cal.skew, m["skew"], s.cut, m["box"], s.neutral, m["neutral"], json!(s.dust), m["dust"], f.positive.film, f.positive.tri.kind, f.positive.grey.gamma, m["film"], m["grey"]);
        ok &= json!([s.cut.y0, s.cut.y1, s.cut.x0, s.cut.x1]) == m["box"] && f.positive.film == m["film"] && s.cal.measured == m["measured"];
        let (strict, full) = (tag != "on", |k: &str| g.img(k).unwrap());
        ok &= near("density", &cells(&every(&s.d, 2)), &cells(&full("D0")), 4e-3, 1.0);
        let gm = g.get("mask").unwrap();
        let (a, b) = (&s.mask, g.f32("mask").unwrap());
        assert_eq!(gm.shape[..2], [s.d.h, s.d.w]);
        let both = a.iter().zip(&b).filter(|(a, b)| **a && **b > 0.5).count() as f64;
        let any = a.iter().zip(&b).filter(|(a, b)| **a || **b > 0.5).count() as f64;
        println!("  masks agree {:.4} of {any}", both / any.max(1.0));
        ok &= any == 0.0 || both / any > if strict { 0.75 } else { 0.6 };
        ok &= near("geometry", &cells(&every(&f.physics.geometry.apply(&s.d, false), 2)), &cells(&full("D")), 4e-3, 1.0);
        ok &= near("before", &every(&f.scan_picture(), 4), &full("rgb").map(|v| v.clamp(0.0, 1.0)), 3e-3, 0.05);
        ok &= near("view", &f.positive.view(&json!({})), &full("view"), 3e-2, 0.2);
    }
    assert!(ok);
}

#[test]
fn blank_film() { check("blank") }
#[test]
fn bare_light() { check("light") }
#[test]
fn holes_only() { check("holes") }
