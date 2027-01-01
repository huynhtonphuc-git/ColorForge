//! Every ChromeForge stage against the Python engine's output (rust/tools/golden.py chrome). Skipped where those private files are absent.
use cf_chrome::{card::*, stock::*, view::*};
use cf_core::{cfb::Cfb, wheels::Wheels, Img};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn compare(name: &str, a: &Img, b: &Img) -> (f64, f32) {
    assert_eq!((a.h, a.w, a.c), (b.h, b.w, b.c));
    let d: Vec<f32> = a.d.iter().zip(&b.d).map(|(x, y)| (x - y).abs()).collect();
    assert!(d.iter().all(|v| v.is_finite()), "{name} has values that are not numbers");
    let (mean, max) = (d.iter().map(|&v| v as f64).sum::<f64>() / d.len() as f64, d.iter().copied().fold(0.0, f32::max));
    println!("{name:34} mean {mean:.2e}  max {max:.2e}");
    (mean, max)
}

fn check(spec: &str) {
    let file = root().join(format!("output/rust_golden/chrome_{spec}.cfb"));
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    let (fid, tex) = (spec.split('+').next().unwrap(), spec.ends_with("+tex"));
    let g = Cfb::open(file).unwrap();
    let dir = root().join("rust/data/chromeforge");
    let cards: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("cards.json")).unwrap()).unwrap();
    let common = std::sync::Arc::new(Common::load(&dir).unwrap());
    let card = Card::load(&dir, &cards, common.clone(), fid).unwrap();
    let (st, tables) = (&card.tables.st, &card.tables);
    let (scene, p, upx) = (g.img("scene").unwrap(), &g.meta["physics"], g.num("upx").unwrap());
    let num = |v: &serde_json::Value| v.as_f64().unwrap();
    let mut bad = vec![];
    let mut test = |name: &str, a: &Img, mean: f64, max: f32| {
        let (m, x) = compare(&format!("{spec} {name}"), a, &g.img(name).unwrap());
        if m > mean || x > max { bad.push(name.to_string()) }
    };
    // film records are judged as dye amounts: where a curve is flat, many exposures mean the same dye
    let dye = |i: &Img| { let mut o = i.clone(); o.each_px(|p| for c in 0..3 { p[c] = st.curves.fwd[c].at(p[c]) }); o };
    let film = |name: &str, a: &Img| {
        let b = g.img(name).unwrap();
        let (x, y) = (dye(a), dye(&b));
        let n = a.d.iter().zip(&b.d).filter(|(p, q)| (**p - **q).abs() > 0.005).count();
        let m = x.d.iter().zip(&y.d).filter(|(p, q)| (**p - **q).abs() > 0.002).count();
        for (i, (p, q)) in a.d.iter().zip(&b.d).enumerate().filter(|(_, (p, q))| (**p - **q).abs() > 0.005).take(4) { println!("   {spec} {name} [{}] rust {p} python {q}: dye {} {}", i % 3, x.d[i], y.d[i]) }
        let (mean, max) = compare(&format!("{spec} {name} (dye)"), &x, &y);
        println!("   {spec} {name}: {n} of {} log exposures differ by > 0.005, {m} dye amounts by > 0.002", a.d.len());
        mean <= 1e-5 && max <= 1e-3 && n * 1000 < a.d.len()
    };
    let p = Physics::parse(p);
    assert_eq!(p.texture, tex);
    let plain = Physics { grain: 0.0, texture: false, ..p.clone() };
    let ev = card.meter(&scene, &p).0;
    assert!((ev - g.f64("ev").unwrap()[0]).abs() < 1e-4, "{ev}");
    if tex { assert_eq!(card.develop(&common, &scene, &p, card.meter(&scene, &p)).resolution.unwrap()["film_px_long"].as_f64(), Some(g.f64("film_px").unwrap()[0])) }
    let run = |p: &Physics| card.expose(&common, &scene, p, card.meter(&scene, p).0, upx);
    let (a, b) = (film("nograin", &run(&plain)), film("logH", &run(&p)));
    // the display stages start from Python's film, so each is judged alone
    let lh = g.img("logH").unwrap();
    let views: &[(&str, View)] = if tex { &[("dev_lightbox", View::Scanner)] } else { &[("dev_lightbox", View::Lightbox), ("dev_scan", View::Scan), ("dev_projected", View::Projected), ("dev_projector", if card.graded { View::Projected } else { View::Projector })] };
    for (n, v) in views {
        test(n, &develop(tables, &lh, &Adjust { view: *v, ..Default::default() }, upx, false), 3e-5, 2e-3);
    }
    let m = &g.meta["moved"];
    let k = |n: &str| num(&m[n]);
    let v = views[0].1;
    let moved = Adjust { wheels: Wheels([(k("hl_hue"), k("hl_amt")), (k("mid_hue"), k("mid_amt")), (k("sh_hue"), k("sh_amt"))]), exposure: k("exposure"), temp: k("temp"), tint: k("tint"), contrast: k("contrast"), low: k("low"), mid: k("mid"), high: k("high"), saturation: k("saturation"), vibrance: k("vibrance"), view: v };
    test("dev_moved", &develop(tables, &lh, &moved, upx, false), 3e-5, 2e-3);
    test("dev_hdr", &develop(tables, &lh, &Adjust { view: v, ..Default::default() }, upx, true), 3e-5, 2e-3);
    assert!(a && b, "{spec}: film record differs");
    assert!(bad.is_empty(), "{spec}: outside tolerance: {bad:?}");
}

#[test]
fn kodachrome_64() { check("k14") }
#[test]
fn kodachrome_64_texture() { check("k14+tex") }
#[test]
fn velvia_50() { check("velvia50") }
#[test]
fn ektachrome_texture() { check("e100+tex") }
#[test]
fn provia_legacy() { check("provialegacy") }
#[test]
fn kodachrome_digital() { check("k14digital") }
