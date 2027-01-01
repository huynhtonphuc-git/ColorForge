//! Every NegaForge stage against the Python engine's output (rust/tools/golden_nega.py). Skipped where those private files are absent.
use cf_core::{cfb::Cfb, Img};
use cf_nega::{develop::*, film::*, light, print::*};
use std::path::{Path, PathBuf};

fn root() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..") }
fn data() -> Data { Data::load(&root().join("rust/data/negaforge")).unwrap() }
fn golden(n: &str) -> Option<Cfb> {
    let f = root().join(format!("output/rust_golden/{n}.cfb"));
    if !f.exists() { eprintln!("SKIPPED: {} is absent", f.display()); return None }
    Some(Cfb::open(f).unwrap())
}

fn check(id: &str) {
    let Some(g) = golden(&format!("nega_{id}")) else { return };
    let d = data();
    let film = Film::load(&d, id).unwrap();
    let pr = Printer::load(&d, &film, g.meta["paper"].as_str().unwrap()).unwrap();
    let mut bad = vec![];
    let mut test = |n: &str, a: &Img, mean: f64, max: f64| {
        let b = g.img(n).unwrap();
        assert_eq!((a.h, a.w, a.c), (b.h, b.w, b.c));
        let e: Vec<f64> = a.d.iter().zip(&b.d).map(|(x, y)| (x - y).abs() as f64).collect();
        assert!(e.iter().all(|v| v.is_finite()));
        let (m, x) = (e.iter().sum::<f64>() / e.len() as f64, e.iter().copied().fold(0.0, f64::max));
        println!("{id:20} {n:12} mean {m:.2e} max {x:.2e}");
        if m > mean || x > max { bad.push(n.to_string()) }
    };
    let (cct, duv) = (g.num("cct").unwrap(), g.num("duv").unwrap());
    let m = light::bridge_matrix(&d, cct, duv);
    g.f64("matrix").unwrap().iter().zip(m.iter().flatten()).for_each(|(a, b)| assert!((a - b).abs() < 5e-5, "bridge matrix {a} {b}"));
    let mut raw = g.img("scene").unwrap();
    cf_core::color::matrix(&mut raw, &m);
    raw.each_px(|p| p.iter_mut().for_each(|v| *v = v.max(0.0)));
    let s = Settings { cct, duv, native_white: g.num("beta") == Some(0.0), native_stops: g.meta["stops"] == "film_native_stops", density_ev: 0.4, dye_sep: 1.0, grain: false, halation: true, pitch: 36000.0 / 4080.0 };
    let h = expose(&d, &film, raw.clone(), &s);
    // exposures span 16 stops, so they are compared as logs
    let log = |i: &Img| i.map(|v| v.max(1e-9).log10());
    let same = |n: &str, a: &Img, lim: f32| { let b = log(&g.img(n).unwrap()); let e = log(a).d.iter().zip(&b.d).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max); println!("{id:20} {n:12} log max {e:.2e}"); assert!(e < lim, "{n}") };
    same("lift", &h, 5e-4);
    same("halation", &halate(h, s.pitch), 1e-3);
    test("plain", &develop(&d, &film, raw.clone(), &Settings { dye_sep: 0.0, halation: false, ..s.clone() }), 2e-4, 2e-3);
    test("nograin", &develop(&d, &film, raw.clone(), &s), 2e-4, 4e-3);
    test("sep", &develop(&d, &film, raw.clone(), &Settings { dye_sep: 1.5, ..s.clone() }), 2e-4, 4e-3);
    test("grain", &develop(&d, &film, raw.clone(), &Settings { grain: true, ..s.clone() }), 3e-4, 1e-2);
    let dye = g.img("nograin").unwrap();
    test("lighttable", &light_table(&d, &film, &dye), 1e-5, 2e-4);
    let mut lh = { let t = ToPaper::new(&film, &pr, &dye); dye.map3(|p| t.at(p)) };
    let v = veil(&lh);
    add_veil(&mut lh, &v);
    // the printing tables approximate the exact sums, as in Python's own app
    test("paper_logH", &lh, 1e-3, 1e-2);
    let (lh, off) = (g.img("paper_logH").unwrap(), offsets(&serde_json::json!({"print_ev": 0.25, "red": 2.0, "blue": -4.0})));
    for (n, grade) in [("print", Grade::default()), ("moved", Grade::read(&g.meta["moved"]))] {
        let mut exact = lh.clone();
        exact.each_px(|p| { let q = paper(&pr, std::array::from_fn(|k| p[k] as f64 + off[k]), &grade); p.copy_from_slice(&q.map(|v| v as f32)) });
        test(n, &exact, 1e-5, 2e-4);
        let (t, c) = (lh.map3(printed(&to_print(&pr, &grade, &lh, off), off)), exact.map(|v| v.clamp(0.0, 1.0)));
        let e = t.d.iter().zip(&c.d).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / t.d.len() as f64;
        println!("{id:20} {n:12} table error mean {e:.2e}");
        assert!(e < 2e-3, "{n} table");
    }
    assert!(bad.is_empty(), "{id}: outside tolerance: {bad:?}");
}

#[test]
fn scene_light() {
    let Some(g) = golden("nega_light") else { return };
    let (d, xy, want) = (data(), g.f64("xy").unwrap(), g.f64("cct").unwrap());
    for (p, w) in xy.chunks(2).zip(want.chunks(2)) {
        let r = light::from_report(&d, &serde_json::json!({"colour": {"white_xy": p}}));
        println!("{p:?} {r:?} {w:?}");
        assert!((r.0 / w[0] - 1.0).abs() < 2e-3 && (r.1 - w[1]).abs() < 1e-4);
    }
}
#[test]
fn portra_400() { check("kodak_portra_400") }
#[test]
fn ektar_100() { check("kodak_ektar_100") }
#[test]
fn pro_400h() { check("fujifilm_pro_400h") }
#[test]
fn vision3_500t() { check("kodak_vision3_500t") }
#[test]
fn vision3_250d() { check("kodak_vision3_250d") }
