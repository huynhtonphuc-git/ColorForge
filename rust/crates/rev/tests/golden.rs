//! Every ReversalForge stage against the Python engine's output (rust/tools/golden_rev.py). Skipped where those private files are absent.
use cf_core::{cfb::Cfb, Img};
use cf_rev::{atc, film::*, positive::*, roll::*};
use std::path::{Path, PathBuf};

fn root() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..") }
fn data() -> Data { Data::load(&root().join("rust/data/reversalforge")).unwrap() }
fn golden(n: &str) -> Option<Cfb> {
    let f = root().join(format!("output/rust_golden/{n}.cfb"));
    if !f.exists() { eprintln!("SKIPPED: {} is absent", f.display()); return None }
    Some(Cfb::open(f).unwrap())
}

/// Mean and largest difference, printed; false when outside the limits.
fn near(what: &str, a: &[f64], b: &[f64], mean: f64, max: f64) -> bool {
    assert_eq!(a.len(), b.len(), "{what}");
    let e: Vec<f64> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect();
    let (m, x) = (e.iter().sum::<f64>() / e.len() as f64, e.iter().copied().fold(0.0, f64::max));
    println!("{what:34} mean {m:.2e} max {x:.2e}");
    m <= mean && x <= max && a.iter().all(|v| v.is_finite())
}

fn three(v: &[f64]) -> [f64; 3] { [v[0], v[1], v[2]] }

#[test]
fn films() {
    let d = data();
    let mut ok = true;
    for id in ["fujifilm_400_us", "kodak_vision3_50d"] {
        let Some(g) = golden(&format!("rev_film_{id}")) else { return };
        let p = d.profile(id).unwrap();
        let (ssf, note) = d.camera(g.meta["model"].as_str().unwrap());
        println!("{id}: {note}");
        ok &= near("ssf", &ssf.iter().flatten().copied().collect::<Vec<_>>(), &g.f64("ssf").unwrap(), 1e-6, 1e-5);
        let light = d.scan_light(ssf, three(&g.f64("light_rgb").unwrap()));
        ok &= near("light", &light, &g.f64("I").unwrap(), 1e-3, 1e-2);
        let v = Inverter::new(p, ssf, &light);
        let x0 = g.f64("x0").unwrap();
        ok &= near("x0", &v.x0.iter().zip(&x0).map(|(a, b)| a / b).collect::<Vec<_>>(), &[1.0; 3], 2e-3, 5e-3);
        ok &= near("base_T", &v.base_t(), &g.f64("base_T").unwrap(), 1e-3, 2e-3);
        let l = v.inverse();
        ok &= near("lut", &l.v.iter().flatten().map(|v| *v as f64).collect::<Vec<_>>(), &g.f64("lut").unwrap(), 2e-3, 2e-2);
        ok &= near("axis", &d.locus(id).unwrap(), &g.f64("axis").unwrap(), 1e-5, 1e-4);
        ok &= near("line", &v.sheet_line(p).0, &g.f64("line").unwrap(), 1e-3, 3e-3);
        println!("amplification {}", v.amplification());
    }
    assert!(ok);
}

fn smalls(g: &Cfb) -> Vec<Small> {
    let (a, b, m) = (g.get("D").unwrap(), g.f64("base_T").unwrap(), g.f64("measured").unwrap());
    let (n, h, w) = (a.shape[0], a.shape[1], a.shape[2]);
    let v = g.f32("D").unwrap();
    (0..n).map(|i| Small { d: Img { h, w, c: 3, d: v[i * h * w * 3..(i + 1) * h * w * 3].to_vec() }, base_t: three(&b[i * 3..]), measured: m[i] != 0.0 }).collect()
}

#[test]
fn rolls() {
    let d = data();
    let mut ok = true;
    for n in ["a", "b", "unmeasured", "crossed", "bw", "slide"] {
        let Some(g) = golden(&format!("rev_roll_{n}")) else { return };
        println!("--- {n}");
        let light = three(&g.meta["light"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>());
        let r = analyse(&d, smalls(&g), g.meta["model"].as_str().unwrap(), light).unwrap();
        let c = grey_line(&r, 0.6);
        let m = &g.meta;
        println!("{:?} {:?} {:?}\n{}", r.film, r.d_min, r.slide_clear, serde_json::json!([m["film_id"], m["d_min_roll"], m["measures"]["slide_clear"]]));
        assert_eq!(r.kind.id(), m["kind"]);
        assert_eq!(r.film.film_id, m["film_id"]["film_id"]);
        assert_eq!(r.sun_measured, m["sun_measured"]);
        assert!((r.film.confidence - m["film_id"]["confidence"].as_f64().unwrap()).abs() < 0.01);
        let x: Vec<f64> = (0..60).map(|i| -0.1 + 2.6 * i as f64 / 59.0).collect();
        ok &= near("grey curve", &c.curve(&x).iter().flatten().copied().collect::<Vec<_>>(), &g.f64("curve").unwrap(), 2e-3, 1e-2);
    }
    assert!(ok);
}

fn nums(v: &serde_json::Value) -> Vec<f64> { v.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect() }

/// The roll's analysis as Python made it, so each stage is judged on its own.
fn python_roll(m: &serde_json::Value, d: &Data) -> Roll {
    let (b, q, f) = (&m["frame_bands"], &m["measures"], &m["film_id"]);
    let list = |v: &serde_json::Value| v.as_array().cloned().unwrap_or_default();
    let or0 = |v: &serde_json::Value| if v.is_array() { three(&nums(v)) } else { [0.0; 3] };
    Roll {
        kind: Kind::parse(m["kind"].as_str().unwrap()).unwrap(), frames: list(&m["frames"]).len(), base_t: three(&nums(&m["base_T"])), base_measured: m["base_measured"].as_bool().unwrap_or(true),
        d_min: or0(&m["d_min_roll"]), slide_clear: or0(&q["slide_clear"]), base_blue_red: 0.0, below_base: 0.0, channel_residual: 0.0,
        g: nums(&m["grey"]["G"]), rb: list(&m["grey"]["RB"]).iter().map(|v| { let v = nums(v); [v[0], v[1]] }).collect(),
        bands: list(b).iter().map(|p| Band { g: nums(&p["G"]), rb: list(&p["RB"]).iter().map(|v| { let v = nums(v); [v[0], v[1]] }).collect(), n: nums(&p["N"]) }).collect(),
        sun: three(&nums(&m["sun"])), sun_measured: true, film: FilmId { film_id: f["film_id"].as_str().unwrap().into(), ..Default::default() },
        axis: m["illum_axis"].as_array().map_or_else(|| d.locus(f["film_id"].as_str().unwrap()).unwrap(), |v| [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]),
    }
}

fn check(name: &str) {
    let Some(g) = golden(&format!("rev_frame_{name}")) else { return };
    let (d, m) = (data(), &g.meta);
    println!("--- {name}");
    let roll = python_roll(&m["roll"], &d);
    let base = Base { base_t: three(&nums(&m["base_T"])), measured: m["measured"].as_bool().unwrap(), light: three(&nums(&m["light"])), model: m["model"].as_str().unwrap().into() };
    let p = Positive::new(&d, &roll, &base, g.img("D").unwrap(), &Options::read(&m["physics"])).unwrap();
    assert_eq!((p.film.as_str(), p.tri.kind.id()), (m["film"].as_str().unwrap(), m["kind"].as_str().unwrap()));
    println!("gamma {} {}  noise {} {}\n{}\n{}", p.tri.gamma, m["gamma"], p.tri.noise_sigma, m["noise_sigma"], p.report(), m["timing"]);
    let mut bad = vec![];
    let mut test = |n: &str, a: &Img, mean: f64, p99: f64| {
        let b = g.img(n).unwrap();
        assert_eq!((a.h, a.w, a.c), (b.h, b.w, b.c), "{n}");
        let mut e: Vec<f32> = a.d.iter().zip(&b.d).map(|(x, y)| (x - y).abs()).collect();
        let m = e.iter().map(|v| *v as f64).sum::<f64>() / e.len() as f64;
        e.sort_by(f32::total_cmp);
        let (q, x) = (e[e.len() * 99 / 100] as f64, e[e.len() - 1]);
        println!("{name:10} {n:8} mean {m:.2e} p99 {q:.2e} max {x:.2e}");
        if !(m <= mean && q <= p99) { bad.push(n.to_string()) }
    };
    test("small", &p.small, 2e-5, 1e-4);
    if p.tri.kind.is_colour() {
        let e = p.tri.separate(&g.img("small").unwrap(), if p.quality.recoverable { 0.8 } else { 0.0 });
        test("E", &e, 2e-3, 8e-3);
        let h = p.tri.expose(g.img("E").unwrap());
        let model = atc::Model::new(&h, roll.axis);
        let mut v = Img::new(h.h, h.w, 3);
        { let at = model.veil.at(h.h, h.w, None); for y in 0..h.h { for x in 0..h.w { let q = at(y, x); v.d[(y * h.w + x) * 3..][..3].copy_from_slice(&q) } } }
        test("veil", &v, 1e-4, 1e-3);
        let s = model.scene(h, None);
        // judged against the frame's middle brightness; a grey picked between two equally strong ones may shift it a little
        let y50 = atc::levels(&g.img("scene").unwrap()).y50;
        test("scene", &s, 1e-2 * y50, 5e-2 * y50);
        let (s, ppu) = (g.img("scene").unwrap(), px_per_um(p.small.h, p.small.w));
        let lv = atc::levels(&s);
        let n = atc::chroma_noise(&s, ppu, lv);
        test("clean", &atc::chroma_denoise(s, ppu, lv, n), 2e-4, 2e-3);
    }
    test("view", &p.view(&serde_json::json!({})), 2e-3, 1e-2);
    test("moved", &p.view(&m["moved"]), 2e-3, 1e-2);
    if g.has("full") {
        let f = p.full(&serde_json::json!({}));
        let mut t = Img::new(f.h.div_ceil(3), f.w.div_ceil(3), 3);
        for y in 0..t.h { for x in 0..t.w { let i = (y * 3 * f.w + x * 3) * 3; t.d[(y * t.w + x) * 3..][..3].copy_from_slice(&f.d[i..i + 3]) } }
        test("full", &t, 2e-3, 1e-2);
        let r = nums(&m["region"]).iter().map(|v| *v as usize).collect::<Vec<_>>();
        let c = p.region(&serde_json::json!({}), r[0], r[2], r[1] - r[0], r[3] - r[2]);
        test("region", &c, 2e-3, 1e-2);
        let whole = f.crop(r[0], r[2], r[1] - r[0], r[3] - r[2]);
        let e = whole.d.iter().zip(&c.d).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        println!("part against export: max {e:.2e}");
        assert!(e < 2e-3);
    }
    assert!(bad.is_empty(), "{name}: outside tolerance: {bad:?}");
}

#[test]
fn frames_7b() { ["7b_3", "7b_17", "7b_30"].map(check); }
#[test]
fn frames_bd() { ["bd_3", "bd_17", "bd_30"].map(check); }
#[test]
fn frames_e7() { ["e7_3", "e7_17", "e7_30"].map(check); }
#[test]
fn frame_big() { check("big") }
#[test]
fn frame_crossed() { check("crossed") }
#[test]
fn frame_unmeasured() { check("unmeasured") }
#[test]
fn frame_bw() { check("bw") }
#[test]
fn frame_slide() { check("slide") }
