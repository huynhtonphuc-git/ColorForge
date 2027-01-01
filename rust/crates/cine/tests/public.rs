//! An artificial evening scene through every look. Needs no private files, and works with or without the two vision models.
use cf_cine::{ev100, Engine, Grade, Options};
use cf_core::Img;
use serde_json::json;
use std::path::Path;

fn engine() -> Engine { Engine::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/cineforge")).unwrap() }

/// A cool sky over a dark ground with warm lamps, in scene light.
fn scene() -> Img {
    let (h, w) = (480, 720);
    let d = (0..h * w).flat_map(|i| {
        let (y, x) = (i / w, i % w);
        let lamp = (-(((x % 180) as f32 - 90.0).powi(2) + (y as f32 - 300.0).powi(2)) / 260.0).exp();
        let base = if y < 240 { let k = 0.10 + 0.25 * y as f32 / 240.0; [0.75 * k, 0.95 * k, 1.5 * k] } else { let k = 0.02 + 0.03 * ((x / 24 + y / 24) % 2) as f32; [1.1 * k, k, 0.8 * k] };
        [base[0] + 6.0 * lamp, base[1] + 3.2 * lamp, base[2] + 0.9 * lamp]
    }).collect();
    Img { h, w, c: 3, d }
}

fn apart(a: &[u8], b: &[u8]) -> f64 { a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / a.len() as f64 }

#[test]
fn looks() {
    let (e, x) = (engine(), scene());
    let ev = ev100(1.8, 1.0 / 60.0, 800.0);
    assert!((ev.unwrap() - 4.6).abs() < 0.1);
    let p = e.preview(&x, ev, &Options::read(&json!({})));
    p.looks.iter().for_each(|l| println!("{} {} | {}", l.id, l.label, l.note));
    assert_eq!(p.looks.len(), 4 + e.depth.is_some() as usize);
    assert_eq!(p.tiles.len(), p.looks.len() + 1);
    assert!(p.looks[0].label.starts_with(if e.depth.is_some() { "cinema deep + depth: " } else { "cinema deep: " }) && p.looks[0].note.contains("CineCritic"));
    for l in &p.looks {
        assert!(apart(&p.tiles[0], &p.tiles[l.id]) > 1.0, "{} changes nothing", l.label);
        let f = e.finish(&x, l);
        assert!((f.h, f.w) == (x.h, x.w) && f.d.iter().all(|v| (0.0..=1.0).contains(v)));
        // this scene is smaller than a preview: both must be the same picture
        assert!(apart(&cf_cine::to8(&f), &p.tiles[l.id]) < 0.1, "{}", l.label);
    }
    // the lamps stay lights and the night stays dark
    let mean = |t: &[u8], y: usize| t[y * x.w * 3..(y + 20) * x.w * 3].iter().map(|v| *v as f64).sum::<f64>() / (20 * x.w * 3) as f64;
    assert!(mean(&p.tiles[1], 290) > mean(&p.tiles[1], 420) + 20.0);
}

#[test]
fn options_and_grade() {
    let (e, x) = (engine(), scene());
    let p = e.preview(&x, None, &Options::read(&json!({"strength": 0.0, "n_film": 9, "tonal": "night"})));
    assert!(p.looks.iter().filter(|l| l.label.starts_with("film colour")).count() == 3 && p.looks[0].label.contains("night"));
    for l in &p.looks { assert!(apart(&p.tiles[1], &p.tiles[l.id]) < 0.01, "at strength 0 every look is the plain rendering") }
    let show = |v| { let mut m = Img { h: p.h, w: p.w, c: 3, d: p.tiles[0].iter().map(|v| *v as f32 / 255.0).collect() }; Grade::read(&v).apply(&mut m); cf_cine::to8(&m) };
    assert_eq!(show(json!({"hl_hue": 200})), p.tiles[0]);
    let sum = |t: &[u8], c: usize| t.iter().skip(c).step_by(3).map(|v| *v as u64).sum::<u64>();
    let warm = show(json!({"temp": 60}));
    assert!(sum(&warm, 0) > sum(&p.tiles[0], 0) && sum(&warm, 2) < sum(&p.tiles[0], 2));
}

/// The engine's new operators and choices, off unless asked for.
#[test]
fn fresh_looks() {
    let (e, x) = (engine(), scene());
    let p = e.preview(&x, ev100(1.8, 1.0 / 60.0, 800.0), &Options::read(&json!({"fresh": true})));
    p.looks.iter().for_each(|l| println!("{} {} | {}", l.id, l.label, l.note));
    assert!(p.looks.len() >= 5 && p.tiles.len() == p.looks.len() + 1);
    assert!(p.looks[0].label == "Recommended" && p.looks.iter().enumerate().all(|(i, l)| l.id == i + 1 && !l.note.is_empty()));
    for l in &p.looks {
        let f = cf_cine::to8(&e.finish(&x, l));
        assert!(apart(&f, &p.tiles[l.id]) < 0.1, "{}", l.label);
        if l.label == "Black and white" { assert!(f.chunks_exact(3).all(|p| p[0].abs_diff(p[1]) < 2 && p[1].abs_diff(p[2]) < 2)) }
        for o in &p.looks[..l.id - 1] { assert!(apart(&p.tiles[o.id], &p.tiles[l.id]) > 1.0, "{} is {}", l.label, o.label) }
    }
}
