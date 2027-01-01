//! An artificial evening scene through every look. Needs no private files, and works with or without the two vision models.
use cf_cine::{ev100, Adjust, Engine, Look, Options, Out, Recipe, Sketch, CONTROLS};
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
fn options() {
    let (e, x) = (engine(), scene());
    let p = e.preview(&x, None, &Options::read(&json!({"strength": 0.0, "n_film": 9, "tonal": "night"})));
    assert!(p.looks.iter().filter(|l| l.label.starts_with("film colour")).count() == 3 && p.looks[0].label.contains("night"));
    for l in &p.looks { assert!(apart(&p.tiles[1], &p.tiles[l.id]) < 0.01, "at strength 0 every look is the plain rendering") }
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

fn fresh(e: &Engine, x: &Img) -> cf_cine::Preview { e.preview(x, ev100(1.8, 1.0 / 60.0, 800.0), &Options::read(&json!({"fresh": true}))) }

fn mean(t: &[u8]) -> f64 { t.iter().map(|v| *v as f64).sum::<f64>() / t.len() as f64 }

/// Every control changes the picture, the small picture and the full one agree, and the ends of the sliders do what they say.
#[test]
fn controls() {
    let (e, x) = (engine(), scene());
    let p = fresh(&e, &x);
    let tile = |v| p.tile(1, &Adjust::read(&v)).unwrap();
    assert!(Adjust::read(&json!({"hl_hue": 200, "filter": "pink", "exposure": null})).is_off() && tile(json!({})) == p.tiles[1]);
    assert!(p.know.lights.is_some(), "the lamps and the sky are two lights");
    for c in CONTROLS {
        if c.1 == "depth" && e.depth.is_none() { continue }
        let (a, b) = (Adjust::read(&json!({c.1: c.4})), Adjust::read(&json!({c.1: c.3})));
        let (t, u) = (p.tile(1, &a).unwrap(), p.tile(1, &b).unwrap());
        println!("{:12} {:5.1} to {:5.1}: apart {:.2}", c.1, mean(&u), mean(&t), apart(&t, &u));
        assert!(apart(&t, &u) > if matches!(c.1, "skin" | "depth") { 0.0 } else { 0.5 }, "{} does nothing", c.1);
        if !matches!(c.1, "amount" | "depth" | "highlights" | "clarity" | "warm_light") { continue }
        let full = cf_cine::to8(&e.develop(&x, &p.looks[0], &p.know, &a, Out::Srgb));
        assert!(apart(&full, &t) < 0.1, "{}", c.1);
    }
    // without the look the plain photo is left, but for the easing of strong colours
    assert!(apart(&tile(json!({"amount": -100})), &p.tiles[0]) < 1.5);
    let sum = |t: &[u8], c: usize| t.iter().skip(c).step_by(3).map(|v| *v as u64).sum::<u64>();
    let warm = tile(json!({"temp": 60}));
    assert!(sum(&warm, 0) > sum(&p.tiles[1], 0) && sum(&warm, 2) < sum(&p.tiles[1], 2));
    // one light at a time: the warm one moves the lamps and hardly the sky
    let w = tile(json!({"warm_light": 100}));
    let part = |t: &[u8], y: std::ops::Range<usize>| mean(&t[y.start * p.w * 3..y.end * p.w * 3]);
    assert!(part(&w, 290..310) - part(&p.tiles[1], 290..310) > 3.0 * (part(&w, 20..60) - part(&p.tiles[1], 20..60)).abs());
    // black and white takes another filter
    let mut p = p;
    let bw = p.add(&Recipe { mono: Some([0.2627, 0.6780, 0.0593]), ..p.recipe(1, "grey", &Adjust::default()).unwrap() }, "");
    assert!(apart(&p.tile(bw, &Adjust::read(&json!({"filter": "red"}))).unwrap(), &p.tile(bw, &Adjust::read(&json!({"filter": "blue"}))).unwrap()) > 2.0);
}

/// Steps of light far above white, lost in the picture, come back with Highlights turned down.
#[test]
fn highlights_come_back() {
    let e = engine();
    let mut x = scene();
    for (i, q) in x.d.chunks_exact_mut(3).enumerate() {
        let (r, c) = (i / 720, i % 720);
        if (40..44).contains(&r) { let v = 8.0 * 2f32.powi((c / 120) as i32); q.copy_from_slice(&[v; 3]) }
    }
    let p = fresh(&e, &x);
    let steps = |t: &[u8]| (0..6).map(|k| t[(42 * p.w + 60 + 120 * k) * 3]).collect::<Vec<_>>();
    let (a, b) = (steps(&p.tiles[1]), steps(&p.tile(1, &Adjust::read(&json!({"highlights": -100, "exposure": -1.5}))).unwrap()));
    println!("{a:?} to {b:?}");
    let different = |v: &[u8]| v.windows(2).filter(|w| w[1] > w[0]).count();
    assert!(different(&b) > different(&a));
}

/// Display P3 and HDR files hold what sRGB cannot, and the same picture where it can.
#[test]
fn wide_and_hdr() {
    let (e, x) = (engine(), scene());
    let p = fresh(&e, &x);
    let l = &p.looks[0];
    let a = Adjust::default();
    let (s, w, h) = (e.finish(&x, l), e.develop(&x, l, &p.know, &a, Out::P3), e.develop(&x, l, &p.know, &a, Out::Hdr));
    let top = cf_cine::headroom(&l.params.display) as f32;
    let most = h.d.iter().fold(0f32, |m, v| m.max(*v));
    println!("headroom {top:.2}, brightest {most:.2}");
    assert!(w.d.iter().all(|v| (0.0..=1.0).contains(v)) && h.d.iter().all(|v| (0.0..=top * 1.0001).contains(v)) && top > 1.2 && most > 1.2);
    let (mut n, mut worst) = (0, 0f64);
    for (s, (w, h)) in s.d.chunks_exact(3).zip(w.d.chunks_exact(3).zip(h.d.chunks_exact(3))) {
        // brightness, by each screen's own green-heavy weights, of pixels below white
        let y = |v: [f64; 3], k: [f64; 3]| v[0] * k[0] + v[1] * k[1] + v[2] * k[2];
        let lin = |v: f32| { let v = v as f64; if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) } };
        let (a, b, c) = (y([lin(s[0]), lin(s[1]), lin(s[2])], [0.2126, 0.7152, 0.0722]), y([w[0] as f64, w[1] as f64, w[2] as f64], [0.2290, 0.6917, 0.0793]), y([h[0] as f64, h[1] as f64, h[2] as f64], [0.2290, 0.6917, 0.0793]));
        if a < 0.5 { n += 1; worst = worst.max((a - b).abs()).max((a - c).abs()) }
    }
    println!("{n} pixels below half white, largest difference in brightness {worst:.4}");
    assert!(n > 1000 && worst < 0.03);
}

/// A kept look survives its file and gives nearly the same picture on the same photo; one taken from a picture moves toward it.
#[test]
fn recipes() {
    let (e, x) = (engine(), scene());
    let mut p = fresh(&e, &x);
    let r: Recipe = serde_json::from_str(&serde_json::to_string(&p.recipe(1, "mine", &Adjust::read(&json!({"temp": 10}))).unwrap()).unwrap()).unwrap();
    assert!(r.grade == json!({"temp": 10.0}));
    let id = p.add(&r, "kept");
    println!("kept look against itself {:.2}, against the plain photo {:.2}", apart(&p.tiles[id], &p.tiles[1]), apart(&p.tiles[0], &p.tiles[1]));
    assert!(apart(&p.tiles[id], &p.tiles[1]) < 0.6 * apart(&p.tiles[0], &p.tiles[1]));
    let (l, k) = e.cook(&x, &r, 1.0);
    assert!(apart(&cf_cine::to8(&e.develop(&x, &l, &k, &Adjust::default(), Out::Srgb)), &p.tiles[id]) < 0.1);
    // a green picture with warm lights
    let px: Vec<u8> = (0..120 * 180).flat_map(|i| { let t = (i / 180) as f64 / 120.0; [30.0 + 190.0 * t * t, 60.0 + 130.0 * t, 45.0 + 60.0 * t].map(|v| v as u8) }).collect();
    let s = Sketch::read(&json!({"h": 120, "w": 180, "px": px})).unwrap();
    assert!(Sketch::read(&json!({"h": 120, "w": 181, "px": px})).is_none());
    let id = p.add(&Recipe::like(&s, "From a picture"), "measured");
    let green = |t: &[u8]| t.chunks_exact(3).filter(|q| q[0].max(q[1]).max(q[2]) < 110).map(|q| q[1] as f64 - 0.5 * (q[0] as f64 + q[2] as f64)).sum::<f64>();
    assert!(green(&p.tiles[id]) > green(&p.tiles[0]) + 1e5, "{} {}", green(&p.tiles[id]), green(&p.tiles[0]));
}

/// The colour table turns the plain picture into the graded one, regions and depth aside.
#[test]
fn colour_table() {
    let (e, x) = (engine(), scene());
    let p = fresh(&e, &x);
    let flat = Look { params: cf_cine::Params { local_tone: 0.0, local_contrast: 1.0, depth_ev: 0.0, depth_fg_ev: 0.0, depth_cool: 0.0, depth_desat: 0.0, depth_subj_warm: 0.0, ..p.looks[0].params.clone() }, depth: false, ..p.looks[0].clone() };
    let want = cf_cine::to8(&e.develop(&x, &flat, &p.know, &Adjust::default(), Out::Srgb));
    let text = p.cube(&flat, &Adjust::default());
    let rows: Vec<[f64; 3]> = text.lines().filter(|l| l.starts_with(|c: char| c.is_ascii_digit())).map(|l| { let v: Vec<f64> = l.split(' ').map(|v| v.parse().unwrap()).collect(); [v[0], v[1], v[2]] }).collect();
    assert_eq!(rows.len(), 33 * 33 * 33);
    let got: Vec<u8> = p.tiles[0].chunks_exact(3).flat_map(|q| {
        let t: [f64; 3] = std::array::from_fn(|i| q[i] as f64 / 255.0 * 32.0);
        let (i, f) = (t.map(|v| (v as usize).min(31)), t.map(|v| v - (v as usize).min(31) as f64));
        let mut o = [0.0; 3];
        for k in 0..8 {
            let b = [k & 1, k >> 1 & 1, k >> 2];
            let w: f64 = (0..3).map(|c| if b[c] == 1 { f[c] } else { 1.0 - f[c] }).product();
            let r = rows[(i[2] + b[2]) * 1089 + (i[1] + b[1]) * 33 + i[0] + b[0]];
            (0..3).for_each(|c| o[c] += w * r[c]);
        }
        o.map(|v| (v * 255.0 + 0.5) as u8)
    }).collect();
    println!("table against the real look: {:.2} levels; the look itself moves {:.1}", apart(&got, &want), apart(&p.tiles[0], &want));
    assert!(apart(&got, &want) < 2.0);
}
