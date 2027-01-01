//! A made-up scene through the films against stored numbers, so every computer that builds ColorForge checks its own arithmetic. Needs no private files.
//! After an intended change: COLORFORGE_PRINT=1 cargo test -p cf-chrome --test public -- --nocapture
use cf_chrome::{card::*, stock::Common, view::*};
use cf_core::Img;
use std::{path::Path, sync::Arc};

fn scene() -> Img {
    let (h, w) = (96, 144);
    let mut i = Img { h, w, c: 3, d: vec![0.0; h * w * 3] };
    for y in 0..h {
        for x in 0..w {
            let light = 0.01 * 2f32.powf(8.0 * x as f32 / w as f32);
            let hue = y as f32 / h as f32 * std::f32::consts::TAU;
            for c in 0..3 { i.d[(y * w + x) * 3 + c] = light * (1.0 + 0.5 * (hue + c as f32 * 2.1).sin()) }
        }
    }
    i
}

const WANT: &[(&str, bool, [f64; 6])] = &[
    ("k14", false, [0.265728, 0.261746, 0.267301, 0.012385, 0.012436, 0.012598]),
    ("velvia50", false, [0.259981, 0.244403, 0.238405, 0.012533, 0.012520, 0.012482]),
    ("k14digital", false, [0.266375, 0.284141, 0.283461, 0.012260, 0.012497, 0.012656]),
    ("e100", true, [0.339476, 0.333533, 0.330435, 0.013681, 0.013509, 0.013171]),
];

#[test]
fn films() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/chromeforge");
    let cards = serde_json::from_slice(&std::fs::read(dir.join("cards.json")).unwrap()).unwrap();
    let common = Arc::new(Common::load(&dir).unwrap());
    let s = scene();
    for (film, texture) in [("k14", false), ("velvia50", false), ("k14digital", false), ("e100", true)] {
        let card = Card::load(&dir, &cards, common.clone(), film).unwrap();
        let p = Physics { film: film.into(), grain: 0.0, texture, ..Default::default() };
        let d = card.develop(&common, &s, &p, card.meter(&s, &p));
        let o = develop(&card.tables, &d.log_h, &Adjust::default(), d.pitch, false);
        // mean of each colour, and of each colour's step to the next pixel, which shows tone, hue and sharpness
        let n = (o.h * o.w) as f64;
        let got: Vec<f64> = (0..6).map(|k| { let c = k % 3; if k < 3 { o.d.iter().skip(c).step_by(3).map(|&v| v as f64).sum::<f64>() / n } else { o.d.iter().skip(c).step_by(3).zip(o.d.iter().skip(c + 3).step_by(3)).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / n } }).collect();
        if std::env::var_os("COLORFORGE_PRINT").is_some() { println!("    (\"{film}\", {texture}, [{}]),", got.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", ")); continue }
        let want = WANT.iter().find(|w| w.0 == film && w.1 == texture).unwrap().2;
        for (g, w) in got.iter().zip(want) { assert!((g - w).abs() < 2e-5 + 1e-3 * w, "{film}: {got:?} against {want:?}") }
    }
}
