//! A made-up scene on the negative and the paper against stored numbers, so every computer that builds ColorForge checks its own arithmetic. Needs no private files.
//! After an intended change: COLORFORGE_PRINT=1 cargo test -p cf-nega --test public -- --nocapture
use cf_core::Img;
use cf_nega::{develop::*, film::*, print::*};
use std::path::Path;

fn scene() -> Img {
    let (h, w) = (96, 144);
    let mut i = Img::new(h, w, 3);
    for y in 0..h {
        for x in 0..w {
            let light = 0.005 * 2f32.powf(8.0 * x as f32 / w as f32);
            let hue = y as f32 / h as f32 * std::f32::consts::TAU;
            for c in 0..3 { i.d[(y * w + x) * 3 + c] = light * (1.0 + 0.5 * (hue + c as f32 * 2.1).sin()) }
        }
    }
    i
}

const WANT: &[(&str, [f64; 6])] = &[
    ("kodak_portra_400", [0.470539, 0.504452, 0.648613, 0.158355, 0.136586, 0.160468]),
    ("fujifilm_pro_400h", [0.355734, 0.358086, 0.383764, 0.156503, 0.142749, 0.142620]),
    ("kodak_vision3_500t", [0.483730, 0.541507, 0.770768, 0.100217, 0.124997, 0.181478]),
];

#[test]
fn films() {
    let d = Data::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/negaforge")).unwrap();
    let s = Settings { cct: 5200.0, duv: 0.002, native_white: true, native_stops: true, density_ev: 0.0, dye_sep: 1.0, grain: true, halation: true, pitch: 36000.0 / 1400.0 };
    for id in ["kodak_portra_400", "fujifilm_pro_400h", "kodak_vision3_500t"] {
        let film = Film::load(&d, id).unwrap();
        let pr = Printer::load(&d, &film, "recommended").unwrap();
        let dye = develop(&d, &film, scene(), &s);
        let mut lh = { let t = ToPaper::new(&film, &pr, &dye); dye.map3(|p| t.at(p)) };
        let v = veil(&lh);
        add_veil(&mut lh, &v);
        let o = lh.map3(printed(&to_print(&pr, &Grade::default(), &lh, [0.0; 3]), [0.0; 3]));
        let mean = |i: &Img, c: usize| i.d.iter().skip(c).step_by(3).map(|&v| v as f64).sum::<f64>() / (i.h * i.w) as f64;
        let got: [f64; 6] = std::array::from_fn(|k| if k < 3 { mean(&dye, k) } else { mean(&o, k - 3) });
        if std::env::var_os("COLORFORGE_PRINT").is_some() { println!("    (\"{id}\", [{}]),", got.map(|v| format!("{v:.6}")).join(", ")); continue }
        let want = WANT.iter().find(|w| w.0 == id).unwrap().1;
        for (g, w) in got.iter().zip(want) { assert!((g - w).abs() < 2e-5 + 1e-3 * w, "{id}: {got:?} against {want:?}") }
    }
}
