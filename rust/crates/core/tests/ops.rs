//! Compares with the Python engine's outputs (rust/tools/golden.py ops). Skipped where those private files are absent.
use cf_core::{cfb::Cfb, fft::Plan, ops::*, rng::Rng, Img};

fn golden(name: &str) -> Option<Cfb> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../output/rust_golden").join(name);
    if !p.exists() {
        eprintln!("SKIPPED: {} is absent", p.display());
        return None;
    }
    Some(Cfb::open(p).unwrap())
}

fn close(name: &str, a: &Img, b: &Img, tol: f32) {
    assert_eq!((a.h, a.w, a.c), (b.h, b.w, b.c), "{name}");
    let m = a.d.iter().zip(&b.d).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    println!("{name}: largest difference {m:e}");
    assert!(m <= tol, "{name}: {m}");
}

#[test]
fn filters_match() {
    let Some(g) = golden("ops.cfb") else { return };
    let x = g.img("x").unwrap();
    for s in ["0.4", "1.5", "6.3", "22.7"] {
        close(s, &gaussian(&x, s.parse().unwrap(), Border::Reflect), &g.img(&format!("blur_{s}")).unwrap(), 2e-5);
    }
    close("reflect101", &gaussian(&x.plane(0), 1.5, Border::Reflect101), &g.img("blur101_1.5").unwrap(), 2e-5);
    close("area", &resize_area(&x, 77, 123), &g.img("area").unwrap(), 2e-5);
    close("area, whole factor", &resize_area(&x.crop(0, 0, 210, 316), 105, 158), &g.img("area_int").unwrap(), 2e-5);
    close("linear", &resize_linear(&x, 500, 700), &g.img("linear").unwrap(), 2e-5);
    // on OpenCV's own positions, which it rounds to 1/32 pixel
    let q = |v: f32| ((v * 32.0).round_ties_even() / 32.0) as f64;
    close("lanczos", &remap_lanczos4(&x.plane(0), |y, i| [[q(i as f32 * 0.98 + 2.3), q(y as f32 * 1.02 - 1.7)]]), &g.img("lanczos").unwrap(), 2e-4);
    let p = Plan::new(211, 317, 20, 8.8);
    assert_eq!(vec![p.h as f32, p.w as f32], g.f32("fft_shape").unwrap());
    let k = (2.0 * std::f32::consts::PI * 7.5).powi(2);
    close("fft", &p.filter(&x.plane(0), &p.transfer(|f| 1.0 / (1.0 + k * f * f))), &g.img("fft").unwrap(), 2e-5);
}

#[test]
fn random_numbers_match() {
    let Some(g) = golden("ops.cfb") else { return };
    for (seed, name) in [(0, "normal"), (1, "normal1")] {
        let want = g.f32(name).unwrap();
        let got = Rng::new(seed).normals(want.len());
        let bad = got.iter().zip(&want).position(|(a, b)| (a - b).abs() > 1e-6);
        assert_eq!(bad, None, "{name}: first difference {:?}", bad.map(|i| (got[i], want[i])));
    }
}

#[test]
fn grain_fields_match() {
    let Some(g) = golden("ops.cfb") else { return };
    for s in ["0.05", "0.2", "0.5", "1.7"] {
        close(s, &cf_core::grain::cloud_field(200, 300, s.parse().unwrap(), &mut Rng::new(3)), &g.img(&format!("cloud_{s}")).unwrap(), 3e-5);
    }
    for (c, want) in [1.0, 3.0, 5.0, 15.0, 60.0].iter().zip(g.f64("apvar").unwrap()) {
        let got = cf_core::grain::aperture_variance(*c, 8.8, 48.0);
        println!("aperture variance, {c} um: {got} against {want}");
        assert!((got / want - 1.0).abs() < 1e-5);
    }
}
