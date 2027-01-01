//! Raw input against the Python app (rust/tools/golden.py dng, golden_raw.py). Skipped where those private files are absent.
use cf_core::{cfb::Cfb, Img};
use cf_raw::{denoise::Net, *};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn golden(name: &str) -> Option<Cfb> {
    let f = root().join("output/rust_golden").join(name);
    if !f.exists() {
        eprintln!("SKIPPED: {} is absent", f.display());
        return None;
    }
    Some(Cfb::open(f).unwrap())
}

fn diff(a: &Img, b: &Img) -> (f64, f32) {
    assert_eq!((a.h, a.w, a.c), (b.h, b.w, b.c));
    let d: Vec<f32> = a.d.iter().zip(&b.d).map(|(x, y)| (x - y).abs()).collect();
    assert!(d.iter().all(|v| v.is_finite()));
    (d.iter().map(|&v| v as f64).sum::<f64>() / d.len() as f64, d.iter().copied().fold(0.0, f32::max))
}

#[test]
fn demosaic_and_noise() {
    let Some(g) = golden("demosaic.cfb") else { return };
    let cfa = g.img("cfa").unwrap();
    for p in [[0u8, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]] {
        let n: String = p.iter().map(|v| v.to_string()).collect();
        let (m, x) = diff(&demosaic::bayer(&cfa, p), &g.img(&format!("rgb_{n}")).unwrap());
        println!("demosaic {n}: mean {m:.2e} max {x:.2e}");
        assert!(x < 1e-6);
    }
    let noisy = g.img("noisy").unwrap();
    for p in [[0u8, 1, 1, 2], [1, 0, 2, 1]] {
        let n: String = p.iter().map(|v| v.to_string()).collect();
        let (e, w) = (noise::estimate(&noisy, p).unwrap(), g.f64(&format!("noise_{n}")).unwrap());
        println!("noise {n}: {e:?} python {w:?}");
        assert!((e.a / w[0] - 1.0).abs() < 1e-3 && (e.b - w[1]).abs() < 1e-3 * w[0] && e.points == w[2] as usize);
    }
}

#[test]
fn phone_dng() {
    let Some(g) = golden("dng.cfb") else { return };
    let f = root().join("samples/IMG_20261104_105228.dng");
    let net = Net::load(&root().join("rust/data/models/pmrid.cfb")).unwrap();
    let c = g.meta["crop"].as_array().unwrap();
    let (y, x) = (c[0].as_u64().unwrap() as usize, c[1].as_u64().unwrap() as usize);
    for (name, net) in [("scene", None), ("denoised", Some(&net))] {
        let t = std::time::Instant::now();
        let s = load(&f, &Options { denoiser: net, lens: true }).unwrap();
        println!("{name}: {:?}, {} x {}", t.elapsed(), s.img.w, s.img.h);
        let (m, max) = diff(&s.img.crop(y, x, 400, 600), &g.img(name).unwrap());
        let w = g.img(name).unwrap();
        let c = s.img.crop(y, x, 400, 600);
        let worst = (0..c.d.len()).max_by(|&i, &j| (c.d[i] - w.d[i]).abs().total_cmp(&(c.d[j] - w.d[j]).abs())).unwrap();
        println!("{name}: mean {m:.2e} max {max:.2e} over 1e-3: {}, worst {} against {} at {worst}", c.d.iter().zip(&w.d).filter(|(a, b)| (*a - *b).abs() > 1e-3).count(), c.d[worst], w.d[worst]);
        assert!(m < 2e-5 && max < 2e-3, "{name}");
        assert_eq!(s.report["source_class"], "raw-own");
    }
}

/// The offset (up to r pixels) at which b is found in a.
fn align(a: &Img, b: &Img, y: isize, x: isize, r: isize) -> Option<(isize, isize, f64)> {
    let mut best: Option<(isize, isize, f64)> = None;
    for dy in -r..=r {
        for dx in -r..=r {
            let (y0, x0) = (y + dy, x + dx);
            if y0 < 0 || x0 < 0 || y0 as usize + b.h > a.h || x0 as usize + b.w > a.w { continue }
            let (mut s, mut n) = (0.0, 0);
            for j in (3..b.h).step_by(23) { for i in (5..b.w).step_by(19) { s += (a.at(y0 as usize + j, x0 as usize + i, 1) - b.at(j, i, 1)).abs() as f64; n += 1 } }
            if best.map_or(true, |q| s / (n as f64) < q.2) { best = Some((dy, dx, s / n as f64)) }
        }
    }
    best
}

/// Lens correction on: the middle and the corner, where lens shading is strongest, against Python's.
fn lenses(part: usize) {
    let Ok(dir) = std::fs::read_dir(root().join("output/rust_golden/raw")) else { return };
    let mut files: Vec<PathBuf> = dir.map(|f| f.unwrap().path()).collect();
    files.sort();
    let mut bad = vec![];
    for f in files.iter().skip(part).step_by(3) {
        let g = Cfb::open(f).unwrap();
        let name = f.file_stem().unwrap().to_string_lossy().chars().take(34).collect::<String>();
        let Ok(mid) = g.img("lens_scene") else { continue };
        let s = load(&root().join(g.meta["file"].as_str().unwrap()), &Options { denoiser: None, lens: true }).unwrap();
        let (r, p) = (&s.report["lens_correction"], &g.meta["lens"]);
        let on = |v: &serde_json::Value| v["applied"] == true;
        if !on(p) || !on(r) { println!("{name}: rust {r} | python {p}"); if on(p) { bad.push(name) } continue }
        let (pw, pb, rw) = (g.meta["libraw"]["white"].as_f64().unwrap(), g.meta["libraw"]["black"][0].as_f64().unwrap(), s.report["raw"]["white"].as_f64().unwrap());
        let scale = ((pw - pb) / (rw - pb)) as f32;
        let n = |k: &str, i: usize| g.meta[k][i].as_i64().unwrap() as isize;
        let (oy, ox) = ((s.img.h as isize - n("shape", 0)) / 2, (s.img.w as isize - n("shape", 1)) / 2);
        let mut line = format!("{name}: {} shift {} python {}", r["lens"], r["largest_shift_px"], p["largest_shift_px"]);
        for (k, mut want, y, x) in [("middle", mid, n("crop", 0) + oy, n("crop", 1) + ox), ("corner", g.img("lens_corner").unwrap(), oy, ox)] {
            want.d.iter_mut().for_each(|v| *v *= scale);
            // the exact corner is out of reach when our picture starts further in
            let (cut_y, cut_x) = ((-y).max(0) as usize + 12, (-x).max(0) as usize + 12);
            let want = want.crop(cut_y, cut_x, want.h - cut_y, want.w - cut_x);
            let (y, x) = (y + cut_y as isize, x + cut_x as isize);
            let Some((dy, dx, _)) = align(&s.img, &want, y, x, 12) else { bad.push(name.clone()); continue };
            let got = s.img.crop((y + dy) as usize, (x + dx) as usize, want.h, want.w);
            let level = |i: &Img| { let (mut t, mut c) = (0f64, 0f64); for (a, b) in i.d.iter().zip(got.d.iter().zip(&want.d)) { if *b.0 < 0.8 && *b.1 < 0.8 { t += *a as f64; c += 1.0 } } t / f64::max(c, 1.0) };
            let (lg, lw) = (level(&got), level(&want));
            line += &format!("  {k}: moved {dy},{dx} level {:.4} of python's", lg / lw);
            // Python's older database has no ZV-E10 II and takes its sensor size from the rounded 35 mm focal length: +1.8 % at the corner
            let limit = if name.starts_with("SONY__ZV") { 0.02 } else { 0.015 };
            if (lg / lw - 1.0).abs() > limit || dy.abs().max(dx.abs()) > 4 { bad.push(format!("{name} {k}")) }
        }
        println!("{line}");
    }
    assert!(bad.is_empty(), "to look at: {bad:?}");
}

#[test]
fn lenses_a() { lenses(0) }
#[test]
fn lenses_b() { lenses(1) }
#[test]
fn lenses_c() { lenses(2) }

fn camera(part: usize) {
    let Ok(dir) = std::fs::read_dir(root().join("output/rust_golden/raw")) else { return };
    let mut files: Vec<PathBuf> = dir.map(|f| f.unwrap().path()).collect();
    files.sort();
    let mut bad = vec![];
    for f in files.iter().skip(part).step_by(3) {
        let g = Cfb::open(f).unwrap();
        let name = f.file_stem().unwrap().to_string_lossy().chars().take(34).collect::<String>();
        let Ok(want) = g.img("scene") else { println!("{name}: Python failed: {}", g.meta["error"]); continue };
        let src = root().join(g.meta["file"].as_str().unwrap());
        let s = match load(&src, &Options { denoiser: None, lens: false }) { Ok(s) => s, Err(e) => { println!("{name}: {e}"); bad.push(name); continue } };
        // rawler knows where each sensor clips; LibRaw often gives only the format's largest number
        let (pw, pb, rw) = (g.meta["libraw"]["white"].as_f64().unwrap_or(1.0), g.meta["libraw"]["black"][0].as_f64().unwrap_or(0.0), s.report["raw"]["white"].as_f64().unwrap());
        let scale = if s.report["source_class"] == "raw-linear-dng" { 1.0 } else { ((pw - pb) / (rw - pb)) as f32 };
        let mut want = want;
        want.d.iter_mut().for_each(|v| *v *= scale);
        let n = |k: &str, i: usize| g.meta[k][i].as_i64().unwrap() as isize;
        let (ch, cw) = (n("shape", 0), n("shape", 1));
        // both pictures are centred on nearly the same sensor area
        let (y, x) = (n("crop", 0) + (s.img.h as isize - ch) / 2, n("crop", 1) + (s.img.w as isize - cw) / 2);
        let Some((dy, dx, _)) = align(&s.img, &want, y, x, 40) else { println!("{name}: sizes differ too much: {} x {} against {cw} x {ch}", s.img.w, s.img.h); bad.push(name); continue };
        let got = s.img.crop((y + dy) as usize, (x + dx) as usize, want.h, want.w);
        let (mut got, mut want) = (got, want);
        let mut masked = 0;
        for (a, b) in got.d.chunks_mut(3).zip(want.d.chunks_mut(3)) {
            if a.iter().chain(b.iter()).any(|&v| v > 0.8) { a.fill(0.0); b.fill(0.0); masked += 1 }
        }
        let (m, max) = diff(&got, &want);
        let mean = |i: &Img, c: usize| i.d.iter().skip(c).step_by(3).map(|&v| v as f64).sum::<f64>();
        let ratio: Vec<String> = (0..3).map(|c| format!("{:.4}", mean(&got, c) / mean(&want, c))).collect();
        let level = mean(&want, 1) / (want.h * want.w) as f64;
        println!("{name}: {} {}x{} (python {cw}x{ch}) shift {dy},{dx} scale {scale:.4} bright {masked}  mean diff {:.2} % max {max:.3}  channel ratios {}  python {}", s.report["source_class"], s.img.w, s.img.h, 100.0 * m / level, ratio.join(" "), g.meta["report"]["source_class"]);
        // Known reasons to differ. rawler's rounding of packed Nikon and Sony files reads 0.75 of 16383 levels lower.
        let limit = match &name {
            n if n.starts_with("Google") => 0.25,     // Python could not read the white balance and used daylight
            n if ["Apple", "DJI", "FUJI", "playraw_13237"].iter().any(|k| n.starts_with(k)) => 0.03, // LibRaw's own picture, other demosaic
            n if n.starts_with("Leica") => 0.015,     // the file's own colour matrix, not LibRaw's
            n if n.starts_with("Canon__SX150") => 0.01, // LibRaw measures black on the sensor's masked edge
            _ => 0.005,
        };
        if m / level > limit { println!("     rust {} {} | python {} libraw {}", s.report["raw"], s.report["colour"], g.meta["report"]["colour"], g.meta["libraw"]); bad.push(name) }
    }
    assert!(bad.is_empty(), "to look at: {bad:?}");
}

#[test]
fn cameras_a() { camera(0) }
#[test]
fn cameras_b() { camera(1) }
#[test]
fn cameras_c() { camera(2) }
