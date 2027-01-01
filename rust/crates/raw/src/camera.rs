//! Camera raws and DNGs of other kinds: rawler unpacks the file, then the same steps as for phone DNGs.
use cf_core::fast::Fast;
use crate::{demosaic, lens, neutral_clip, noise, stats, Options, Scene};
use cf_core::color::{self, apply, inv, mul, D65, M3, V3, XYZ_TO_BT2020};
use cf_core::Img;
use rawler::decoders::RawDecodeParams;
use rawler::imgop::sensor::xtrans::markesteijn::XTransMarkesteijnDemosaic;
use rawler::imgop::sensor::Demosaic;
use rawler::imgop::xyz::Illuminant;
use rawler::imgop::{Dim2, Point, Rect};
use rawler::pixarray::ImageRegion;
use rawler::rawsource::RawSource;
use rawler::RawImage;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;

fn flat(m: &[f32]) -> Option<M3> {
    (m.len() >= 9).then(|| std::array::from_fn(|i| std::array::from_fn(|j| m[i * 3 + j] as f64)))
}

/// Balanced camera RGB to XYZ D65, and the white-balance gains.
fn camera_to_xyz(r: &RawImage) -> Option<(M3, V3, &'static str, Value)> {
    let p = r.camera_profiles.first()?;
    let slot = |want: Illuminant| p.calibration_illuminant.iter().position(|i| *i == Some(want)).and_then(|i| p.color_matrix[i].as_ref());
    let a = flat(slot(Illuminant::D65).or_else(|| p.color_matrix.iter().flatten().last())?)?;
    let n = apply(&a, D65);
    let m = inv(&std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] / n[i])));
    let wb = [r.wb_coeffs[0] as f64, r.wb_coeffs[1] as f64, r.wb_coeffs[2] as f64];
    let (wb, src) = if wb.iter().all(|v| v.is_finite() && *v > 0.0) { (wb, "as shot") } else { (n.map(|v| 1.0 / v), "not in the file: camera's daylight value") };
    let lo = wb.iter().copied().fold(f64::MAX, f64::min);
    // the as-shot balance makes the scene's light neutral, so the light's camera response is its inverse
    let light = apply(&inv(&a), wb.map(|v| 1.0 / v));
    let sum = light.iter().sum::<f64>();
    let xy = if src == "as shot" { json!([light[0] / sum, light[1] / sum]) } else { Value::Null };
    Some((m, wb.map(|v| v / lo), src, xy))
}

fn whole(w: usize, h: usize) -> Rect {
    Rect::new(Point::zero(), Dim2::new(w, h))
}

/// An unpacked raw file: the sensor's numbers, the part that holds the picture, and who took it how.
struct Opened {
    r: RawImage,
    area: Rect,
    turns: usize,
    info: lens::Info,
    capture: Value,
    iso: Option<u32>,
    exposure_s: Option<f64>,
}

fn fail(e: rawler::RawlerError) -> String {
    match e.to_string() {
        m if m.contains("No decoder found") => "This file is damaged, or its camera is not supported yet.".to_string(),
        m => format!("This raw file could not be read: {m}"),
    }
}

fn open(bytes: Vec<u8>, path: &Path) -> Result<Opened, String> {
    let src = RawSource::new_from_shared_vec(std::sync::Arc::new(bytes)).with_path(path);
    let params = RawDecodeParams::default();
    let dec = rawler::get_decoder(&src).map_err(fail)?;
    let md = dec.raw_metadata(&src, &params).ok();
    let r = rawler::decode(&src, &params).map_err(fail)?;
    let text = |a: &str, b: &str| if a.trim().is_empty() { b.trim().to_string() } else { a.trim().to_string() };
    let (make, model) = (text(&r.make, &r.clean_make), text(&r.model, &r.clean_model));
    let ex = md.as_ref().map(|m| &m.exif);
    let rat = |v: Option<rawler::formats::tiff::Rational>| v.filter(|v| v.n > 0 && v.d > 0).map(|v| v.n as f64 / v.d as f64);
    let info = lens::Info {
        make,
        model,
        lens: ex.and_then(|e| e.lens_model.clone()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && s != "0" && s != "----").or_else(|| md.as_ref().and_then(|m| m.lens.as_ref()).map(|l| l.lens_name.clone()).filter(|s| !s.is_empty())),
        focal_mm: rat(ex.and_then(|e| e.focal_length)),
        focal_35mm: None,
        fnumber: rat(ex.and_then(|e| e.fnumber)),
    };
    let iso = ex.and_then(|e| e.iso_speed_ratings.map(|v| v as u32).filter(|&v| v > 0 && v < 65535).or(e.recommended_exposure_index).or(e.iso_speed));
    let exposure_s = rat(ex.and_then(|e| e.exposure_time));
    let capture = json!({"iso": iso, "exposure_s": exposure_s, "fnumber": info.fnumber, "focal_mm": info.focal_mm, "lens": info.lens});
    let real = |a: &Rect| a.width() > 0 && a.height() > 0;
    // an active area as large as the sensor means it is not known, and the edge may hold empty columns (Sony ZV-E10 II):
    // then the camera's own picture size is used
    let area = r.active_area.filter(real).filter(|a| a.width() < r.width || a.height() < r.height).or(r.crop_area.filter(real)).unwrap_or(whole(r.width, r.height));
    let turns = r.orientation.map_or(0, |o| crate::dng::turns(o.to_u16() as f64));
    Ok(Opened { r, area, turns, info, capture, iso, exposure_s })
}

enum Layout {
    Bayer([u8; 4]),
    XTrans,
}

/// The mosaic on 0..1, black taken off, with its clipped sites. Bayer mosaics are cut to even sizes.
fn mosaic(r: &RawImage, area: Rect) -> Result<(Img, Vec<bool>, Layout), String> {
    let cfg = match &r.photometric {
        rawler::rawimage::RawPhotometricInterpretation::Cfa(c) if r.cpp == 1 => c,
        _ => return Err("This raw file has no colour mosaic".into()),
    };
    // rgb index of every mosaic site, over the visible area
    let colour = |y: usize, x: usize| -> usize { match cfg.cfa.color_at(area.y() + y, area.x() + x).min(3) { 3 => 1, c => c } };
    let (pw, ph) = (cfg.cfa.width, cfg.cfa.height);
    let pattern: [u8; 4] = std::array::from_fn(|i| colour(i / 2, i % 2) as u8);
    let (mut h, mut w) = (area.height(), area.width());
    let layout = match (pw, ph) {
        (2, 2) if matches!(pattern, [0, 1, 1, 2] | [2, 1, 1, 0] | [1, 0, 2, 1] | [1, 2, 0, 1]) => { (h, w) = (h - h % 2, w - w % 2); Layout::Bayer(pattern) }
        (6, 6) => Layout::XTrans,
        (4, 4) => return Err("This raw file has a 4x4 (quad) colour filter, which is not supported yet".into()),
        _ => return Err("This sensor's colour filter layout is not supported".into()),
    };
    let data = r.data.as_f32();
    let whites = r.whitelevel.as_vec();
    let mut cfa = Img::new(h, w, 1);
    let mut clip = vec![false; h * w];
    cfa.d.par_chunks_mut(w).zip(clip.par_chunks_mut(w)).enumerate().for_each(|(y, (o, k))| {
        let row = &data[(area.y() + y) * r.width + area.x()..][..w];
        for x in 0..w {
            let (b, t) = (r.blacklevel.level(area.y() + y, area.x() + x, 0, area), whites[colour(y, x).min(whites.len() - 1)]);
            o[x] = (row[x] - b) / (t as f32 - b).max(1.0);
            k[x] = row[x] >= t as f32 * 0.995;
        }
    });
    Ok((cfa, clip, layout))
}

/// Full RGB of an X-Trans mosaic. wb: the gains under which greys are equal; the demosaic compares channels, so they go on before it, and
/// like the Bayer one it works on square roots (0.4 dB closer to the truth, 0.75 dB on the hardest pixels).
fn xtrans(r: &RawImage, area: Rect, mut cfa: Img, wb: [f32; 3]) -> Result<Img, String> {
    let rawler::rawimage::RawPhotometricInterpretation::Cfa(cfg) = &r.photometric else { return Err("This raw file has no colour mosaic".into()) };
    let cf = cfg.cfa.clone().shift(area.x(), area.y());
    let (h, w, g) = (cfa.h, cfa.w, wb);
    cfa.d.par_chunks_mut(w).enumerate().for_each(|(y, o)| o.iter_mut().enumerate().for_each(|(x, v)| *v = demosaic::root(*v * g[cf.color_at(y, x).min(2)])));
    let out = XTransMarkesteijnDemosaic::new_pass_1().demosaic(ImageRegion::new(&cfa.d, w, h, 1, whole(w, h)), &cf, &cfg.colors).map_err(fail)?;
    let ig = g.map(|v| 1.0 / v);
    let mut o = Img::new(h, w, 3);
    o.d.par_chunks_exact_mut(3).zip(&out.data).for_each(|(o, p)| (0..3).for_each(|c| o[c] = demosaic::square(p[c]) * ig[c]));
    Ok(o)
}

/// The gains that bring the middle brightness of each colour to the same level. A demosaic needs colours that rise and fall together; on film
/// that is the film's own balance: behind a negative's orange mask the camera's white balance leaves blue ten times darker than green,
/// and green detail would spill into it.
fn balance(cfa: &Img, colour: impl Fn(usize, usize) -> usize) -> [f32; 3] {
    let mut v: [Vec<f32>; 3] = Default::default();
    // every 5th site of every 5th row meets all colours of both kinds of mosaic
    for y in (0..cfa.h).step_by(5) { for x in (0..cfa.w).step_by(5) { v[colour(y, x).min(2)].push(cfa.d[y * cfa.w + x]) } }
    v.map(|mut v| {
        if v.is_empty() { return 1.0 }
        let k = v.len() / 2;
        0.18 / v.select_nth_unstable_by(k, f32::total_cmp).1.max(1e-4)
    })
}

/// A raw file as the camera's own numbers, for measuring: no white balance, no colour matrix, no lens correction. Black is 0, white is 1.
pub struct Native {
    pub make: String,
    pub model: String,
    pub iso: Option<u32>,
    pub exposure_s: Option<f64>,
    /// Turned as the camera was held.
    pub rgb: Img,
    /// The same without noise reduction, when that was asked for.
    pub noisy: Option<Img>,
    pub clipped_pct: f64,
    pub noise: Option<noise::Noise>,
}

pub fn native(path: &Path, net: Option<&crate::denoise::Net>) -> Result<Native, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("The file could not be read: {e}"))?;
    let o = open(bytes, path)?;
    let (cfa, clip, layout) = mosaic(&o.r, o.area)?;
    let clipped_pct = 100.0 * clip.iter().filter(|c| **c).count() as f64 / clip.len() as f64;
    let (mut noise, mut noisy) = (None, None);
    let rgb = match layout {
        Layout::Bayer(p) => {
            let wb = balance(&cfa, |y, x| p[y % 2 * 2 + x % 2] as usize);
            if let Some(net) = net {
                noise = noise::estimate(&cfa, p);
                noisy = noise.map(|n| {
                    let mut c = net.run(&cfa, p, n.a, n.b, 1.0);
                    c.d.par_iter_mut().zip(&cfa.d).zip(&clip).for_each(|((a, b), k)| if *k { *a = *b });
                    c
                });
            }
            let plain = demosaic::bayer(&cfa, p, wb);
            match noisy.take() { Some(c) => { noisy = Some(plain); demosaic::bayer(&c, p, wb) } None => plain }
        }
        Layout::XTrans => {
            let rawler::rawimage::RawPhotometricInterpretation::Cfa(g) = &o.r.photometric else { return Err("This raw file has no colour mosaic".into()) };
            let g = g.cfa.clone().shift(o.area.x(), o.area.y());
            let wb = balance(&cfa, |y, x| g.color_at(y, x));
            xtrans(&o.r, o.area, cfa, wb)?
        }
    };
    Ok(Native { make: o.info.make, model: o.info.model, iso: o.iso, exposure_s: o.exposure_s, rgb: rgb.rot90(o.turns), noisy: noisy.map(|n| n.rot90(o.turns)), clipped_pct, noise })
}

pub fn load(bytes: Vec<u8>, path: &Path, opt: &Options) -> Result<Scene, String> {
    let Opened { r, area, turns, info, capture, .. } = open(bytes, path)?;
    let (make, model) = (&info.make, &info.model);
    let whites = r.whitelevel.as_vec();
    let white = |c: usize| whites[c.min(whites.len() - 1)];
    let base = json!({"make": make, "model": model, "capture": capture, "raw": {"bits": (white(0) as f64 + 1.0).qlog2().ceil(), "white": white(0), "black": r.blacklevel.levels.iter().map(|v| v.as_f32()).collect::<Vec<_>>(), "matrix": r.camera_profiles.iter().map(|p| json!({"light": p.calibration_illuminant.iter().map(|i| format!("{i:?}")).collect::<Vec<_>>(), "m": p.color_matrix})).collect::<Vec<_>>()}});
    let with = |mut a: Value, b: Value| { a.as_object_mut().unwrap().extend(b.as_object().unwrap().clone()); a };

    if r.cpp >= 3 {
        return linear(&r, &r.data.as_f32(), area, turns, with(base, json!({"source_class": "raw-linear-dng"})));
    }
    let (m, wb, wb_src, light) = camera_to_xyz(&r).ok_or("There is no colour data for this camera yet")?;
    let (mut cfa, clip, layout) = mosaic(&r, area)?;
    let mut rep = with(base, json!({"source_class": "raw-camera", "colour": {"wb": wb, "wb_source": wb_src, "white_xy": light, "path": "camera matrix (XYZ D65)"}, "lens_correction": {"applied": false, "reason": "switched off"}}));
    let mut img = match layout {
        Layout::Bayer(pattern) => {
            if let Some(n) = noise::estimate(&cfa, pattern) {
                rep["noise"] = json!({"a": n.a, "b": n.b, "points": n.points});
                if let Some(net) = opt.denoiser {
                    rep["denoise"] = crate::auto_denoise(net, crate::is_phone(make), &mut cfa, pattern, n.a, n.b, &clip);
                }
            }
            demosaic::bayer(&cfa, pattern, wb.map(|v| v as f32))
        }
        Layout::XTrans => {
            rep["source_class"] = json!("raw-xtrans");
            rep["note"] = json!("X-Trans sensor: Markesteijn demosaic; the AI denoise needs a Bayer mosaic, so it stays off");
            xtrans(&r, area, cfa, wb.map(|v| v as f32))?
        }
    };
    let g = wb.map(|v| v as f32);
    img.each_px(|p| (0..3).for_each(|c| p[c] *= g[c]));
    if opt.lens {
        (img, rep["lens_correction"]) = lens::correct(img, &info);
    }
    color::matrix(&mut img, &mul(&XYZ_TO_BT2020, &m));
    neutral_clip(&mut img, &clip);
    rep["stats"] = stats(&img, Some(&clip));
    Ok(Scene { img: img.rot90(turns), report: rep })
}

/// Already demosaiced data, such as stacked phone DNGs: the DNG colour maths only.
fn linear(r: &RawImage, data: &[f32], area: Rect, turns: usize, mut rep: Value) -> Result<Scene, String> {
    let (h, w, cpp) = (area.height(), area.width(), r.cpp);
    let whites = r.whitelevel.as_vec();
    let mut img = Img::new(h, w, 3);
    img.d.par_chunks_mut(w * 3).enumerate().for_each(|(y, o)| {
        for x in 0..w {
            for c in 0..3 {
                let b = r.blacklevel.level(area.y() + y, area.x() + x, c, area);
                o[x * 3 + c] = (data[((area.y() + y) * r.width + area.x() + x) * cpp + c] - b) / (whites[c.min(whites.len() - 1)] - b).max(1e-6);
            }
        }
    });
    let (m, wb, src, light) = camera_to_xyz(r).ok_or("There is no colour data for this camera yet")?;
    let g = wb.map(|v| v as f32);
    img.each_px(|p| (0..3).for_each(|c| p[c] *= g[c]));
    color::matrix(&mut img, &mul(&XYZ_TO_BT2020, &m));
    rep["colour"] = json!({"wb": wb, "wb_source": src, "white_xy": light});
    rep["stats"] = stats(&img, None);
    Ok(Scene { img: img.rot90(turns), report: rep })
}
