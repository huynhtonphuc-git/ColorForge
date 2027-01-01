//! Any raw file to CF-Scene: scene-linear BT.2020 (D65) f32, and a capture report.
pub mod camera;
pub mod demosaic;
pub mod denoise;
pub mod dng;
pub mod lens;
pub mod lj92;
pub mod noise;
pub mod restore;
pub mod tiff;

use cf_core::fast::Fast;
use cf_core::Img;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;

pub const RAW_EXT: &[&str] = &["dng", "cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "rwl", "pef", "3fr", "fff", "iiq", "srw", "x3f", "erf", "mrw", "kdc", "dcr"];
pub const RAW_ONLY: &str = "ColorForge takes raw files only for now: phone raw or camera raw (DNG, ARW, CR3, NEF, RAF...). JPEG and JPEG XL will come back in a later update.";

const PHONE_MAKES: &[&str] = &["xiaomi", "redmi", "samsung", "google", "apple", "huawei", "honor", "oneplus", "oppo", "vivo", "realme", "motorola", "sony mobile", "nothing", "htc", "lg", "hmd"];
/// Camera raws are denoised only below this signal-to-noise ratio at 18 % signal (`assumption`).
pub const CAMERA_AI_SNR: f64 = 30.0;

pub fn is_phone(make: &str) -> bool {
    let m = make.to_lowercase();
    PHONE_MAKES.iter().any(|p| m.starts_with(p))
}

/// Phones with a measured blur.
pub fn phone_profile(make: &str, model: &str) -> Option<&'static str> {
    let t = format!("{make} {model}").to_lowercase();
    (t.contains("turbo 4 pro") || t.contains("25053rt47c")).then_some("REDMI_TURBO4PRO")
}

/// Denoise strength from the photo's own noise: SNR 50 gives 0.40, SNR 10 gives 0.90. Returns (strength, SNR at 18 %).
pub fn denoise_strength(s: f64, o: f64) -> (f64, f64) {
    let snr = 0.18 / (s * 0.18 + o).max(1e-12).sqrt();
    let t = (50f64.qln() - snr.max(1e-3).qln()) / (50f64.qln() - 10f64.qln());
    (((0.40 + 0.50 * t).clamp(0.30, 0.95) * 1000.0).round() / 1000.0, (snr * 10.0).round() / 10.0)
}

pub struct Scene {
    pub img: Img,
    pub report: Value,
}

/// What to do on the way in.
pub struct Options<'a> {
    /// None: no denoise at all
    pub denoiser: Option<&'a denoise::Net>,
    pub lens: bool,
}

/// The one denoise rule: phone raws always, camera raws only when noisy. Changes the mosaic in place, returns the report entry.
pub(crate) fn auto_denoise(net: &denoise::Net, phone: bool, cfa: &mut Img, pattern: [u8; 4], s: f64, o: f64, clip: &[bool]) -> Value {
    let (strength, snr) = denoise_strength(s, o);
    if !phone && snr >= CAMERA_AI_SNR {
        return json!({"model": null, "strength": null, "snr18": snr, "rule": format!("camera raw, SNR {snr} at 18 %: clean enough, AI denoise stays off (switches on below {CAMERA_AI_SNR:.0})")});
    }
    let t = std::time::Instant::now();
    let out = net.run(cfa, pattern, s, o, strength);
    // the change in units of the photo's noise, as the record of what the network did
    let mut change: Vec<f32> = cfa.d.iter().zip(&out.d).step_by(97).map(|(&a, &b)| ((b - a).abs() as f64 / (s * a.max(0.0) as f64 + o).max(1e-12).sqrt()) as f32).collect();
    change.sort_by(f32::total_cmp);
    let q = |p: f64| change.get((p * change.len() as f64) as usize).copied().unwrap_or(0.0);
    let r = json!({"model": "PMRID (ECCV 2020, Apache-2.0)", "strength": strength, "snr18": snr, "lowfreq_sigma_px": denoise::KEEP_SIGMA, "change_sigma_median": q(0.5), "change_sigma_p99": q(0.99), "seconds": t.elapsed().as_secs_f64(),
        "rule": if phone { "phone raw: AI denoise always".to_string() } else { format!("camera raw, SNR {snr} at 18 %: noisy, AI denoise switched on (below {CAMERA_AI_SNR:.0})") }});
    // never touch clipped photosites
    cfa.d.par_iter_mut().zip(&out.d).zip(clip).for_each(|((a, b), c)| if !c { *a = *b });
    r
}

/// Clipped channels lose their ratio and would turn pink: blend to neutral at the brightest channel, as film would go clear there.
pub(crate) fn neutral_clip(img: &mut Img, clip: &[bool]) {
    use cf_core::ops::{gaussian, Border};
    if !clip.par_iter().any(|&c| c) {
        return;
    }
    let (h, w) = (img.h, img.w);
    let mut m = Img::new(h, w, 1);
    m.d.par_chunks_mut(w).enumerate().for_each(|(y, r)| {
        for (x, v) in r.iter_mut().enumerate() {
            let hit = (y.saturating_sub(1)..(y + 2).min(h)).any(|j| clip[j * w + x.saturating_sub(1)..j * w + (x + 2).min(w)].iter().any(|&c| c));
            *v = hit as u8 as f32;
        }
    });
    let m = gaussian(&m, 1.5, Border::Reflect101);
    img.d.par_chunks_exact_mut(3).zip(&m.d).for_each(|(p, &k)| {
        let t = p[0].max(p[1]).max(p[2]);
        p.iter_mut().for_each(|v| *v = (1.0 - k) * *v + k * t);
    });
}

pub(crate) fn stats(img: &Img, clip: Option<&[bool]>) -> Value {
    let n = (img.h * img.w) as f64;
    let neg = img.d.par_chunks_exact(3).filter(|p| p.iter().any(|&v| v < 0.0)).count() as f64;
    let pct = |v: f64| (v / n * 1e5).round() / 1e3;
    json!({"clipped_pixels_pct": clip.map(|c| pct(c.par_iter().filter(|v| **v).count() as f64)), "negative_values_pct": pct(neg)})
}

pub fn load(path: &Path, opt: &Options) -> Result<Scene, String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if !RAW_EXT.contains(&ext.as_str()) {
        return Err(RAW_ONLY.into());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("The file could not be read: {e}"))?;
    let mut s = match if ext == "dng" { dng::Dng::parse(&bytes) } else { None } {
        Some(d) => dng::load(&d, opt)?,
        None => camera::load(bytes, path, opt)?,
    };
    let (make, model) = (s.report["make"].as_str().unwrap_or("").to_string(), s.report["model"].as_str().unwrap_or("").to_string());
    s.report["file"] = json!(path.file_name().map(|f| f.to_string_lossy()));
    s.report["scene_estimated"] = json!(false);
    s.report["is_phone"] = json!(is_phone(&make));
    s.report["phone_profile"] = json!(phone_profile(&make, &model));
    Ok(s)
}

/// The routing that was applied, for the page and the export record.
pub fn plan(r: &Value) -> Value {
    let phone = r["is_phone"] == true;
    let kind = match r["source_class"].as_str().unwrap_or("") {
        "raw-linear-dng" => "stacked / linear phone raw",
        _ if phone => "phone single-frame raw",
        "raw-own" => "camera mosaic DNG",
        _ => "camera raw",
    };
    let d = &r["denoise"];
    json!({"kind": kind, "bits": r["raw"]["bits"], "is_phone": phone, "denoise": d["strength"], "denoise_rule": d["rule"], "denoise_model": d["model"], "lens": r["lens_correction"], "phone_blur_removal": r["phone_profile"], "ai_hdr_extension": null, "scene_estimated": r["scene_estimated"]})
}

/// The JPEG preview inside a DNG (or other TIFF-style raw), largest first choice, with the file's orientation tag.
pub fn dng_preview(data: &[u8]) -> Option<(&[u8], u32)> {
    use tiff::Tags;
    let t = tiff::Tiff::parse(data)?;
    let main = t.main()?;
    let turn = main.num(274).unwrap_or(1.0) as u32;
    let subs = main.nums(330).unwrap_or_default();
    let jpeg = |d: &tiff::Ifd| -> Option<&[u8]> {
        if !matches!(d.num(259)? as u32, 6 | 7) || d.num(262) == Some(32803.0) { return None }
        let (o, n) = (d.nums(273)?, d.nums(279)?);
        if o.len() != 1 { return None }
        let (o, n) = (o[0] as usize, n[0] as usize);
        data.get(o..o.checked_add(n)?).filter(|b| b.starts_with(&[0xff, 0xd8]))
    };
    let all = subs.iter().filter_map(|&o| t.ifd(o as usize)).chain([main]);
    all.filter_map(|d| jpeg(&d)).max_by_key(|b| b.len()).map(|b| (b, turn))
}
