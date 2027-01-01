//! Lens correction from the Lensfun database: vignetting, distortion and colour fringing, in linear camera RGB.
use cf_core::ops::remap_lanczos4;
use cf_core::Img;
use lensfun::{Camera, Database, Lens, Modifier};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::sync::OnceLock;

#[derive(Clone, Debug, Default)]
pub struct Info {
    pub make: String,
    pub model: String,
    pub lens: Option<String>,
    pub focal_mm: Option<f64>,
    pub focal_35mm: Option<f64>,
    pub fnumber: Option<f64>,
}

fn db() -> Option<&'static Database> {
    static DB: OnceLock<Option<Database>> = OnceLock::new();
    DB.get_or_init(|| Database::load_bundled().ok()).as_ref()
}

fn numbers(t: &str) -> Vec<f64> {
    let t = t.to_lowercase();
    let mut out = vec![];
    let mut cur = String::new();
    for c in t.chars().chain([' ']) {
        if c.is_ascii_digit() || (c == '.' && !cur.is_empty() && !cur.contains('.')) {
            cur.push(c);
        } else if !cur.is_empty() {
            out.extend(cur.trim_end_matches('.').parse::<f64>());
            cur.clear();
        }
    }
    out
}

fn words(t: &str) -> Vec<String> {
    t.to_lowercase().split(|c: char| !c.is_ascii_lowercase()).filter(|w| !w.is_empty()).map(String::from).collect()
}

/// When Lensfun does not know the body, or lists the lens under another name: the same maker's lens with the same focal
/// range and aperture (and the body's mount, where known), and only if exactly one fits.
fn by_name<'a>(db: &'a Database, make: &str, name: &str, mount: Option<&str>) -> Option<&'a Lens> {
    let mut want = numbers(name);
    want.truncate(3);
    if want.len() < 2 {
        return None;
    }
    let make = make.to_lowercase();
    let first = make.split_whitespace().next()?;
    let own = [first];
    let family: &[&str] = match first {
        "om" | "olympus" => &["olympus", "om system", "om digital"],
        "fujifilm" => &["fujifilm", "fujian"],
        "panasonic" => &["panasonic", "leica", "lumix"],
        "pentax" => &["pentax", "smc pentax", "hd pentax"],
        "ricoh" => &["pentax", "ricoh"],
        _ => &own,
    };
    let mut hits: Vec<&Lens> = db.lenses.iter().filter(|l| mount.map_or(true, |k| l.mounts.iter().any(|x| x.eq_ignore_ascii_case(k)))).filter(|l| { let m = l.maker.to_lowercase(); family.iter().any(|f| m.contains(f)) && numbers(&l.model).get(..want.len()) == Some(&want[..]) }).collect();
    if hits.len() > 1 {
        let w: Vec<String> = words(name).into_iter().filter(|w| w != "f" && w != "mm").collect();
        hits.retain(|l| { let m = words(&l.model); w.iter().all(|x| m.contains(x)) });
    }
    if hits.len() == 1 { Some(hits[0]) } else { None }
}

/// A wrong lens is worse than none: the file must name the lens, or the camera must have a fixed one.
fn identify(i: &Info) -> Result<(&'static Lens, f32), String> {
    let db = db().ok_or("the lens database could not be read")?;
    if i.make.is_empty() || i.model.is_empty() {
        return Err("no camera name in the file".into());
    }
    let focal = i.focal_mm.ok_or("no focal length in the file")?;
    let cam: Option<&Camera> = db.find_cameras(Some(&i.make), &i.model).first().copied();
    let lens = match (cam, &i.lens) {
        (Some(c), Some(n)) => db.find_lenses(Some(c), n).first().copied().or_else(|| by_name(db, &i.make, n, Some(&c.mount))),
        (Some(c), None) => { let f = db.find_lenses(Some(c), ""); if f.len() == 1 { Some(f[0]) } else { None } }
        (None, Some(n)) => by_name(db, &i.make, n, None),
        _ => None,
    }.ok_or_else(|| format!("lens not identified: {}", i.lens.as_deref().unwrap_or("not named in the file")))?;
    let crop = cam.map(|c| c.crop_factor).or(i.focal_35mm.map(|f| (f / focal) as f32)).unwrap_or(lens.crop_factor);
    Ok((lens, crop))
}

/// Lensfun's automatic scale: how much to enlarge so the corrected picture has no empty edges.
fn auto_scale(m: &Modifier, w: usize, h: usize, fringing: bool) -> f64 {
    let (cx, cy) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0);
    let (hw, hh) = (w as f64 / 2.0, h as f64 / 2.0);
    let a = hh.atan2(hw);
    use std::f64::consts::PI;
    let pts = [(0.0, hw), (a, hw.hypot(hh)), (PI / 2.0, hh), (PI - a, hw.hypot(hh)), (PI, hw), (PI + a, hw.hypot(hh)), (1.5 * PI, hh), (-a, hw.hypot(hh))];
    let mut best = 0.01f64;
    for (t, d) in pts {
        let at = |r: f64| { let mut p = [0f32; 2]; m.apply_geometry_distortion((cx + r * t.cos()) as f32, (cy + r * t.sin()) as f32, 1, 1, &mut p); (p[0] as f64 - cx).hypot(p[1] as f64 - cy) };
        // the radius whose source lies on the frame's edge, by secant steps
        let (mut r, step) = (d, d * 0.005);
        for _ in 0..40 {
            let e = at(r) - d;
            if e.abs() < 1e-3 {
                break;
            }
            let slope = (at(r + step) - at(r - step)) / (2.0 * step);
            if slope.abs() < 1e-3 {
                break;
            }
            r = (r - e / slope).clamp(0.3 * d, 3.0 * d);
        }
        best = best.max(d / r);
    }
    best * 1.001 * if fringing { 1.001 } else { 1.0 }
}

pub fn correct(mut img: Img, info: &Info) -> (Img, Value) {
    let (lens, crop) = match identify(info) {
        Ok(v) => v,
        Err(why) => return (img, json!({"applied": false, "reason": why})),
    };
    let (w, h) = (img.w, img.h);
    // the crate's text says `true` corrects; its code, like Lensfun's, corrects with `false`
    let mut m = Modifier::new(lens, info.focal_mm.unwrap() as f32, crop, w as u32, h as u32, false);
    let geo = m.enable_distortion_correction(lens);
    let tca = m.enable_tca_correction(lens);
    let ap = info.fnumber.map(|f| f as f32).unwrap_or(if lens.aperture_min > 0.0 { lens.aperture_min } else { 5.6 });
    let vig = m.enable_vignetting_correction(lens, ap, 1000.0);
    let name = format!("{} {}", lens.maker, lens.model);
    if vig {
        let s = img.stride();
        img.d.par_chunks_mut(s).enumerate().for_each(|(y, r)| { m.apply_color_modification_f32(r, 0.0, y as f32, w, 1, 3); });
    }
    if !geo && !tca {
        return (img, json!({"applied": vig, "lens": name, "vignetting": vig, "geometry": false}));
    }
    let k = if geo { 1.0 / auto_scale(&m, w, h, tca) } else { 1.0 };
    let (cx, cy) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0);
    let at = |c: usize, y: usize, x: usize| -> (f32, f32) {
        let mut p = [(cx + (x as f64 - cx) * k) as f32, (cy + (y as f64 - cy) * k) as f32];
        if geo {
            let q = p;
            m.apply_geometry_distortion(q[0], q[1], 1, 1, &mut p);
        }
        if tca {
            let mut q = [0f32; 6];
            m.apply_subpixel_distortion(p[0], p[1], 1, 1, &mut q);
            return (q[c * 2], q[c * 2 + 1]);
        }
        (p[0], p[1])
    };
    let mut moved: Vec<f32> = (0..h).step_by(16).flat_map(|y| (0..w).step_by(16).map(move |x| (y, x))).map(|(y, x)| { let (a, b) = at(1, y, x); (a - x as f32).abs().max((b - y as f32).abs()) }).collect();
    moved.sort_by(f32::total_cmp);
    for c in 0..3 {
        let p = remap_lanczos4(&img.plane(c), |y, x| at(c, y, x));
        img.set_plane(c, &p);
    }
    (img, json!({"applied": true, "lens": name, "vignetting": vig, "geometry": true, "largest_shift_px": moved[(moved.len() as f64 * 0.999) as usize]}))
}
