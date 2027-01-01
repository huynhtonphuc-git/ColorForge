//! Phone DNG with a 2x2 Bayer mosaic in lossless-JPEG tiles: own decoder, gain maps, noise profile and the DNG colour maths.
//! Vendor look tables and tone curves are ignored on purpose.
use cf_core::fast::Fast;
use crate::tiff::{Ifd, Tags, Tiff};
use crate::{demosaic, lj92, neutral_clip, stats, Options, Scene};
use cf_core::color::{self, bradford, diag, inv, mul, D50, D65, M3, V3, XYZ_TO_BT2020};
use cf_core::ops::remap_lanczos4;
use cf_core::Img;
use rayon::prelude::*;
use serde_json::{json, Value};

pub struct Dng<'a> {
    pub tags: Ifd,
    exif: Ifd,
    data: &'a [u8],
}

const IDENT: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl Dng<'_> {
    /// None if the file is not of this kind.
    pub fn parse(data: &[u8]) -> Option<Dng<'_>> {
        let t = Tiff::parse(data)?;
        let tags = t.main()?;
        let ok = tags.num(262)? == 32803.0 && tags.num(259)? == 7.0 && tags.contains_key(&324) && tags.bytes(33422)?.len() == 4 && tags.contains_key(&50721) && tags.contains_key(&50728);
        let exif = tags.num(34665).and_then(|o| t.ifd(o as usize)).unwrap_or_default();
        ok.then_some(Dng { tags, exif, data })
    }

    fn cfa(&self) -> Result<(usize, usize, Vec<u16>), String> {
        let g = |t: u16| self.tags.num(t).map(|v| v as usize).filter(|&v| v > 0).ok_or(format!("DNG tag {t} is missing"));
        let (w, h, tw, th) = (g(256)?, g(257)?, g(322)?, g(323)?);
        let (off, len) = (self.tags.nums(324).unwrap_or_default(), self.tags.nums(325).unwrap_or_default());
        let nx = w.div_ceil(tw);
        if off.len() < nx * h.div_ceil(th) || len.len() < off.len() {
            return Err("The DNG's tile list is incomplete".into());
        }
        let tiles: Vec<lj92::Tile> = off.par_iter().zip(&len).map(|(&o, &n)| {
            let (o, n) = (o as usize, n as usize);
            lj92::decode(self.data.get(o..o + n).ok_or("The DNG is cut short")?)
        }).collect::<Result<_, String>>()?;
        if tiles.iter().any(|t| t.h < th.min(h) || t.w < tw.min(w)) {
            return Err("The DNG's tiles have the wrong size".into());
        }
        let mut d = vec![0u16; h * w];
        d.par_chunks_mut(w).enumerate().for_each(|(y, r)| {
            for (i, o) in r.chunks_mut(tw).enumerate() {
                let t = &tiles[y / th * nx + i];
                o.copy_from_slice(&t.d[y % th * t.w..][..o.len()]);
            }
        });
        Ok((h, w, d))
    }
}

struct GainMap {
    area: [usize; 4],
    pitch: [usize; 2],
    spacing: [f64; 2],
    origin: [f64; 2],
    v: usize,
    h: usize,
    g: Vec<f64>,
}

enum Op {
    Gain(GainMap),
    /// six coefficients per plane, and the centre
    Warp(Vec<f64>, [f64; 2]),
    Vignette([f64; 5], [f64; 2]),
}

fn opcodes(b: &[u8]) -> Option<Vec<Op>> {
    let u = |o: usize| b.get(o..o + 4).map(|v| u32::from_be_bytes(v.try_into().unwrap()) as usize);
    let f = |o: usize| b.get(o..o + 8).map(|v| f64::from_be_bytes(v.try_into().unwrap()));
    let mut o = 4;
    let mut out = vec![];
    for _ in 0..u(0)? {
        let (id, size, p) = (u(o)?, u(o + 12)?, o + 16);
        match id {
            9 => {
                let (v, h, mp) = (u(p + 32)?, u(p + 36)?, u(p + 72)?.max(1));
                let g = (0..v * h).map(|i| b.get(p + 76 + 4 * i * mp..).and_then(|s| s.get(..4)).map(|s| f32::from_be_bytes(s.try_into().unwrap()) as f64)).collect::<Option<Vec<_>>>()?;
                if v > 0 && h > 0 {
                    out.push(Op::Gain(GainMap { area: [u(p)?, u(p + 4)?, u(p + 8)?, u(p + 12)?], pitch: [u(p + 24)?.max(1), u(p + 28)?.max(1)], spacing: [f(p + 40)?, f(p + 48)?], origin: [f(p + 56)?, f(p + 64)?], v, h, g }));
                }
            }
            1 => {
                let n = u(p)? * 6;
                let v = (0..n + 2).map(|i| f(p + 4 + 8 * i)).collect::<Option<Vec<_>>>()?;
                out.push(Op::Warp(v[..n].to_vec(), [v[n], v[n + 1]]));
            }
            3 => {
                let v = (0..7).map(|i| f(p + 8 * i)).collect::<Option<Vec<_>>>()?;
                out.push(Op::Vignette([v[0], v[1], v[2], v[3], v[4]], [v[5], v[6]]));
            }
            _ => {}
        }
        o = p + size;
    }
    Some(out)
}

fn apply_gain(img: &mut Img, m: &GainMap) {
    let (h, w) = (img.h, img.w);
    let pos = |i: usize, n: usize, a: usize, len: usize| {
        let t = (((i as f64 + 0.5) / n as f64 - m.origin[a]) / m.spacing[a]).clamp(0.0, (len - 1) as f64);
        let k = (t as usize).min(len.saturating_sub(2));
        (k, (k + 1).min(len - 1), t - k as f64)
    };
    let [t, l, b, r] = m.area;
    img.d.par_chunks_mut(w).enumerate().take(b.min(h)).skip(t).filter(|(y, _)| (y - t) % m.pitch[0] == 0).for_each(|(y, row)| {
        let (y0, y1, fy) = pos(y, h, 0, m.v);
        for x in (l..r.min(w)).step_by(m.pitch[1]) {
            let (x0, x1, fx) = pos(x, w, 1, m.h);
            let g = |y: usize, x: usize| m.g[y * m.h + x];
            row[x] *= ((1.0 - fy) * ((1.0 - fx) * g(y0, x0) + fx * g(y0, x1)) + fy * ((1.0 - fx) * g(y1, x0) + fx * g(y1, x1))) as f32;
        }
    });
}

/// The DNG's own lens correction (OpcodeList3): vignetting, then geometry. Radius 1 is the corner farthest from the centre.
fn lens_opcodes(mut img: Img, ops: &[Op]) -> (Img, Value) {
    let ident = |c: &[f64]| (c[0] - 1.0).abs() < 1e-9 && c[1..].iter().all(|&v| v == 0.0);
    let (w1, h1) = ((img.w - 1) as f64, (img.h - 1) as f64);
    let centre = |c: &[f64; 2]| { let (x, y) = (c[0] * w1, c[1] * h1); (x, y, x.max(w1 - x).qhypot(y.max(h1 - y))) };
    let (mut vig, mut geo) = (false, false);
    for o in ops {
        if let Op::Vignette(k, c) = o {
            if k.iter().any(|&v| v != 0.0) {
                let (cx, cy, m) = centre(c);
                let s = img.stride();
                img.d.par_chunks_mut(s).enumerate().for_each(|(y, r)| {
                    for (x, p) in r.chunks_exact_mut(3).enumerate() {
                        let r2 = ((x as f64 - cx) / m).powi(2) + ((y as f64 - cy) / m).powi(2);
                        let g = (1.0 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * k[4]))))) as f32;
                        p.iter_mut().for_each(|v| *v *= g);
                    }
                });
                vig = true;
            }
        }
    }
    for o in ops {
        if let Op::Warp(k, c) = o {
            if k.len() >= 6 && !k.chunks_exact(6).all(ident) {
                let (cx, cy, m) = centre(c);
                img = remap_lanczos4(&img, |y, x| {
                    let (dx, dy) = ((x as f64 - cx) / m, (y as f64 - cy) / m);
                    let r2 = dx * dx + dy * dy;
                    std::array::from_fn::<_, 3, _>(|p| {
                        let k = &k[6 * p.min(k.len() / 6 - 1)..][..6];
                        let f = k[0] + r2 * (k[1] + r2 * (k[2] + r2 * k[3]));
                        [cx + m * (f * dx + k[4] * 2.0 * dx * dy + k[5] * (r2 + 2.0 * dx * dx)), cy + m * (f * dy + k[5] * 2.0 * dx * dy + k[4] * (r2 + 2.0 * dy * dy))]
                    })
                });
                geo = true;
            }
        }
    }
    let why = if vig || geo { Value::Null } else if ops.iter().any(|o| !matches!(o, Op::Gain(_))) { json!("the file's lens data says there is nothing to correct") } else { json!("no lens data in the file") };
    (img, json!({"applied": vig || geo, "source": "DNG OpcodeList3", "vignetting": vig, "geometry": geo, "reason": why}))
}

fn cct_of_illuminant(v: f64) -> f64 {
    match v as u32 { 17 => 2856.0, 18 => 4874.0, 19 => 6774.0, 20 => 5503.0, 22 => 7504.0, 23 => 4000.0, 24 => 3400.0, _ => 6504.0 }
}

/// White-balanced camera matrix to XYZ D50 by the DNG specification, and its report.
pub fn camera_to_xyz_d50(t: &Ifd) -> Result<(M3, Value), String> {
    let m3 = |id: u16| t.nums(id).filter(|v| v.len() == 9).map(|v| -> M3 { std::array::from_fn(|i| std::array::from_fn(|j| v[i * 3 + j])) });
    let (t1, t2) = (t.num(50778).map_or(6504.0, cct_of_illuminant), t.num(50779).map_or(2856.0, cct_of_illuminant));
    let cm1 = m3(50721).ok_or("The DNG has no colour matrix")?;
    let cm2 = m3(50722).unwrap_or(cm1);
    let cc1 = m3(50723).unwrap_or(IDENT);
    let cc2 = m3(50724).unwrap_or(cc1);
    let v3 = |id: u16| t.nums(id).filter(|v| v.len() == 3).map(|v| [v[0], v[1], v[2]]);
    let ab = diag(v3(50727).unwrap_or([1.0; 3]));
    let neutral: V3 = v3(50728).ok_or("The DNG has no white balance")?;
    let mix = |a: &M3, b: &M3, cct: f64| -> M3 {
        let w = if t1 == t2 { 1.0 } else { ((1.0 / cct - 1.0 / t2) / (1.0 / t1 - 1.0 / t2)).clamp(0.0, 1.0) };
        std::array::from_fn(|i| std::array::from_fn(|j| w * a[i][j] + (1.0 - w) * b[i][j]))
    };
    let (mut cct, mut xy) = (5000.0, [0.0; 2]);
    for _ in 0..30 {
        // the white point consistent with the file's white balance
        let xyz = color::apply(&inv(&mul(&mul(&ab, &mix(&cc1, &cc2, cct)), &mix(&cm1, &cm2, cct))), neutral);
        let s: f64 = xyz.iter().sum();
        xy = [xyz[0] / s, xyz[1] / s];
        let n = (xy[0] - 0.3320) / (0.1858 - xy[1]); // McCamy
        let new = (449.0 * n.powi(3) + 3525.0 * n * n + 6823.3 * n + 5520.33).clamp(2000.0, 12000.0);
        if (new - cct).abs() < 0.5 {
            break;
        }
        cct = new;
    }
    let cam = mul(&ab, &mix(&cc1, &cc2, cct));
    let (m, path) = match m3(50964) {
        Some(f1) => {
            let r = color::apply(&inv(&cam), neutral);
            (mul(&mul(&mix(&f1, &m3(50965).unwrap_or(f1), cct), &diag(r.map(|v| 1.0 / v))), &inv(&cam)), "ForwardMatrix")
        }
        None => (inv(&mul(&cam, &mix(&cm1, &cm2, cct))), "ColorMatrix"),
    };
    Ok((m, json!({"cct_K": cct.round(), "white_xy": xy, "neutral": neutral, "matrix_path": path})))
}

/// Quarter turns for an EXIF orientation.
pub(crate) fn turns(orientation: f64) -> usize {
    match orientation as u32 { 6 => 3, 8 => 1, 3 => 2, _ => 0 }
}

pub fn load(f: &Dng, opt: &Options) -> Result<Scene, String> {
    let (h, w, cfa) = f.cfa()?;
    let t = &f.tags;
    let p = t.bytes(33422).unwrap();
    let pattern = [p[0], p[1], p[2], p[3]];
    if !matches!(pattern, [0, 1, 1, 2] | [2, 1, 1, 0] | [1, 0, 2, 1] | [1, 2, 0, 1]) || h % 2 + w % 2 > 0 {
        return Err("This DNG's colour filter layout is not supported".into());
    }
    let bl = t.nums(50714).unwrap_or(vec![0.0]);
    let black: [f64; 4] = if bl.len() == 4 { [bl[0], bl[1], bl[2], bl[3]] } else { [bl[0]; 4] };
    let white = t.num(50717).unwrap_or(65535.0);
    let clip: Vec<bool> = cfa.par_iter().map(|&v| v as f64 >= white - 1.0).collect();
    let mut lin = Img { h, w, c: 1, d: cfa.par_iter().enumerate().map(|(i, &v)| { let b = black[(i / w % 2) * 2 + i % w % 2]; ((v as f64 - b) / (white - b)) as f32 }).collect() };
    drop(cfa);
    let ops = |id: u16| t.bytes(id).and_then(|b| opcodes(&b)).unwrap_or_default();
    let make = t.text(271).unwrap_or_default();
    let mut dn = Value::Null;
    // the noise model holds on the raw mosaic, before the lens-shading gain
    if let (Some(net), Some(n)) = (opt.denoiser, t.nums(51041).filter(|n| n.len() >= 2)) {
        let (s, o) = if n.len() >= 6 { (n[2], n[3]) } else { (n[0], n[1]) };
        dn = crate::auto_denoise(net, crate::is_phone(&make), &mut lin, pattern, s, o, &clip);
    }
    for o in ops(51009) {
        if let Op::Gain(m) = o {
            apply_gain(&mut lin, &m);
        }
    }
    let wb = t.nums(50728).filter(|n| n.len() == 3 && n.iter().all(|v| *v > 0.0)).map_or([1.0; 3], |n| {
        let top = n.iter().copied().fold(0.0, f64::max);
        [n[0], n[1], n[2]].map(|v| (top / v) as f32)
    });
    let mut img = demosaic::bayer(&lin, pattern, wb);
    drop(lin);
    let mut lens = json!({"applied": false, "reason": "switched off"});
    if opt.lens {
        (img, lens) = lens_opcodes(img, &ops(51022));
    }
    let (m, col) = camera_to_xyz_d50(t)?;
    color::matrix(&mut img, &mul(&mul(&XYZ_TO_BT2020, &bradford(D50, D65)), &m));
    neutral_clip(&mut img, &clip);
    let st = stats(&img, Some(&clip));
    if let (Some(o), Some(s)) = (t.nums(50719).filter(|v| v.len() == 2), t.nums(50720).filter(|v| v.len() == 2)) {
        let (x, y) = ((o[0] as usize).min(w - 1), (o[1] as usize).min(h - 1));
        img = img.crop(y, x, (s[1] as usize).clamp(1, h - y), (s[0] as usize).clamp(1, w - x));
    }
    let mut img = img.rot90(turns(t.num(274).unwrap_or(1.0)));
    let be = t.num(50730).unwrap_or(0.0);
    if be != 0.0 {
        let g = cf_core::fast::wide::exp2(be) as f32;
        img.d.par_iter_mut().for_each(|v| *v *= g);
    }
    let e = |id: u16| f.exif.num(id).or(t.num(id));
    let report = json!({"make": make, "model": t.text(272), "software": t.text(305), "source_class": "raw-own", "colour": col, "denoise": dn, "lens_correction": lens, "stats": st,
        "capture": {"exposure_s": e(33434), "fnumber": e(33437), "iso": e(34855), "focal_mm": e(37386)},
        "raw": {"kind": "mosaic CFA", "bits": (white + 1.0).qlog2().ceil(), "white": white, "black": black.iter().sum::<f64>() / 4.0, "baseline_exposure": be}});
    Ok(Scene { img, report })
}
