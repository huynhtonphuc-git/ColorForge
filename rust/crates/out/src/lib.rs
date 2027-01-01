//! Display P3 file writers: JPEG, HDR JPEG with a gain map, lossless JPEG XL, linear DNG.
use cf_core::color::{self, apply, bradford, inv, mul, M3, V3};
use cf_core::{ops, Img};
use rayon::prelude::*;
use std::sync::OnceLock;

pub const SRGB: [[f64; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
pub const P3: [[f64; 2]; 3] = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];

fn oetf(x: f64) -> f64 {
    if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn eotf(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn quantised(x: f32) -> usize {
    (x.clamp(0.0, 1.0) * 65535.0 + 0.5) as usize
}

/// Linear 0..1 to sRGB-coded 8-bit.
pub fn encode8(x: &Img) -> Vec<u8> {
    static T: OnceLock<Vec<u8>> = OnceLock::new();
    let t = T.get_or_init(|| (0..65536).map(|i| (oetf(i as f64 / 65535.0) * 255.0).round() as u8).collect());
    x.d.par_iter().map(|&v| t[quantised(v)]).collect()
}

/// A small ICC v2 display profile: the primaries adapted to D50 and the sRGB curve.
pub fn icc_profile(prim: &[[f64; 2]; 3], desc: &str) -> Vec<u8> {
    let m = color::rgb_to_xyz(prim);
    let w50 = [0.9642, 1.0, 0.8249];
    let m50 = mul(&bradford(apply(&m, [1.0; 3]), w50), &m);
    let s15 = |v: f64| ((v * 65536.0).round_ties_even() as i32).to_be_bytes();
    let xyz = |v: V3| [&b"XYZ \0\0\0\0"[..], &s15(v[0]), &s15(v[1]), &s15(v[2])].concat();
    let col = |i: usize| xyz([m50[0][i], m50[1][i], m50[2][i]]);
    let mut curve = b"curv\0\0\0\0\0\0\x04\0".to_vec();
    (0..1024).for_each(|i| curve.extend(((eotf(i as f64 / 1023.0) * 65535.0).round_ties_even() as u16).to_be_bytes()));
    let text = [&b"desc\0\0\0\0"[..], &(desc.len() as u32 + 1).to_be_bytes(), desc.as_bytes(), &[0; 80]].concat();
    let tags: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"desc", text), (b"wtpt", xyz(w50)), (b"rXYZ", col(0)), (b"gXYZ", col(1)), (b"bXYZ", col(2)),
        (b"rTRC", curve.clone()), (b"gTRC", curve.clone()), (b"bTRC", curve), (b"cprt", b"text\0\0\0\0Public domain (ColorForge)\0".to_vec())];
    let start = 128 + 4 + 12 * tags.len();
    let (mut table, mut data) = (vec![], vec![]);
    for (sig, body) in &tags {
        while (start + data.len()) % 4 != 0 { data.push(0) }
        table.extend_from_slice(*sig);
        table.extend(((start + data.len()) as u32).to_be_bytes());
        table.extend((body.len() as u32).to_be_bytes());
        data.extend(body);
    }
    let mut h = vec![0u8; 128];
    h[..4].copy_from_slice(&((start + data.len()) as u32).to_be_bytes());
    for (at, s) in [(4, b"none"), (8, b"\x02\x10\0\0"), (12, b"mntr"), (16, b"RGB "), (20, b"XYZ "), (36, b"acsp"), (40, b"MSFT"), (48, b"none"), (52, b"none"), (80, b"none")] {
        h[at..at + 4].copy_from_slice(s);
    }
    w50.iter().enumerate().for_each(|(i, &v)| h[68 + i * 4..72 + i * 4].copy_from_slice(&s15(v)));
    [h, (tags.len() as u32).to_be_bytes().to_vec(), table, data].concat()
}

/// The profile every exported picture carries.
pub fn p3_icc() -> &'static [u8] {
    static P: OnceLock<Vec<u8>> = OnceLock::new();
    P.get_or_init(|| icc_profile(&P3, "ColorForge Display P3"))
}

fn jpeg8(px: &[u8], h: usize, w: usize, quality: u8, icc: Option<&[u8]>) -> Result<Vec<u8>, String> {
    use jpeg_encoder::*;
    let side = |v: usize| u16::try_from(v).map_err(|_| "JPEG files hold at most 65535 pixels a side".to_string());
    let mut out = vec![];
    let mut e = Encoder::new(&mut out, quality);
    // full colour resolution always: film grain is fine colour detail
    e.set_sampling_factor(SamplingFactor::F_1_1);
    if let Some(p) = icc { e.add_icc_profile(p).map_err(|e| e.to_string())? }
    e.encode(px, side(w)?, side(h)?, ColorType::Rgb).map_err(|e| e.to_string())?;
    Ok(out)
}

/// An 8-bit sRGB picture as it is.
pub fn srgb_jpeg(px: &[u8], h: usize, w: usize, quality: u8) -> Result<Vec<u8>, String> {
    jpeg8(px, h, w, quality, None)
}

fn to16(v: f32) -> u16 { (v.clamp(0.0, 1.0) * 65535.0).round() as u16 }

/// 16-bit PNG of an sRGB-coded 0..1 picture.
pub fn srgb_png(x: &Img) -> Result<Vec<u8>, String> {
    let mut out = vec![];
    let mut e = png::Encoder::new(&mut out, x.w as u32, x.h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Sixteen);
    e.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let px: Vec<u8> = x.d.par_iter().with_min_len(4096).flat_map_iter(|&v| to16(v).to_be_bytes()).collect();
    e.write_header().and_then(|mut f| f.write_image_data(&px)).map_err(|e| e.to_string())?;
    Ok(out)
}

/// 16-bit TIFF of an sRGB-coded 0..1 picture.
pub fn srgb_tiff(x: &Img) -> Vec<u8> {
    tiff16(x, icc_profile(&SRGB, "ColorForge sRGB"), to16)
}

/// Linear 0..1 RGB to a JPEG with the sRGB curve. No profile means sRGB.
pub fn jpeg(x: &Img, quality: u8, icc: Option<&[u8]>) -> Result<Vec<u8>, String> {
    jpeg8(&encode8(x), x.h, x.w, quality, icc)
}

/// 16-bit lossless JPEG XL in Display P3. Lossless because lossy modes smear film grain.
pub fn jxl(x: &Img) -> Result<Vec<u8>, String> {
    let px: Vec<u16> = x.d.par_iter().map(|&v| (oetf(v.clamp(0.0, 1.0) as f64) * 65535.0 + 0.5) as u16).collect();
    let cfg = jixel::EncodeConfig::default().with_lossless(true).with_speed(jixel::Speed::Fast).with_color_encoding(jixel::ColorEncoding::display_p3()).with_num_threads(rayon::current_num_threads());
    jixel::encode_image_16bit(&px, x.w, x.h, &cfg).map_err(|e| format!("{e:?}"))
}

/// Ultra HDR / ISO 21496-1 JPEG: an ordinary Display P3 picture, and a gain map that turns it into the HDR one on screens that can show it.
/// Both images linear Display P3; 1.0 is SDR white.
pub fn hdr_jpeg(sdr: &Img, hdr: &Img, quality: u8) -> Result<Vec<u8>, String> {
    const OFF: f32 = 1.0 / 64.0;
    assert_eq!((sdr.h, sdr.w), (hdr.h, hdr.w));
    let base = encode8(sdr);
    // measured against the 8-bit picture that is really stored
    let back: Vec<f32> = (0..256).map(|i| eotf(i as f64 / 255.0) as f32).collect();
    let gain: Vec<f32> = hdr.d.par_iter().zip(&base).map(|(&h, &s)| ((h.clamp(0.0, 64.0) + OFF) / (back[s as usize] + OFF)).log2()).collect();
    // one range for all three channels; the last 0.01 % on either side may clip
    let (lo, hi) = (ops::percentile(&gain, 0.01).min(0.0) as f32, ops::percentile(&gain, 99.99).max(0.05) as f32);
    let map: Vec<u8> = gain.par_iter().map(|g| ((g - lo) / (hi - lo) * 255.0).round().clamp(0.0, 255.0) as u8).collect();
    let mut m = ultrahdr_rs::GainMapMetadata::default();
    m.gain_map_min = [lo as f64; 3];
    m.gain_map_max = [hi as f64; 3];
    m.base_offset = [OFF as f64; 3];
    m.alternate_offset = [OFF as f64; 3];
    m.alternate_hdr_headroom = hi as f64;
    let (b, g) = rayon::join(|| jpeg8(&base, sdr.h, sdr.w, quality, None), || jpeg8(&map, sdr.h, sdr.w, quality, None));
    ultrahdr_rs::encode_ultrahdr(&b?, &g?, &m, ultrahdr_rs::ColorGamut::DisplayP3).map_err(|e| e.to_string())
}

/// 16-bit linear DNG in Display P3, the film's look baked in. Values may exceed SDR white: the peak is scaled to the white level and
/// BaselineExposure restores it. Its tone curve is a straight line, so raw converters add none of their own.
pub fn linear_dng(x: &Img, model: &str) -> Vec<u8> {
    let top: Vec<f32> = x.d.par_chunks_exact(3).map(|p| p[0].max(p[1]).max(p[2])).collect();
    let peak = ops::percentile(&top, 99.99).max(1.0);
    let m = color::rgb_to_xyz(&P3);
    let fm = mul(&bradford(apply(&m, [1.0; 3]), [0.96422, 1.0, 0.82521]), &m);
    let srat = |m: &M3| -> Vec<u8> { m.iter().flatten().flat_map(|v| [(v * 10000.0).round() as i32, 10000]).flat_map(i32::to_le_bytes).collect() };
    let long = |v: u32| v.to_le_bytes().to_vec();
    let short = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let text = |s: &str| [s.as_bytes(), &[0]].concat();
    let be = (peak.log2() * 10000.0).round() as i32;
    let size = (x.h * x.w * 6) as u32;
    // tag, type, count, value
    let tags: Vec<Tag> = vec![
        (254, 4, 1, long(0)), (256, 4, 1, long(x.w as u32)), (257, 4, 1, long(x.h as u32)), (258, 3, 3, short(&[16; 3])), (259, 3, 1, short(&[1])), (262, 3, 1, short(&[34892])),
        (271, 2, 0, text("ColorForge")), (272, 2, 0, text(model)), (273, 4, 1, long(0)), (274, 3, 1, short(&[1])), (277, 3, 1, short(&[3])), (278, 4, 1, long(x.h as u32)), (279, 4, 1, long(size)), (284, 3, 1, short(&[1])),
        (305, 2, 0, text(concat!("ColorForge ", env!("CARGO_PKG_VERSION")))), (50706, 1, 4, vec![1, 4, 0, 0]), (50707, 1, 4, vec![1, 1, 0, 0]), (50708, 2, 0, text(&format!("ColorForge {model}"))), (50717, 4, 1, long(65535)),
        (50721, 10, 9, srat(&inv(&m))), (50728, 5, 3, [1u32; 6].iter().flat_map(|v| v.to_le_bytes()).collect()), (50730, 10, 1, [be, 10000].iter().flat_map(|v| v.to_le_bytes()).collect()), (50778, 3, 1, short(&[21])),
        (50940, 11, 4, [0f32, 0.0, 1.0, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect()), (50964, 10, 9, srat(&fm)),
    ];
    let k = 1.0 / peak as f32;
    tiff_file(tags, x.d.par_iter().flat_map_iter(move |&v| (((v * k).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).to_le_bytes()))
}

type Tag = (u16, u16, u32, Vec<u8>);

/// A TIFF file with one uncompressed picture. Tags rise in number; 273 (where the pixels start) is filled in here.
fn tiff_file(mut tags: Vec<Tag>, px: impl ParallelIterator<Item = u8>) -> Vec<u8> {
    tags.iter_mut().filter(|t| t.1 == 2).for_each(|t| t.2 = t.3.len() as u32);
    let mut extra_at = 8 + 2 + 12 * tags.len() + 4;
    let extra: usize = tags.iter().filter(|t| t.3.len() > 4).map(|t| t.3.len().next_multiple_of(2)).sum();
    let pixels = (extra_at + extra).next_multiple_of(4);
    tags.iter_mut().find(|t| t.0 == 273).unwrap().3 = (pixels as u32).to_le_bytes().to_vec();
    let mut out = b"II*\0\x08\0\0\0".to_vec();
    out.extend((tags.len() as u16).to_le_bytes());
    let mut tail = vec![];
    for (id, kind, n, v) in &tags {
        out.extend(id.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend(n.to_le_bytes());
        if v.len() > 4 {
            out.extend((extra_at as u32).to_le_bytes());
            tail.extend(v);
            if v.len() % 2 == 1 { tail.push(0) }
            extra_at += v.len().next_multiple_of(2);
        } else {
            out.extend(v);
            out.extend(std::iter::repeat_n(0, 4 - v.len()));
        }
    }
    out.extend([0; 4]);
    out.extend(tail);
    out.resize(pixels, 0);
    out.par_extend(px);
    out
}

/// 16-bit TIFF in Display P3 with the sRGB curve, for printing and archiving.
pub fn tiff(x: &Img) -> Vec<u8> {
    tiff16(x, p3_icc().to_vec(), |v| (oetf(v.clamp(0.0, 1.0) as f64) * 65535.0 + 0.5) as u16)
}

fn tiff16(x: &Img, icc: Vec<u8>, code: impl Fn(f32) -> u16 + Sync + Send) -> Vec<u8> {
    let long = |v: usize| (v as u32).to_le_bytes().to_vec();
    let short = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let text = concat!("ColorForge ", env!("CARGO_PKG_VERSION"), "\0");
    let dpi = [300u32, 1].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    tiff_file(vec![
        (254, 4, 1, long(0)), (256, 4, 1, long(x.w)), (257, 4, 1, long(x.h)), (258, 3, 3, short(&[16; 3])), (259, 3, 1, short(&[1])), (262, 3, 1, short(&[2])), (273, 4, 1, long(0)), (274, 3, 1, short(&[1])), (277, 3, 1, short(&[3])),
        (278, 4, 1, long(x.h)), (279, 4, 1, long(x.h * x.w * 6)), (282, 5, 1, dpi.clone()), (283, 5, 1, dpi), (284, 3, 1, short(&[1])), (296, 3, 1, short(&[2])), (305, 2, 0, text.into()), (34675, 7, icc.len() as u32, icc),
    ], x.d.par_iter().flat_map_iter(|&v| code(v).to_le_bytes()))
}

/// The photo without film, for comparison: a plain sRGB picture with a gentle highlight roll-off.
pub fn plain_jpeg(x: &Img, ev: f64, white: [f32; 3]) -> Result<Vec<u8>, String> {
    let (m, k) = (color::to32(&color::from_bt2020(&SRGB)), 2f64.powf(ev) as f32);
    let mut o = x.clone();
    o.each_px(|p| {
        let q = color::apply32(&m, [p[0] * k * white[0], p[1] * k * white[1], p[2] * k * white[2]]);
        p.copy_from_slice(&q.map(|v| { let v = v.max(0.0); v / (1.0 + v / 4.0) }));
    });
    jpeg(&o, 90, None)
}

/// Back from `encode8` to linear.
pub fn decode8(px: &[u8], h: usize, w: usize) -> Img {
    let t: Vec<f32> = (0..256).map(|i| eotf(i as f64 / 255.0) as f32).collect();
    Img { h, w, c: 3, d: px.par_iter().map(|&v| t[v as usize]).collect() }
}

/// A black and white mask as a 1-bit PNG.
pub fn mask_png(m: &[bool], h: usize, w: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![];
    let mut e = png::Encoder::new(&mut out, w as u32, h as u32);
    e.set_color(png::ColorType::Grayscale);
    e.set_depth(png::BitDepth::One);
    let px: Vec<u8> = m.chunks(w).flat_map(|r| r.chunks(8).map(|b| b.iter().enumerate().fold(0, |a, (i, &v)| a | (v as u8) << (7 - i)))).collect();
    e.write_header().and_then(|mut f| f.write_image_data(&px)).map_err(|e| e.to_string())?;
    Ok(out)
}
