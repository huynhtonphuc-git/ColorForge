//! A small artificial roll from raw files to exports. Needs no private files.
use cf_rev::roll::Kind;
use cf_rev::studio::{Geometry, Studio};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const H: usize = 600;
const W: usize = 900;
const LIGHT: [f64; 3] = [0.62, 0.84, 0.50];

/// A raw DNG file with a red-green/green-blue mosaic.
fn dng(path: &Path, rgb: impl Fn(usize, usize) -> [f64; 3]) {
    let mut s = 1u32;
    let mut noise = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 16) as f64 / 65536.0 - 0.5 };
    let px: Vec<u8> = (0..H * W).flat_map(|i| { let (y, x) = (i / W, i % W); let v = rgb(y, x)[y % 2 + x % 2]; ((v * 15871.0 * (1.0 + 0.01 * noise()) + 512.5) as u16).to_le_bytes() }).collect();
    let (long, short) = (|v: u32| v.to_le_bytes().to_vec(), |v: &[u16]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let ratio = |v: &[i32]| v.iter().flat_map(|v| [v.to_le_bytes(), 10000i32.to_le_bytes()].concat()).collect::<Vec<u8>>();
    let text = |s: &str| [s.as_bytes(), b"\0"].concat();
    let exif: Vec<(u16, u16, u32, Vec<u8>)> = vec![(33434, 5, 1, [long(1), long(30)].concat()), (34855, 3, 1, short(&[100]))];
    let mut tags: Vec<(u16, u16, u32, Vec<u8>)> = vec![(254, 4, 1, long(0)), (256, 4, 1, long(W as u32)), (257, 4, 1, long(H as u32)), (258, 3, 1, short(&[16])), (259, 3, 1, short(&[1])), (262, 3, 1, short(&[32803])), (271, 2, 5, text("SONY")), (272, 2, 7, text("NEX-5R")), (273, 4, 1, long(0)), (274, 3, 1, short(&[1])), (277, 3, 1, short(&[1])),
        (278, 4, 1, long(H as u32)), (279, 4, 1, long(px.len() as u32)), (33421, 3, 2, short(&[2, 2])), (33422, 1, 4, vec![0, 1, 1, 2]), (34665, 4, 1, long(0)), (50706, 1, 4, vec![1, 4, 0, 0]), (50708, 2, 12, text("SONY NEX-5R")), (50714, 4, 1, long(512)), (50717, 4, 1, long(16383)),
        (50721, 10, 9, ratio(&[6129, -1545, -418, -4930, 12490, 2743, -977, 1693, 6615])), (50728, 5, 3, ratio(&[4800, 10000, 6000])), (50778, 3, 1, short(&[21]))];
    let ifd = |t: &[(u16, u16, u32, Vec<u8>)], at: usize| {
        let (mut o, mut tail) = (short(&[t.len() as u16]), vec![]);
        for (id, ty, n, v) in t {
            o.extend([short(&[*id, *ty]), long(*n)].concat());
            if v.len() <= 4 { let mut v = v.clone(); v.resize(4, 0); o.extend(v) } else { o.extend(long((at + 6 + 12 * t.len() + tail.len()) as u32)); tail.extend(v); if v.len() % 2 == 1 { tail.push(0) } }
        }
        [o, long(0), tail].concat()
    };
    let (a, b) = (ifd(&tags, 8).len(), ifd(&exif, 0).len());
    for t in &mut tags { if t.0 == 34665 { t.3 = long((8 + a) as u32) } else if t.0 == 273 { t.3 = long((8 + a + b) as u32) } }
    std::fs::write(path, [b"II*\0".to_vec(), long(8), ifd(&tags, 8), ifd(&exif, 8 + a), px].concat()).unwrap();
}

/// Two frames of the bare light and four pictures on an orange base: grey steps, darker the brighter the scene was, with a patch of colour.
fn roll(dir: &Path) -> Vec<PathBuf> {
    std::fs::create_dir_all(dir).unwrap();
    (0..6usize).map(|k| {
        let f = dir.join(format!("DSC{k:04}.dng"));
        dng(&f, |y, x| {
            if k < 2 { return LIGHT }
            let d = 0.02 + 1.3 * ((x / 60 + 3 * k + y / 200 * 5) % 15) as f64 / 14.0;
            let patch = ((y / 100 + x / 180 + k) % 5 == 0) as u8 as f64 * 0.15;
            let d = [0.8 * d + patch, d, 1.15 * d];
            std::array::from_fn(|c| LIGHT[c] * [0.34, 0.16, 0.10][c] * 10f64.powf(-d[c]))
        });
        f
    }).collect()
}

#[test]
fn artificial_roll() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let tmp = std::env::temp_dir().join(format!("colorforge_rev_{}", std::process::id()));
    let files = roll(&tmp.join("roll"));
    let studio = || Studio::new(&root.join("reversalforge"), Arc::new(cf_raw::denoise::Net::load(&root.join("models/pmrid.cfb")).unwrap()), Some(tmp.join("cache"))).unwrap();
    let st = studio();
    let f = st.open(&files[3], &Value::Null, &|_, _| ()).unwrap();
    println!("{} {:?} {}", f.scan.cal.source, f.scan.cal.base_t, f.photo());
    // the light and the film base are read from the roll
    for c in 0..3 { assert!((f.scan.cal.light[c] / LIGHT[c] - 1.0).abs() < 0.02, "{:?}", f.scan.cal.light) }
    assert!(f.scan.cal.source.contains("light frames"));
    assert!((f.scan.cal.base_t[1] / 0.16).log10().abs() < 0.04 && f.positive.tri.kind == Kind::ColourNegative);
    // a negative: denser places on the film come out brighter
    let v = f.positive.view(&json!({}));
    let at = |x: usize| { let p = (30..60).flat_map(|y| (x * 60 + 15..x * 60 + 45).map(move |x| (y, x))).map(|(y, x)| v.at(y, x, 1) as f64).collect::<Vec<_>>(); p.iter().sum::<f64>() / p.len() as f64 };
    let d = |x: usize| (x + 9) % 15;
    let (lo, hi) = ((0..15).min_by_key(|x| d(*x)).unwrap(), (0..15).max_by_key(|x| d(*x)).unwrap());
    println!("darkest {:.3} brightest {:.3}", at(lo), at(hi));
    assert!(at(hi) > at(lo) + 0.3 && v.d.iter().all(|v| v.is_finite()));
    // what was learnt from the roll comes back from the cache unchanged
    let g = studio().open(&files[3], &Value::Null, &|_, _| ()).unwrap();
    assert_eq!(g.positive.view(&json!({})).d, v.d);
    // crop, turn and export
    let p = json!({"mirror": true, "turns": 1, "angle": 2.0, "crop": [0.1, 0.1, 0.8, 0.9], "denoise": "off"});
    let f = st.open(&files[3], &p, &|_, _| ()).unwrap();
    for (format, head) in [("jpeg", &[0xffu8, 0xd8][..]), ("tiff", b"II*\0"), ("jxl", &[])] {
        let r = f.export(&json!({"print_ev": 0.3, "contrast": 10.0}), format, &tmp.join("out")).unwrap();
        let b = std::fs::read(r["path"].as_str().unwrap()).unwrap();
        assert!(b.starts_with(head) && b.len() > 1000 && r["shape"] == json!([f.positive.d.h, f.positive.d.w, 3]), "{r}");
    }
    for b in [f.preview(&json!({})), f.before(), f.crop(&json!({}), 10, 10, 200, 200, false), f.crop(&json!({}), 10, 10, 200, 200, true), f.framing(&json!({"turns": 1, "angle": -3.0}))] { assert!(b.unwrap().len() > 500) }
    std::fs::remove_dir_all(&tmp).unwrap();
}

#[test]
fn geometry() {
    let x = cf_core::Img { h: 200, w: 300, c: 1, d: (0..60000).map(|i| i as f32).collect() };
    let g = |v: Value| Geometry::read(&v).apply(&x, false);
    assert_eq!(g(json!({})).d, x.d);
    assert_eq!(g(json!({"mirror": true})).at(0, 0, 0), 299.0);
    let t = g(json!({"turns": 1}));
    assert_eq!((t.h, t.w, t.at(0, 0, 0)), (300, 200, 299.0));
    assert_eq!(g(json!({"turns": -1})).at(0, 0, 0), x.at(199, 0, 0));
    let c = g(json!({"crop": [0.1, 0.2, 0.5, 0.9]}));
    assert_eq!((c.h, c.w, c.at(0, 0, 0)), (140, 120, x.at(40, 30, 0)));
    // never smaller than 64 pixels, never outside
    let c = g(json!({"crop": [0.99, 0.99, 1.0, 1.0]}));
    assert_eq!((c.h, c.w, c.at(63, 63, 0)), (64, 64, x.at(199, 299, 0)));
}
