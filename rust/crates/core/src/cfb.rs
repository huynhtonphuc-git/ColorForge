//! CFB, the named-array container of rust/tools/cfb.py.
use serde_json::Value;
use std::collections::HashMap;

pub enum Data {
    F32(Vec<f32>),
    F64(Vec<f64>),
    U16(Vec<u16>),
    U8(Vec<u8>),
    I32(Vec<i32>),
}

pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}

pub struct Cfb {
    pub meta: Value,
    arrays: HashMap<String, Array>,
}

/// A half-precision number.
fn half(v: u16) -> f32 {
    let (s, e, m) = ((v as u32 & 0x8000) << 16, v as u32 >> 10 & 31, v as u32 & 1023);
    match e {
        0 => f32::from_bits(s | (m as f32 / (1u32 << 24) as f32).to_bits()),
        31 => f32::from_bits(s | 0x7f80_0000 | m << 13),
        _ => f32::from_bits(s | (e + 112) << 23 | m << 13),
    }
}

impl Cfb {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Cfb, String> {
        let p = path.as_ref();
        Cfb::parse(&std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?)
    }

    pub fn parse(b: &[u8]) -> Result<Cfb, String> {
        if b.len() < 8 || &b[..4] != b"CFB1" {
            return Err("not a CFB file".into());
        }
        let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let head: Value = serde_json::from_slice(b.get(8..8 + n).ok_or("short CFB header")?).map_err(|e| e.to_string())?;
        let body = &b[8 + n..];
        let mut arrays = HashMap::new();
        for (name, v) in head["arrays"].as_object().ok_or("CFB without arrays")? {
            let shape: Vec<usize> = v[1].as_array().ok_or("bad shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let (count, off) = (shape.iter().product::<usize>(), v[2].as_u64().ok_or("bad offset")? as usize);
            macro_rules! take {
                ($t:ty, $n:expr) => {
                    body.get(off..off + count * $n).ok_or("short CFB data")?.chunks_exact($n).map(|c| <$t>::from_le_bytes(c.try_into().unwrap())).collect()
                };
            }
            let data = match v[0].as_str() {
                Some("f4") => Data::F32(take!(f32, 4)),
                Some("f2") => Data::F32(body.get(off..off + count * 2).ok_or("short CFB data")?.chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect()),
                Some("f8") => Data::F64(take!(f64, 8)),
                Some("u2") => Data::U16(take!(u16, 2)),
                Some("u1") => Data::U8(take!(u8, 1)),
                Some("i4") => Data::I32(take!(i32, 4)),
                _ => return Err(format!("{name}: unknown array type")),
            };
            arrays.insert(name.clone(), Array { shape, data });
        }
        Ok(Cfb { meta: head["meta"].clone(), arrays })
    }

    pub fn has(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<&Array, String> {
        self.arrays.get(name).ok_or_else(|| format!("array {name} is missing"))
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        Ok(match &self.get(name)?.data {
            Data::F32(v) => v.clone(),
            Data::F64(v) => v.iter().map(|&x| x as f32).collect(),
            Data::U16(v) => v.iter().map(|&x| x as f32).collect(),
            Data::U8(v) => v.iter().map(|&x| x as f32).collect(),
            Data::I32(v) => v.iter().map(|&x| x as f32).collect(),
        })
    }

    pub fn f64(&self, name: &str) -> Result<Vec<f64>, String> {
        Ok(match &self.get(name)?.data {
            Data::F32(v) => v.iter().map(|&x| x as f64).collect(),
            Data::F64(v) => v.clone(),
            Data::U16(v) => v.iter().map(|&x| x as f64).collect(),
            Data::U8(v) => v.iter().map(|&x| x as f64).collect(),
            Data::I32(v) => v.iter().map(|&x| x as f64).collect(),
        })
    }

    /// A 2-D or 3-D array as an image.
    pub fn img(&self, name: &str) -> Result<crate::Img, String> {
        let s = self.get(name)?.shape.clone();
        if s.len() != 2 && s.len() != 3 {
            return Err(format!("{name} is not an image"));
        }
        Ok(crate::Img { h: s[0], w: s[1], c: *s.get(2).unwrap_or(&1), d: self.f32(name)? })
    }

    pub fn num(&self, key: &str) -> Option<f64> {
        self.meta[key].as_f64()
    }
}

/// Writes a CFB file with f32 images.
pub fn write(path: &std::path::Path, meta: &Value, images: &[(&str, &crate::Img)]) -> std::io::Result<()> {
    let (mut head, mut at) = (serde_json::Map::new(), 0);
    for (n, i) in images {
        head.insert(n.to_string(), serde_json::json!(["f4", [i.h, i.w, i.c], at]));
        at += i.d.len() * 4;
    }
    let mut h = serde_json::to_vec(&serde_json::json!({"meta": meta, "arrays": head}))?;
    h.resize((h.len() + 8).next_multiple_of(8) - 8, b' ');
    let mut b = [&b"CFB1"[..], &(h.len() as u32).to_le_bytes(), &h].concat();
    images.iter().for_each(|(_, i)| b.extend(i.d.iter().flat_map(|v| v.to_le_bytes())));
    std::fs::write(path, b)
}
