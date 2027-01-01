//! The small part of TIFF that DNG reading needs.
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum Tag {
    Num(Vec<f64>),
    Text(String),
    Bytes(Vec<u8>),
}

pub type Ifd = HashMap<u16, Tag>;

pub trait Tags {
    fn nums(&self, t: u16) -> Option<Vec<f64>>;
    fn num(&self, t: u16) -> Option<f64> {
        self.nums(t).and_then(|v| v.first().copied())
    }
    fn text(&self, t: u16) -> Option<String>;
    fn bytes(&self, t: u16) -> Option<Vec<u8>>;
}

impl Tags for Ifd {
    fn nums(&self, t: u16) -> Option<Vec<f64>> {
        match self.get(&t)? {
            Tag::Num(v) => Some(v.clone()),
            Tag::Bytes(b) => Some(b.iter().map(|&b| b as f64).collect()),
            Tag::Text(_) => None,
        }
    }
    fn text(&self, t: u16) -> Option<String> {
        if let Some(Tag::Text(s)) = self.get(&t) { Some(s.clone()) } else { None }
    }
    fn bytes(&self, t: u16) -> Option<Vec<u8>> {
        match self.get(&t)? {
            Tag::Bytes(b) => Some(b.clone()),
            Tag::Num(v) => Some(v.iter().map(|&v| v as u8).collect()),
            Tag::Text(_) => None,
        }
    }
}

pub struct Tiff<'a> {
    pub data: &'a [u8],
    big: bool,
    first: usize,
}

impl<'a> Tiff<'a> {
    pub fn parse(data: &'a [u8]) -> Option<Tiff<'a>> {
        let big = match data.get(..4)? {
            [b'I', b'I', 42, 0] => false,
            [b'M', b'M', 0, 42] => true,
            _ => return None,
        };
        let mut t = Tiff { data, big, first: 0 };
        t.first = t.u32(4)? as usize;
        Some(t)
    }

    fn get<const N: usize>(&self, o: usize) -> Option<[u8; N]> {
        let mut b: [u8; N] = self.data.get(o..o.checked_add(N)?)?.try_into().ok()?;
        if self.big {
            b.reverse();
        }
        Some(b)
    }
    fn u16(&self, o: usize) -> Option<u16> {
        self.get(o).map(u16::from_le_bytes)
    }
    fn u32(&self, o: usize) -> Option<u32> {
        self.get(o).map(u32::from_le_bytes)
    }

    pub fn main(&self) -> Option<Ifd> {
        self.ifd(self.first)
    }

    pub fn ifd(&self, at: usize) -> Option<Ifd> {
        let n = self.u16(at)? as usize;
        let mut out = HashMap::new();
        for i in 0..n {
            let e = at + 2 + i * 12;
            let (tag, kind, count) = (self.u16(e)?, self.u16(e + 2)?, self.u32(e + 4)? as usize);
            let size = match kind { 1 | 2 | 6 | 7 => 1, 3 | 8 => 2, 4 | 9 | 11 | 13 => 4, 5 | 10 | 12 => 8, _ => continue };
            let Some(total) = count.checked_mul(size) else { continue };
            let o = if total <= 4 { e + 8 } else { self.u32(e + 8)? as usize };
            let Some(raw) = o.checked_add(total).and_then(|end| self.data.get(o..end)) else { continue };
            let num = |f: &dyn Fn(usize) -> Option<f64>| (0..count).map(|k| f(o + k * size)).collect::<Option<Vec<f64>>>().map(Tag::Num);
            let v = match kind {
                2 => Some(Tag::Text(String::from_utf8_lossy(raw).trim_end_matches('\0').trim().to_string())),
                1 | 6 | 7 => Some(Tag::Bytes(raw.to_vec())),
                3 => num(&|p| self.u16(p).map(|v| v as f64)),
                8 => num(&|p| self.u16(p).map(|v| v as i16 as f64)),
                4 | 13 => num(&|p| self.u32(p).map(|v| v as f64)),
                9 => num(&|p| self.u32(p).map(|v| v as i32 as f64)),
                5 => num(&|p| Some(self.u32(p)? as f64 / self.u32(p + 4)? as f64)),
                10 => num(&|p| Some(self.u32(p)? as i32 as f64 / self.u32(p + 4)? as i32 as f64)),
                11 => num(&|p| self.get(p).map(|b| f32::from_le_bytes(b) as f64)),
                _ => num(&|p| self.get(p).map(f64::from_le_bytes)),
            };
            if let Some(v) = v {
                out.insert(tag, v);
            }
        }
        Some(out)
    }
}
