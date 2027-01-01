//! Lossless JPEG (ITU T.81 process 14, SOF3) decoder for DNG tiles.

pub struct Tile {
    pub h: usize,
    /// samples per row: width times components
    pub w: usize,
    pub d: Vec<u16>,
}

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl Bits<'_> {
    #[inline]
    fn fill(&mut self) {
        while self.n <= 48 {
            let b = match self.d.get(self.pos) {
                // a marker ends the data: feed zeros
                Some(0xFF) => if self.d.get(self.pos + 1) == Some(&0) { self.pos += 2; 0xFF } else { 0 },
                Some(&b) => { self.pos += 1; b }
                None => 0,
            };
            self.acc = (self.acc << 8) | b as u64;
            self.n += 8;
        }
    }
    #[inline]
    fn peek16(&self) -> usize {
        ((self.acc >> (self.n - 16)) & 0xFFFF) as usize
    }
    #[inline]
    fn take(&mut self, k: u32) -> i32 {
        self.n -= k;
        ((self.acc >> self.n) & ((1 << k) - 1)) as i32
    }
}

pub fn decode(data: &[u8]) -> Result<Tile, String> {
    let bad = || "corrupt lossless-JPEG data".to_string();
    let mut i = 2;
    // per table: the next 16 bits to (code length, value)
    let mut huff: Vec<Vec<(u8, u8)>> = vec![vec![]; 4];
    let (mut prec, mut h, mut w, mut nc) = (0u32, 0usize, 0usize, 0usize);
    let (sel, pred, pt, start) = loop {
        let m = *data.get(i + 1).ok_or_else(bad)?;
        let len = u16::from_be_bytes([*data.get(i + 2).ok_or_else(bad)?, *data.get(i + 3).ok_or_else(bad)?]) as usize;
        let seg = data.get(i + 4..i + 2 + len).ok_or_else(bad)?;
        match m {
            0xC3 if seg.len() >= 6 => {
                prec = seg[0] as u32;
                h = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                w = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                nc = seg[5] as usize;
            }
            0xC4 => {
                let mut j = 0;
                while j + 17 <= seg.len() {
                    let counts = &seg[j + 1..j + 17];
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    let vals = seg.get(j + 17..j + 17 + total).ok_or_else(bad)?;
                    let mut t = vec![(0u8, 0u8); 65536];
                    let (mut code, mut k) = (0usize, 0);
                    for (l, &c) in counts.iter().enumerate() {
                        for _ in 0..c {
                            let (a, n) = (code << (15 - l), 1usize << (15 - l));
                            t.get_mut(a..a + n).ok_or_else(bad)?.fill((l as u8 + 1, vals[k]));
                            k += 1;
                            code += 1;
                        }
                        code <<= 1;
                    }
                    huff[(seg[j] & 3) as usize] = t;
                    j += 17 + total;
                }
            }
            0xDA => {
                let ns = *seg.first().ok_or_else(bad)? as usize;
                if seg.len() < 4 + 2 * ns || ns < nc {
                    return Err(bad());
                }
                let sel: Vec<usize> = (0..ns).map(|j| (seg[2 + 2 * j] >> 4) as usize & 3).collect();
                break (sel, seg[1 + 2 * ns], (seg[3 + 2 * ns] & 15) as u32, i + 2 + len);
            }
            _ => {}
        }
        i += 2 + len;
    };
    let row = w * nc;
    if row == 0 || h == 0 || prec <= pt || sel.iter().take(nc).any(|&s| huff[s].is_empty()) {
        return Err(bad());
    }
    let mut out = vec![0u16; h * row];
    let mut b = Bits { d: data, pos: start, acc: 0, n: 0 };
    for y in 0..h {
        for x in 0..row {
            b.fill();
            let (l, s) = huff[sel[x % nc]][b.peek16()];
            if l == 0 {
                return Err(bad());
            }
            b.n -= l as u32;
            let diff = match s {
                0 => 0,
                16 => 32768,
                s if s < 16 => {
                    let v = b.take(s as u32);
                    if v >= 1 << (s - 1) { v } else { v - (1 << s) + 1 }
                }
                _ => return Err(bad()),
            };
            let i = y * row + x;
            let g = |k: usize| out[k] as i32;
            let p = if y == 0 {
                if x < nc { 1 << (prec - pt - 1) } else { g(i - nc) }
            } else if x < nc {
                g(i - row)
            } else {
                let (a, u, c) = (g(i - nc), g(i - row), g(i - row - nc));
                match pred { 1 => a, 2 => u, 3 => c, 4 => a + u - c, 5 => a + ((u - c) >> 1), 6 => u + ((a - c) >> 1), _ => (a + u) >> 1 }
            };
            out[i] = (p + diff) as u16;
        }
    }
    Ok(Tile { h, w: row, d: out })
}
