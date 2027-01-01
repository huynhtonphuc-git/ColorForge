//! A 16-bit RGB PNG packed on all cores: bands of rows are filtered and deflated side by side, then joined into one ordinary zlib stream.
use cf_core::Img;
use flate2::{Compress, Compression, Crc, FlushCompress, Status};
use rayon::prelude::*;

const BPP: usize = 6;
const BAND: usize = 1 << 21;
const ADLER: u32 = 65521;

fn adler(d: &[u8]) -> (u32, u32) {
    // 5552 bytes is the most that cannot overflow 32 bits
    d.chunks(5552).fold((1, 0), |(mut a, mut b), c| { c.iter().for_each(|&v| { a += v as u32; b += a }); (a % ADLER, b % ADLER) })
}

/// The checksum of two stretches one after the other; `n` is the length of the second.
fn join((a1, b1): (u32, u32), (a2, b2): (u32, u32), n: usize) -> (u32, u32) {
    let m = ADLER as u64;
    (((a1 + a2 + ADLER - 1) % ADLER), ((b1 as u64 + b2 as u64 + (n as u64 % m) * (a1 as u64 + m - 1)) % m) as u32)
}

fn chunk(out: &mut Vec<u8>, name: &[u8; 4], d: &[u8]) {
    out.extend((d.len() as u32).to_be_bytes());
    let mut c = Crc::new();
    c.update(name);
    c.update(d);
    out.extend(name);
    out.extend(d);
    out.extend(c.sum().to_be_bytes());
}

/// One row with the filter that leaves the smallest numbers, as the PNG standard advises.
fn filter(row: &[u8], up: &[u8], tries: &mut [Vec<u8>; 5], out: &mut Vec<u8>) {
    let n = row.len();
    let [none, sub, above, mean, paeth] = tries;
    none.copy_from_slice(row);
    sub[..BPP].copy_from_slice(&row[..BPP]);
    for i in BPP..n { sub[i] = row[i].wrapping_sub(row[i - BPP]) }
    for i in 0..n { above[i] = row[i].wrapping_sub(up[i]) }
    for i in 0..BPP { mean[i] = row[i].wrapping_sub(up[i] / 2); paeth[i] = row[i].wrapping_sub(up[i]) }
    for i in BPP..n { mean[i] = row[i].wrapping_sub(((row[i - BPP] as u16 + up[i] as u16) / 2) as u8) }
    for i in BPP..n {
        let (a, b, c) = (row[i - BPP] as i16, up[i] as i16, up[i - BPP] as i16);
        let (pa, pb, pc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
        let p = if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c };
        paeth[i] = row[i].wrapping_sub(p as u8);
    }
    let size = |t: &[u8]| t.iter().map(|&v| (v as i8).unsigned_abs() as u32).sum::<u32>();
    let best = (0..5).min_by_key(|&k| size(&tries[k])).unwrap_or(0);
    out.push(best as u8);
    out.extend_from_slice(&tries[best]);
}

fn deflate(d: &[u8], last: bool) -> Result<Vec<u8>, String> {
    let mut z = Compress::new(Compression::new(6), false);
    let mut out = Vec::with_capacity(d.len() + d.len() / 64 + 1024);
    // a sync flush ends a band on a whole byte without closing the stream
    let how = if last { FlushCompress::Finish } else { FlushCompress::Sync };
    loop {
        let s = z.compress_vec(&d[z.total_in() as usize..], &mut out, how).map_err(|e| e.to_string())?;
        if if last { s == Status::StreamEnd } else { z.total_in() as usize == d.len() && out.len() < out.capacity() } { return Ok(out) }
        out.reserve(d.len() / 8 + 1024);
    }
}

pub fn write(x: &Img, code: impl Fn(f32) -> u16 + Sync) -> Result<Vec<u8>, String> {
    let (h, w) = (x.h, x.w);
    if x.c != 3 || h == 0 || w == 0 { return Err("a PNG picture needs three channels and at least one pixel".into()) }
    let line = w * 3;
    let coded = |y: usize, to: &mut [u8]| x.d[y * line..][..line].iter().zip(to.chunks_exact_mut(2)).for_each(|(&v, o)| o.copy_from_slice(&code(v).to_be_bytes()));
    let rows = (BAND / (line * 2)).max(1);
    let bands = h.div_ceil(rows);
    let parts = (0..bands).into_par_iter().map(|k| {
        let (y0, y1) = (k * rows, ((k + 1) * rows).min(h));
        let (mut up, mut row) = (vec![0u8; line * 2], vec![0u8; line * 2]);
        if y0 > 0 { coded(y0 - 1, &mut up) }
        let mut tries: [Vec<u8>; 5] = std::array::from_fn(|_| vec![0u8; line * 2]);
        let mut raw = Vec::with_capacity((y1 - y0) * (line * 2 + 1));
        for y in y0..y1 {
            coded(y, &mut row);
            cf_core::fast::simd(|| filter(&row, &up, &mut tries, &mut raw));
            std::mem::swap(&mut up, &mut row);
        }
        Ok((deflate(&raw, k + 1 == bands)?, adler(&raw), raw.len()))
    }).collect::<Result<Vec<_>, String>>()?;

    let mut out = Vec::with_capacity(parts.iter().map(|p| p.0.len() + 12).sum::<usize>() + 128);
    out.extend(b"\x89PNG\r\n\x1a\n");
    let side = |v: usize| u32::try_from(v).map(u32::to_be_bytes).map_err(|e| e.to_string());
    let mut head = [side(w)?, side(h)?].concat();
    head.extend([16, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &head);
    // sRGB, with the gamma and primaries the standard gives for readers that do not know the chunk
    chunk(&mut out, b"gAMA", &45455u32.to_be_bytes());
    chunk(&mut out, b"cHRM", &[31270u32, 32900, 64000, 33000, 30000, 60000, 15000, 6000].map(u32::to_be_bytes).concat());
    chunk(&mut out, b"sRGB", &[0]);
    chunk(&mut out, b"IDAT", &[0x78, 0x9c]);
    let mut sum = (1, 0);
    for (d, a, n) in &parts {
        chunk(&mut out, b"IDAT", d);
        sum = join(sum, *a, *n);
    }
    chunk(&mut out, b"IDAT", &(sum.1 << 16 | sum.0).to_be_bytes());
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comes_back_the_same() {
        for (h, w) in [(1, 1), (3, 2), (700, 901)] {
            let mut r = 1u32;
            let d: Vec<f32> = (0..h * w * 3).map(|i| { r = r.wrapping_mul(1664525).wrapping_add(1013904223); (i % 2000) as f32 * 30.0 + (r >> 26) as f32 }).collect();
            let want: Vec<u8> = d.iter().flat_map(|&v| (v as u16).to_be_bytes()).collect();
            let f = write(&Img { h, w, c: 3, d }, |v| v as u16).unwrap();
            let mut p = png::Decoder::new(std::io::Cursor::new(&f)).read_info().unwrap();
            let mut got = vec![0; p.output_buffer_size().unwrap()];
            p.next_frame(&mut got).unwrap();
            p.finish().unwrap();
            assert!(got == want, "{h} x {w}");
        }
    }
}
