//! Raw denoise with PMRID (Wang et al., ECCV 2020; Megvii, Apache-2.0: github.com/megvii-research/PMRID), written out directly.
//! The AI rule: the input keeps its low frequencies, only the network's high frequencies are used.
use cf_core::cfb::Cfb;
use cf_core::ops::{border_index, gaussian, Border};
use cf_core::Img;
use rayon::prelude::*;

const V: f64 = 959.0;
/// the noise level the network was trained at (ISO 1600 of an OPPO Reno 10x)
const K_A: f64 = 0.0005995267 * 1600.0 + 0.00868861;
const S_A: f64 = 7.11772e-7 * 1600.0 * 1600.0 + 6.514934e-4 * 1600.0 + 0.11492713;
const INP: f64 = 256.0;
const TILE: usize = 512;
const OVERLAP: usize = 32;
pub const KEEP_SIGMA: f64 = 4.0;

/// Planes of one tile, channel first.
struct T {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

impl T {
    fn new(c: usize, h: usize, w: usize) -> T {
        T { c, h, w, d: vec![0.0; c * h * w] }
    }
    fn add(mut self, o: &T) -> T {
        self.d.iter_mut().zip(&o.d).for_each(|(a, b)| *a += b);
        self
    }
    fn relu(mut self) -> T {
        self.d.iter_mut().for_each(|v| *v = v.max(0.0));
        self
    }
}

#[inline(always)]
fn axpy4_body(o: &mut [f32], x: [&[f32]; 4], k: [f32; 4]) {
    let n = o.len();
    let [a, b, c, d] = x.map(|v| &v[..n]);
    for i in 0..n {
        o[i] += a[i] * k[0] + b[i] * k[1] + c[i] * k[2] + d[i] * k[3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy4_avx2(o: &mut [f32], x: [&[f32]; 4], k: [f32; 4]) {
    axpy4_body(o, x, k)
}

/// o += x0 k0 + x1 k1 + x2 k2 + x3 k3
#[inline]
fn axpy4(o: &mut [f32], x: [&[f32]; 4], k: [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the processor was just checked for both features
        return unsafe { axpy4_avx2(o, x, k) };
    }
    axpy4_body(o, x, k)
}

struct Conv {
    depth: Option<(Vec<f32>, usize)>,
    /// pointwise (k = 1) or full convolution: out x in x k x k
    w: Vec<f32>,
    b: Vec<f32>,
    i: usize,
    k: usize,
    stride: usize,
}

impl Conv {
    fn load(c: &Cfb, name: &str, stride: usize) -> Result<Conv, String> {
        let sep = c.has(&format!("{name}.depthwise.weight"));
        let p = if sep { "pointwise" } else { "conv" };
        let g = |s: &str| c.f32(&format!("{name}.{s}"));
        let shape = c.get(&format!("{name}.{p}.weight"))?.shape.clone();
        let depth = if sep { Some((g("depthwise.weight")?, c.get(&format!("{name}.depthwise.weight"))?.shape[2])) } else { None };
        Ok(Conv { depth, w: g(&format!("{p}.weight"))?, b: g(&format!("{p}.bias"))?, i: shape[1], k: shape[2], stride })
    }

    fn run(&self, x: &T) -> T {
        assert_eq!(x.c, self.i);
        match &self.depth {
            Some((w, k)) => self.point(&depthwise(x, w, *k, self.stride)),
            None if self.k == 1 => self.point(x),
            None => self.full(x),
        }
    }

    fn point(&self, x: &T) -> T {
        let (oc, n) = (self.b.len(), x.h * x.w);
        let mut o = T::new(oc, x.h, x.w);
        // blocks that stay in the cache
        const BLOCK: usize = 2048;
        for s in (0..n).step_by(BLOCK) {
            let e = (s + BLOCK).min(n);
            for c in 0..oc {
                let (out, w) = (&mut o.d[c * n + s..c * n + e], &self.w[c * self.i..(c + 1) * self.i]);
                out.fill(self.b[c]);
                for j in (0..self.i).step_by(4) {
                    axpy4(out, std::array::from_fn(|q| &x.d[(j + q) * n + s..(j + q) * n + e]), std::array::from_fn(|q| w[j + q]));
                }
            }
        }
        o
    }

    fn full(&self, x: &T) -> T {
        let (k, r) = (self.k, self.k / 2);
        let mut o = T::new(self.b.len(), x.h, x.w);
        let n = x.h * x.w;
        for c in 0..o.c {
            let out = &mut o.d[c * n..(c + 1) * n];
            out.fill(self.b[c]);
            for i in 0..self.i {
                conv_plane(out, &x.d[i * n..(i + 1) * n], x.h, x.w, &self.w[(c * self.i + i) * k * k..][..k * k], k, r, 1);
            }
        }
        o
    }
}

/// Adds a zero-padded k x k correlation of one plane.
fn conv_plane(out: &mut [f32], x: &[f32], h: usize, w: usize, ker: &[f32], k: usize, r: usize, stride: usize) {
    let (oh, ow) = (h.div_ceil(stride), w.div_ceil(stride));
    for y in 0..oh {
        let o = &mut out[y * ow..(y + 1) * ow];
        for j in 0..k {
            let sy = (y * stride + j) as isize - r as isize;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let row = &x[sy as usize * w..(sy as usize + 1) * w];
            for i in 0..k {
                let (q, d) = (ker[j * k + i], i as isize - r as isize);
                // output columns whose source column lies inside
                let a = if d < 0 { ((-d) as usize).div_ceil(stride) } else { 0 };
                let b = (((w as isize - d) as usize).div_ceil(stride)).min(ow);
                if stride == 1 {
                    let src = &row[(a as isize + d) as usize..];
                    o[a..b].iter_mut().zip(src).for_each(|(o, s)| *o += q * s);
                } else {
                    for p in a..b {
                        o[p] += q * row[((p * stride) as isize + d) as usize];
                    }
                }
            }
        }
    }
}

fn depthwise(x: &T, w: &[f32], k: usize, stride: usize) -> T {
    let mut o = T::new(x.c, x.h.div_ceil(stride), x.w.div_ceil(stride));
    let (n, m) = (x.h * x.w, o.h * o.w);
    for c in 0..x.c {
        conv_plane(&mut o.d[c * m..(c + 1) * m], &x.d[c * n..(c + 1) * n], x.h, x.w, &w[c * k * k..(c + 1) * k * k], k, k / 2, stride);
    }
    o
}

struct Enc {
    a: Conv,
    b: Conv,
    proj: Option<Conv>,
}

impl Enc {
    fn run(&self, x: T) -> T {
        let y = self.b.run(&self.a.run(&x).relu());
        match &self.proj { Some(p) => y.add(&p.run(&x)), None => y.add(&x) }.relu()
    }
}

/// Two convolutions and a skip.
struct Block(Conv, Conv);

impl Block {
    fn load(c: &Cfb, n: &str) -> Result<Block, String> {
        Ok(Block(Conv::load(c, &format!("{n}.conv0"), 1)?, Conv::load(c, &format!("{n}.conv1"), 1)?))
    }
    fn run(&self, x: T) -> T {
        self.1.run(&self.0.run(&x).relu()).add(&x)
    }
}

struct Dec {
    block: Block,
    up: (Vec<f32>, Vec<f32>),
    proj: Conv,
}

impl Dec {
    fn run(&self, x: T, skip: &T) -> T {
        let x = self.block.run(x);
        let (w, b) = &self.up;
        let (oc, sw) = (b.len(), x.w);
        let mut o = T::new(oc, x.h * 2, x.w * 2);
        let (n, m, ow) = (x.h * x.w, o.h * o.w, o.w);
        for c in 0..oc {
            let out = &mut o.d[c * m..(c + 1) * m];
            out.fill(b[c]);
            for i in 0..x.c {
                // ConvTranspose2d weights: in x out x 2 x 2
                let k = &w[(i * oc + c) * 4..][..4];
                for y in 0..x.h {
                    let src = &x.d[i * n + y * sw..i * n + (y + 1) * sw];
                    for (j, line) in out[y * 2 * ow..(y * 2 + 2) * ow].chunks_exact_mut(ow).enumerate() {
                        for (p, s) in line.chunks_exact_mut(2).zip(src) {
                            p[0] += k[j * 2] * s;
                            p[1] += k[j * 2 + 1] * s;
                        }
                    }
                }
            }
        }
        o.add(&self.proj.run(skip).relu())
    }
}

pub struct Net {
    c0: Conv,
    enc: Vec<Vec<Enc>>,
    mid: Conv,
    dec: Vec<Dec>,
    out0: Block,
    out1: Conv,
}

impl Net {
    /// Weights converted by rust/tools/bake_models.py.
    pub fn load(path: &std::path::Path) -> Result<Net, String> {
        let c = &Cfb::open(path)?;
        let enc = [2, 2, 4, 4].iter().enumerate().map(|(s, &n)| {
            (0..n).map(|i| {
                let p = format!("enc{}.{i}", s + 1);
                let st = if i == 0 { 2 } else { 1 };
                Ok(Enc { a: Conv::load(c, &format!("{p}.conv1"), st)?, b: Conv::load(c, &format!("{p}.conv2"), 1)?, proj: if i == 0 { Some(Conv::load(c, &format!("{p}.proj"), 2)?) } else { None } })
            }).collect::<Result<Vec<_>, String>>()
        }).collect::<Result<Vec<_>, String>>()?;
        let dec = (1..=4).map(|s| {
            let p = format!("dec{s}");
            Ok(Dec { block: Block::load(c, &format!("{p}.decode_conv"))?, up: (c.f32(&format!("{p}.upsample.weight"))?, c.f32(&format!("{p}.upsample.bias"))?), proj: Conv::load(c, &format!("{p}.proj_conv"), 1)? })
        }).collect::<Result<Vec<_>, String>>()?;
        Ok(Net { c0: Conv::load(c, "conv0", 1)?, enc, mid: Conv::load(c, "encdec", 1)?, dec, out0: Block::load(c, "out0")?, out1: Conv::load(c, "out1", 1)? })
    }

    fn forward(&self, x: T) -> T {
        let mut skips = vec![self.c0.run(&x).relu()];
        for s in &self.enc {
            let mut y = s[0].run(T { d: skips.last().unwrap().d.clone(), ..*skips.last().unwrap() });
            for e in &s[1..] {
                y = e.run(y);
            }
            skips.push(y);
        }
        let mut y = self.mid.run(&skips.pop().unwrap()).relu();
        for d in &self.dec {
            y = d.run(y, &skips.pop().unwrap());
        }
        self.out1.run(&self.out0.run(y)).add(&x)
    }

    /// cfa: black-subtracted mosaic on 0..1, before any gain. s, o: noise variance = s x + o.
    pub fn run(&self, cfa: &Img, pattern: [u8; 4], s: f64, o: f64, strength: f64) -> Img {
        let red = pattern.iter().position(|&c| c == 0).unwrap();
        let (h, w) = (cfa.h / 2, cfa.w / 2);
        // turned so the mosaic starts with red, as the network was trained
        let (fy, fx) = (red / 2 == 1, red % 2 == 1);
        let at = move |c: usize, y: usize, x: usize| -> usize {
            let (y, x) = (y * 2 + c / 2, x * 2 + c % 2);
            (if fy { h * 2 - 1 - y } else { y }) * cfa.w + if fx { w * 2 - 1 - x } else { x }
        };
        let planes: Vec<Img> = (0..4).map(|c| Img { h, w, c: 1, d: (0..h * w).into_par_iter().map(|i| cfa.d[at(c, i / w, i % w)]).collect() }).collect();
        let (k, sv) = (s * V, o * V * V);
        let ck = K_A / k;
        let cb = (sv / (k * k) - S_A / (K_A * K_A)) * K_A;
        let (gain, off) = ((ck * INP) as f32, (cb / V * INP) as f32);
        let (ig, io) = ((1.0 / INP / ck) as f32, (cb / ck / V) as f32);
        let step = TILE - 2 * OVERLAP;
        let (ny, nx) = (h.div_ceil(step), w.div_ceil(step));
        let src = |p: usize, n: usize| border_index(p as isize - OVERLAP as isize, n, Border::Reflect101).unwrap();
        let tiles: Vec<T> = (0..ny * nx).into_par_iter().map(|t| {
            let (y0, x0) = (t / nx * step, t % nx * step);
            let mut x = T::new(4, TILE, TILE);
            for c in 0..4 {
                for y in 0..TILE {
                    let row = planes[c].row(src(y0 + y, h));
                    for i in 0..TILE {
                        x.d[(c * TILE + y) * TILE + i] = row[src(x0 + i, w)].clamp(0.0, 1.0) * gain + off;
                    }
                }
            }
            self.forward(x)
        }).collect();
        let (st, one) = (strength as f32, 1.0 - strength as f32);
        let mut out = cfa.clone();
        for (c, p) in planes.iter().enumerate() {
            let mut pred = Img::new(h, w, 1);
            pred.d.par_chunks_mut(w).enumerate().for_each(|(y, r)| {
                for (x, v) in r.iter_mut().enumerate() {
                    *v = tiles[y / step * nx + x / step].d[(c * TILE + y % step + OVERLAP) * TILE + x % step + OVERLAP] * ig - io;
                }
            });
            let (lp, lo) = (gaussian(&pred, KEEP_SIGMA, Border::Reflect), gaussian(p, KEEP_SIGMA, Border::Reflect));
            for i in 0..h * w {
                out.d[at(c, i / w, i % w)] = lo.d[i] + st * (pred.d[i] - lp.d[i]) + one * (p.d[i] - lo.d[i]);
            }
        }
        out
    }
}
