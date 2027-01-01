//! Raw denoise with PMRID (Wang et al., ECCV 2020; Megvii, Apache-2.0: github.com/megvii-research/PMRID), written out directly.
//! The AI rule: the input keeps its low frequencies, only the network's high frequencies are used.
use cf_core::cfb::Cfb;
use cf_core::conv::{taps, Place, Point};
use cf_core::fast::simd;
use cf_core::ops::{border_index, gaussian, Border};
use cf_core::Img;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const V: f64 = 959.0;
/// the noise level the network was trained at (ISO 1600 of an OPPO Reno 10x)
const K_A: f64 = 0.0005995267 * 1600.0 + 0.00868861;
const S_A: f64 = 7.11772e-7 * 1600.0 * 1600.0 + 6.514934e-4 * 1600.0 + 0.11492713;
const INP: f64 = 256.0;
const TILE: usize = 512;
const OVERLAP: usize = 32;
pub const KEEP_SIGMA: f64 = 4.0;

/// Planes of a tile, channel first.
struct T {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

/// Planes that are done with, kept for the next layer of the same size: asking the system for memory costs more than some of the layers.
static SPARE: Mutex<Vec<Vec<f32>>> = Mutex::new(vec![]);
/// Tiles worked on at the same time. Each is shared out among the processor's cores, so its planes stay in the cache.
const AT_ONCE: usize = 2;

impl T {
    /// Planes to be written over: they may hold old numbers.
    fn new(c: usize, h: usize, w: usize) -> T {
        let n = c * h * w;
        let mut s = SPARE.lock().unwrap();
        let d = s.iter().position(|v| v.len() == n).map(|i| s.swap_remove(i));
        drop(s);
        T { c, h, w, d: d.unwrap_or_else(|| vec![0.0; n]) }
    }

    /// Works out every row, `rows` at a time on one core: f makes the rows it is asked for from whatever they need.
    fn made<'a>(c: usize, h: usize, w: usize, rows: usize, f: impl Fn(Rows) -> Band<'a> + Sync) -> T {
        let mut o = T::new(c, h, w);
        let to = Place::new(&mut o.d);
        (0..h.div_ceil(rows)).into_par_iter().for_each(|i| {
            let y = i * rows..h.min((i + 1) * rows);
            let b = f(y.clone());
            assert!((b.c, b.w) == (c, w));
            for c in 0..c {
                // SAFETY: every part writes its own rows of every plane
                unsafe { to.at((c * h + y.start) * w).slice(y.len() * w) }.copy_from_slice(b.rows(c, &y));
            }
        });
        o
    }

    fn all(&self) -> Band<'_> {
        Band { c: self.c, h: self.h, w: self.w, y: 0..self.h, d: Mem::Seen(&self.d) }
    }
}

impl Drop for T {
    fn drop(&mut self) {
        SPARE.lock().unwrap().push(std::mem::take(&mut self.d));
    }
}

type Rows = std::ops::Range<usize>;
/// Makes the rows it is asked for; it may give more.
type Source<'a, 'b> = &'b (dyn Fn(Rows) -> Band<'a> + Sync);

enum Mem<'a> {
    Seen(&'a [f32]),
    /// at least as long as needed
    Own(Vec<f32>),
}

/// Some rows of a tile's planes. The layers of one resolution run on the same few rows one after another, while these are in the cache of
/// one core: main memory is the slowest part of the whole network.
struct Band<'a> {
    c: usize,
    /// of the whole tile
    h: usize,
    w: usize,
    y: Rows,
    d: Mem<'a>,
}

thread_local! {
    /// Working memory for each core.
    static WORK: RefCell<Vec<Vec<f32>>> = const { RefCell::new(vec![]) };
}

fn work(n: usize) -> Vec<f32> {
    let mut v = WORK.with_borrow_mut(|w| {
        let i = (0..w.len()).filter(|i| w[*i].len() >= n).min_by_key(|i| w[*i].len());
        i.map(|i| w.swap_remove(i)).or_else(|| w.pop())
    }).unwrap_or_default();
    if v.len() < n { v.resize(n, 0.0) }
    v
}

fn done(v: Vec<f32>) {
    WORK.with_borrow_mut(|w| w.push(v));
}

impl Drop for Band<'_> {
    fn drop(&mut self) {
        if let Mem::Own(v) = &mut self.d { done(std::mem::take(v)) }
    }
}

impl<'a> Band<'a> {
    fn new(c: usize, h: usize, w: usize, y: Rows) -> Band<'a> {
        Band { d: Mem::Own(work(c * y.len() * w)), c, h, w, y }
    }

    /// Numbers from one plane to the next.
    fn step(&self) -> usize { self.y.len() * self.w }

    fn d(&self) -> &[f32] {
        match &self.d { Mem::Seen(d) => d, Mem::Own(d) => d }
    }

    fn own(&mut self) -> &mut [f32] {
        match &mut self.d { Mem::Own(d) => d, Mem::Seen(_) => unreachable!() }
    }

    fn rows(&self, c: usize, y: &Rows) -> &[f32] {
        assert!(c < self.c && y.start >= self.y.start && y.end <= self.y.end);
        &self.d()[c * self.step() + (y.start - self.y.start) * self.w..][..y.len() * self.w]
    }

    fn with(mut self, o: &Band, f: impl Fn(f32, f32) -> f32) -> Band<'a> {
        let (n, y) = (self.step(), self.y.clone());
        self.own().chunks_exact_mut(n).take(o.c).enumerate().for_each(|(c, a)| simd(|| a.iter_mut().zip(o.rows(c, &y)).for_each(|(a, b)| *a = f(*a, *b))));
        self
    }
}

enum Kind {
    /// weights out x in x k x k
    Full(Vec<f32>, Vec<f32>),
    /// a filter per channel, then a mix of channels
    Mixed(Vec<f32>, Point),
}

struct Conv {
    kind: Kind,
    i: usize,
    k: usize,
    stride: usize,
}

impl Conv {
    fn load(c: &Cfb, name: &str, stride: usize) -> Result<Conv, String> {
        let sep = c.has(&format!("{name}.depthwise.weight"));
        let p = if sep { "pointwise" } else { "conv" };
        let g = |s: &str| c.f32(&format!("{name}.{s}"));
        let side = |s: &str| Ok::<_, String>(c.get(&format!("{name}.{s}.weight"))?.shape.clone());
        let (w, b, shape) = (g(&format!("{p}.weight"))?, g(&format!("{p}.bias"))?, side(p)?);
        Ok(if sep { Conv { kind: Kind::Mixed(g("depthwise.weight")?, Point::new(&w, &b)), i: shape[1], k: side("depthwise")?[2], stride } }
        else { Conv { kind: Kind::Full(w, b), i: shape[1], k: shape[2], stride } })
    }

    fn outputs(&self) -> usize {
        match &self.kind { Kind::Full(_, b) => b.len(), Kind::Mixed(_, p) => p.outputs() }
    }

    /// The rows of an input h high that output rows y are made from.
    fn needs(&self, y: &Rows, h: usize) -> Rows {
        let r = self.k / 2;
        (y.start * self.stride).saturating_sub(r)..((y.end - 1) * self.stride + r + 1).min(h)
    }

    /// relu: nothing below zero leaves.
    fn run<'a>(&self, x: &Band, y: Rows, relu: bool) -> Band<'a> {
        assert_eq!(x.c, self.i);
        let (k, r, s) = (self.k, self.k / 2, self.stride);
        let (n, ow) = (y.len(), x.w.div_ceil(s));
        let mut o = Band::new(self.outputs(), x.h.div_ceil(s), ow, y.clone());
        // the rows of one plane that are needed, with a border of zeros, each row split into every s-th column
        let pw = (x.w + 2 * r).div_ceil(s);
        let row = pw * s;
        let plane = ((n - 1) * s + k) * row;
        let fill = |c: usize, o: &mut [f32]| {
            for (j, o) in o.chunks_exact_mut(row).enumerate() {
                let y = (y.start * s + j).wrapping_sub(r);
                if y >= x.h { o.fill(0.0); continue }
                let x = x.rows(c, &(y..y + 1));
                if s == 1 {
                    o[..r].fill(0.0);
                    o[r..r + x.len()].copy_from_slice(x);
                    o[r + x.len()..].fill(0.0);
                } else {
                    o.fill(0.0);
                    (0..s).for_each(|q| { let i = (q + s - r % s) % s; o[q * pw + (i + r) / s..].iter_mut().zip(x[i..].iter().step_by(s)).for_each(|(o, v)| *o = *v) })
                }
            }
        };
        let taps_of = |w: &[f32], base: usize| -> Vec<(usize, f32)> { w.iter().enumerate().map(|(q, w)| (base + q / k * row + q % k % s * pw + q % k / s, *w)).collect() };
        let m = n * ow;
        match &self.kind {
            Kind::Full(w, b) => {
                let mut t = work(plane * x.c);
                t[..plane * x.c].chunks_exact_mut(plane).enumerate().for_each(|(c, t)| fill(c, t));
                for ((o, w), b) in o.own().chunks_exact_mut(m).zip(w.chunks_exact(x.c * k * k)).zip(b) {
                    let list: Vec<_> = w.chunks_exact(k * k).enumerate().flat_map(|(i, w)| taps_of(w, i * plane)).collect();
                    taps(&t, &list, row * s, ow, *b, relu, o);
                }
                done(t);
            }
            Kind::Mixed(w, p) => {
                let (mut t, mut mid) = (work(plane), work(m * x.c));
                for (c, (mid, w)) in mid.chunks_exact_mut(m).zip(w.chunks_exact(k * k)).enumerate() {
                    fill(c, &mut t[..plane]);
                    taps(&t, &taps_of(w, 0), row * s, ow, 0.0, false, mid);
                }
                // SAFETY: the output is this band's own
                unsafe { p.run(&mid, m, Place::new(&mut o.own()[..m * p.outputs()]), m, m, relu) }
                done(t);
                done(mid);
            }
        }
        o
    }
}

/// Both ranges and what lies between.
fn hull(a: Rows, b: Rows) -> Rows { a.start.min(b.start)..a.end.max(b.end) }

struct Enc {
    a: Conv,
    b: Conv,
    proj: Option<Conv>,
}

impl Enc {
    /// h: height of the input
    fn rows<'a>(&self, x: Source, h: usize, y: Rows) -> Band<'a> {
        let mid = self.b.needs(&y, h.div_ceil(self.a.stride));
        let x = x(hull(self.a.needs(&mid, h), self.proj.as_ref().map_or(y.clone(), |p| p.needs(&y, h))));
        let o = self.b.run(&self.a.run(&x, mid, true), y.clone(), false);
        let sum = |a: f32, b: f32| (a + b).max(0.0);
        match &self.proj { Some(p) => o.with(&p.run(&x, y, false), sum), None => o.with(&x, sum) }
    }
}

/// Two convolutions and a skip.
struct Block(Conv, Conv);

impl Block {
    fn load(c: &Cfb, n: &str) -> Result<Block, String> {
        Ok(Block(Conv::load(c, &format!("{n}.conv0"), 1)?, Conv::load(c, &format!("{n}.conv1"), 1)?))
    }
    fn rows<'a>(&self, x: Source, h: usize, y: Rows) -> Band<'a> {
        let mid = self.1.needs(&y, h);
        let x = x(hull(self.0.needs(&mid, h), y.clone()));
        self.1.run(&self.0.run(&x, mid, true), y, false).with(&x, |a, b| a + b)
    }
}

struct Dec {
    block: Block,
    /// four outputs for each channel: the 2 x 2 pixels every pixel becomes
    up: Point,
    proj: Conv,
}

impl Dec {
    fn load(c: &Cfb, p: &str) -> Result<Dec, String> {
        // ConvTranspose2d weights: in x out x 2 x 2
        let (w, b) = (c.f32(&format!("{p}.upsample.weight"))?, c.f32(&format!("{p}.upsample.bias"))?);
        let n = b.len() * 4;
        let turned: Vec<f32> = (0..w.len()).map(|q| w[q % (w.len() / n) * n + q / (w.len() / n)]).collect();
        Ok(Dec { block: Block::load(c, &format!("{p}.decode_conv"))?, up: Point::new(&turned, &(0..n).map(|q| b[q / 4]).collect::<Vec<_>>()), proj: Conv::load(c, &format!("{p}.proj_conv"), 1)? })
    }

    /// h: height of x; the skip is twice as high.
    fn rows<'a>(&self, x: Source, skip: Source, h: usize, y: Rows) -> Band<'a> {
        let x = self.block.rows(x, h, y.start / 2..y.end.div_ceil(2));
        let (n, w) = (x.step(), x.w);
        let mut t = work(self.up.outputs() * n);
        // SAFETY: this memory is this call's own
        unsafe { self.up.run(x.d(), n, Place::new(&mut t[..self.up.outputs() * n]), n, n, false) };
        let mut o = Band::new(self.up.outputs() / 4, h * 2, w * 2, y.clone());
        let m = o.step();
        for (o, t) in o.own().chunks_exact_mut(m).zip(t.chunks_exact(n * 4)) {
            for (y, line) in y.clone().zip(o.chunks_exact_mut(w * 2)) {
                let (a, b) = t[y % 2 * 2 * n..][..2 * n].split_at(n);
                let at = (y / 2 - x.y.start) * w;
                line.chunks_exact_mut(2).zip(&a[at..]).zip(&b[at..]).for_each(|((o, a), b)| { o[0] = *a; o[1] = *b });
            }
        }
        done(t);
        let s = skip(self.proj.needs(&y, h * 2));
        o.with(&self.proj.run(&s, y, true), |a, b| a + b)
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
            Dec::load(c, &format!("dec{s}"))
        }).collect::<Result<Vec<_>, String>>()?;
        Ok(Net { c0: Conv::load(c, "conv0", 1)?, enc, mid: Conv::load(c, "encdec", 1)?, dec, out0: Block::load(c, "out0")?, out1: Conv::load(c, "out1", 1)? })
    }

    fn forward(&self, x: &T) -> T {
        let whole = TILE;
        // worked out again where it is needed: that is quicker than fetching it from memory
        let first = |y: Rows| self.c0.run(&x.all(), y, true);
        let mut skips = vec![T::made(64, whole / 2, whole / 2, 16, |y| self.enc[0][1].rows(&|y| self.enc[0][0].rows(&first, whole, y), whole / 2, y))];
        for s in &self.enc[1..] {
            let mut y: Option<T> = None;
            for e in s {
                let from = y.as_ref().unwrap_or_else(|| skips.last().unwrap());
                let h = from.h.div_ceil(e.a.stride);
                y = Some(T::made(e.b.outputs(), h, h, (h / 16).max(4), |y| e.rows(&|_| from.all(), from.h, y)));
            }
            skips.extend(y);
        }
        let x4 = skips.pop().unwrap();
        let mut y = T::made(self.mid.outputs(), x4.h, x4.w, 4, |y| self.mid.run(&x4.all(), y, true));
        for d in &self.dec[..3] {
            let skip = skips.pop().unwrap();
            y = T::made(d.up.outputs() / 4, skip.h, skip.w, (skip.h / 16).max(8), |r| d.rows(&|_| y.all(), &|_| skip.all(), y.h, r));
        }
        let last = |r: Rows| self.dec[3].rows(&|_| y.all(), &first, whole / 2, r);
        T::made(4, whole, whole, 16, |r| {
            let o = self.out0.rows(&last, whole, self.out1.needs(&r, whole));
            self.out1.run(&o, r, false).with(&x.all(), |a, b| a + b)
        })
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
        let one_tile = |t: usize| -> Vec<f32> {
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
            let y = self.forward(&x);
            (0..4 * step).flat_map(|r| y.d[(r / step * TILE + r % step + OVERLAP) * TILE + OVERLAP..][..step].iter().copied()).collect()
        };
        let next = AtomicUsize::new(0);
        let mut tiles: Vec<(usize, Vec<f32>)> = (0..AT_ONCE).into_par_iter().with_max_len(1).flat_map_iter(|_| {
            let mut o = vec![];
            loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= ny * nx { break o }
                o.push((t, one_tile(t)));
            }
        }).collect();
        tiles.sort_by_key(|t| t.0);
        SPARE.lock().unwrap().clear();
        rayon::broadcast(|_| WORK.take());
        let (st, one) = (strength as f32, 1.0 - strength as f32);
        let done: Vec<Img> = planes.iter().enumerate().map(|(c, p)| {
            let mut pred = Img::new(h, w, 1);
            pred.d.par_chunks_mut(w).enumerate().for_each(|(y, r)| {
                for (x, v) in r.iter_mut().enumerate() {
                    *v = tiles[y / step * nx + x / step].1[(c * step + y % step) * step + x % step] * ig - io;
                }
            });
            let (lp, lo) = (gaussian(&pred, KEEP_SIGMA, Border::Reflect), gaussian(p, KEEP_SIGMA, Border::Reflect));
            pred.d.par_iter_mut().zip(&lp.d).zip(&lo.d).zip(&p.d).for_each(|(((v, lp), lo), p)| *v = lo + st * (*v - lp) + one * (p - lo));
            pred
        }).collect();
        drop(tiles);
        let mut out = cfa.clone();
        out.d.par_chunks_mut(cfa.w).take(h * 2).enumerate().for_each(|(y, r)| {
            let y = if fy { h * 2 - 1 - y } else { y };
            for (x, v) in r[..w * 2].iter_mut().enumerate() {
                let x = if fx { w * 2 - 1 - x } else { x };
                *v = done[y % 2 * 2 + x % 2].d[y / 2 * w + x / 2];
            }
        });
        out
    }
}
