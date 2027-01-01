//! The two small networks that look at a photo for CineForge: Depth Anything V2 Small (near and far) and the image half of SigLIP 2
//! base (what the picture shows). They only measure; no pixel of a photo comes from them.
use cf_core::fast::Fast;
use cf_core::cfb::Cfb;
use cf_core::{ops, Img};
use rayon::prelude::*;
use std::path::Path;

/// A place several threads write to, each its own part.
#[derive(Clone, Copy)]
struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    fn at(self, i: usize) -> *mut f32 { self.0.wrapping_add(i) }
}

/// c = a b for row-major a (n x k) and b given by its strides. The longer side of c is shared out, so that little is packed twice.
fn matmul(a: &[f32], k: usize, b: &[f32], (rsb, csb): (isize, isize), m: usize, c: &mut [f32]) {
    let n = a.len() / k;
    assert!(c.len() == n * m && b.len() >= (k - 1) * rsb as usize + (m - 1) * csb as usize + 1);
    let (side, out) = (n.max(m), Out(c.as_mut_ptr()));
    let step = side.div_ceil(rayon::current_num_threads() * 2).next_multiple_of(16);
    (0..side.div_ceil(step)).into_par_iter().for_each(|t| {
        let (i, len) = (t * step, step.min(side - t * step));
        // parts do not overlap and lie inside the slices checked above
        unsafe {
            if m >= n { matrixmultiply::sgemm(n, k, len, 1.0, a.as_ptr(), k as isize, 1, b.as_ptr().offset(i as isize * csb), rsb, csb, 0.0, out.at(i), m as isize, 1) }
            else { matrixmultiply::sgemm(len, k, m, 1.0, a.as_ptr().add(i * k), k as isize, 1, b.as_ptr(), rsb, csb, 0.0, out.at(i * m), m as isize, 1) }
        }
    });
}

/// y = gain (W x) + bias on every row.
struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    fn load(c: &Cfb, n: &str) -> Result<Linear, String> {
        let (mut w, b) = (c.f32(&format!("{n}.w"))?, c.f32(&format!("{n}.b"))?);
        let inp = w.len() / b.len();
        if c.has(&format!("{n}.g")) {
            for (r, g) in w.chunks_exact_mut(inp).zip(c.f32(&format!("{n}.g"))?) { r.iter_mut().for_each(|v| *v *= g) }
        }
        Ok(Linear { w, b })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let (m, k) = (self.b.len(), self.w.len() / self.b.len());
        let mut y = vec![0f32; x.len() / k * m];
        matmul(x, k, &self.w, (1, k as isize), m, &mut y);
        y.par_chunks_mut(m).for_each(|r| r.iter_mut().zip(&self.b).for_each(|(v, b)| *v += b));
        y
    }
}

struct Norm {
    g: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(c: &Cfb, n: &str) -> Result<Norm, String> {
        Ok(Norm { g: c.f32(&format!("{n}.g"))?, b: c.f32(&format!("{n}.b"))? })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let n = self.g.len();
        let mut y = x.to_vec();
        y.par_chunks_mut(n).for_each(|r| {
            let m = r.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            let s = (r.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n as f64 + 1e-6).sqrt();
            for ((v, g), b) in r.iter_mut().zip(&self.g).zip(&self.b) { *v = ((*v as f64 - m) / s) as f32 * g + b }
        });
        y
    }
}

const HEAD: usize = 64;

/// e^x for x <= 0, to 2e-7: 2^whole by its bits, the rest by a polynomial. Written so that the compiler can do several at once.
fn exp(x: f32) -> f32 {
    let y = x.max(-87.0) * std::f32::consts::LOG2_E;
    let n = (y - 0.5) as i32;
    let r = (y - n as f32) * std::f32::consts::LN_2;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    p * f32::from_bits(((n + 127) << 23) as u32)
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

impl Attention {
    fn load(c: &Cfb, n: &str, out: &str) -> Result<Attention, String> {
        let l = |s: &str| Linear::load(c, &format!("{n}.{s}"));
        Ok(Attention { q: l("q_proj")?, k: l("k_proj")?, v: l("v_proj")?, o: l(out)? })
    }

    /// `ask` looks at `x`.
    fn run(&self, ask: &[f32], x: &[f32]) -> Vec<f32> {
        let dim = self.q.b.len();
        let (q, k, v) = (self.q.run(ask), self.k.run(x), self.v.run(x));
        let (n, m) = (q.len() / dim, k.len() / dim);
        // every head in parts small enough for the processor's own memory
        let rows = 64;
        let parts = n.div_ceil(rows);
        let mut y = vec![0f32; n * dim];
        let (d, out) = (dim as isize, Out(y.as_mut_ptr()));
        (0..dim / HEAD * parts).into_par_iter().for_each_init(|| vec![0f32; rows * m], |a, t| {
            let (h, i) = (t / parts * HEAD, t % parts * rows);
            let r = rows.min(n - i);
            let a = &mut a[..r * m];
            // whole rows of q, k, v and y, and every head inside its row
            unsafe { matrixmultiply::sgemm(r, HEAD, m, 1.0 / (HEAD as f32).sqrt(), q.as_ptr().add(i * dim + h), d, 1, k.as_ptr().add(h), 1, d, 0.0, a.as_mut_ptr(), m as isize, 1) };
            for row in a.chunks_exact_mut(m) {
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                row.iter_mut().for_each(|v| *v = exp(*v - top));
                let s = 1.0 / row.iter().sum::<f32>();
                row.iter_mut().for_each(|v| *v *= s);
            }
            unsafe { matrixmultiply::sgemm(r, m, HEAD, 1.0, a.as_ptr(), m as isize, 1, v.as_ptr().add(h), d, 1, 0.0, out.at(i * dim + h), d, 1) };
        });
        self.o.run(&y)
    }
}

struct Mlp {
    a: Linear,
    b: Linear,
    tanh: bool,
}

impl Mlp {
    fn load(c: &Cfb, n: &str, tanh: bool) -> Result<Mlp, String> {
        Ok(Mlp { a: Linear::load(c, &format!("{n}.fc1"))?, b: Linear::load(c, &format!("{n}.fc2"))?, tanh })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.a.run(x);
        let t = self.tanh;
        y.par_iter_mut().with_min_len(1024).for_each(|v| {
            let x = *v;
            *v = if t { 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).qtanh()) } else { 0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2)) };
        });
        self.b.run(&y)
    }
}

struct Layer {
    n1: Norm,
    att: Attention,
    n2: Norm,
    mlp: Mlp,
}

fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y).with_min_len(4096).for_each(|(a, b)| *a += b)
}

impl Layer {
    fn run(&self, x: &mut [f32]) {
        let n = self.n1.run(x);
        add(x, &self.att.run(&n, &n));
        add(x, &self.mlp.run(&self.n2.run(x)));
    }
}

/// Channels first, as the networks store them.
#[derive(Clone)]
struct T {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    /// input channels, kernel side, step
    i: usize,
    k: usize,
    s: usize,
}

impl Conv {
    fn load(c: &Cfb, n: &str, s: usize) -> Result<Conv, String> {
        let name = format!("{n}.w");
        let sh = c.get(&name)?.shape.clone();
        let bias = format!("{n}.b");
        Ok(Conv { w: c.f32(&name)?, b: if c.has(&bias) { c.f32(&bias)? } else { vec![0.0; sh[0]] }, i: sh[1], k: sh[2], s })
    }

    /// pad: zeros around the picture.
    fn run(&self, x: &T, pad: usize) -> T {
        let (o, k, s) = (self.b.len(), self.k, self.s);
        let (h, w) = ((x.h + 2 * pad - k) / s + 1, (x.w + 2 * pad - k) / s + 1);
        let (n, band) = (self.i * k * k, h.div_ceil(rayon::current_num_threads() * 2).max(1));
        let parts: Vec<Vec<f32>> = (0..h.div_ceil(band)).into_par_iter().map(|t| {
            let (y0, rows) = (t * band, band.min(h - t * band));
            // every pixel's neighbourhood as a column
            let mut col = vec![0f32; n * rows * w];
            for (j, r) in col.chunks_exact_mut(rows * w).enumerate() {
                let (c, ky, kx) = (j / (k * k), j / k % k, j % k);
                for (y, r) in r.chunks_exact_mut(w).enumerate() {
                    let sy = ((y0 + y) * s + ky).wrapping_sub(pad);
                    if sy >= x.h { continue }
                    let src = &x.d[(c * x.h + sy) * x.w..][..x.w];
                    for (i, v) in r.iter_mut().enumerate() { if let Some(p) = src.get((i * s + kx).wrapping_sub(pad)) { *v = *p } }
                }
            }
            let m = rows * w;
            let mut y = vec![0f32; o * m];
            unsafe { matrixmultiply::sgemm(o, n, m, 1.0, self.w.as_ptr(), n as isize, 1, col.as_ptr(), m as isize, 1, 0.0, y.as_mut_ptr(), m as isize, 1) };
            y.chunks_exact_mut(m).zip(&self.b).for_each(|(r, b)| r.iter_mut().for_each(|v| *v += b));
            y
        }).collect();
        let mut d = vec![0f32; o * h * w];
        d.par_chunks_mut(h * w).enumerate().for_each(|(c, out)| {
            for (dst, p) in out.chunks_mut(band * w).zip(&parts) { dst.copy_from_slice(&p[c * dst.len()..][..dst.len()]) }
        });
        T { c: o, h, w, d }
    }

    /// Each pixel becomes a k x k tile (a transposed convolution whose step is its size).
    fn grow(&self, x: &T) -> T {
        let (o, k) = (self.i, self.k);
        let (h, w) = (x.h * k, x.w * k);
        let mut d = vec![0f32; o * h * w];
        d.par_chunks_mut(h * w).enumerate().for_each(|(c, out)| for (i, v) in out.iter_mut().enumerate() {
            let (y, p) = (i / w, i % w);
            *v = self.b[c] + (0..x.c).map(|j| x.d[(j * x.h + y / k) * x.w + p / k] * self.w[((j * o + c) * k + y % k) * k + p % k]).sum::<f32>();
        });
        T { c: o, h, w, d }
    }
}

impl T {
    fn relu(mut self) -> T {
        self.d.par_iter_mut().with_min_len(4096).for_each(|v| *v = v.max(0.0));
        self
    }

    /// Linear enlargement that keeps the corners in place.
    fn resize(&self, h: usize, w: usize) -> T {
        let pos = |i: usize, n: usize, m: usize| { let f = i as f32 * (n - 1) as f32 / (m - 1) as f32; let j = (f as usize).min(n - 2); (j, f - j as f32) };
        let xs: Vec<_> = (0..w).map(|i| pos(i, self.w, w)).collect();
        let mut d = vec![0f32; self.c * h * w];
        d.par_chunks_mut(w).enumerate().for_each(|(r, o)| {
            let (c, (y, t)) = (r / h, pos(r % h, self.h, h));
            let (a, b) = self.d[(c * self.h + y) * self.w..][..2 * self.w].split_at(self.w);
            for (v, &(x, u)) in o.iter_mut().zip(&xs) { *v = (1.0 - t) * ((1.0 - u) * a[x] + u * a[x + 1]) + t * ((1.0 - u) * b[x] + u * b[x + 1]) }
        });
        T { c: self.c, h, w, d }
    }
}

/// A picture squeezed to a square and shifted to what the network was trained on.
fn square(x: &Img, side: usize, mean: [f32; 3], std: [f32; 3]) -> T {
    let s = ops::resize_area(x, side, side);
    T { c: 3, h: side, w: side, d: (0..3).flat_map(|c| s.d.iter().skip(c).step_by(3).map(move |v| (v.clamp(0.0, 1.0) - mean[c]) / std[c])).collect() }
}

/// Patches as rows.
fn tokens(x: T) -> Vec<f32> {
    let n = x.h * x.w;
    (0..n).flat_map(|i| (0..x.c).map(move |c| (c, i))).map(|(c, i)| x.d[c * n + i]).collect()
}

/// weight and bias names differ between the two: (layer prefix, first norm, second norm, attention, its output)
fn layers(c: &Cfb, names: [&str; 5], tanh: bool) -> Result<Vec<Layer>, String> {
    (0..12).map(|i| {
        let n = |s: &str| format!("{}.{i}.{s}", names[0]);
        Ok(Layer { n1: Norm::load(c, &n(names[1]))?, att: Attention::load(c, &n(names[3]), names[4])?, n2: Norm::load(c, &n(names[2]))?, mlp: Mlp::load(c, &n("mlp"), tanh)? })
    }).collect()
}

struct Residual(Conv, Conv);

impl Residual {
    fn run(&self, x: T) -> T {
        let mut y = self.1.run(&self.0.run(&x.clone().relu(), 1).relu(), 1);
        add(&mut y.d, &x.d);
        y
    }
}

struct Fuse {
    /// Brings in the finer features; the coarsest step has none.
    side: Option<Residual>,
    main: Residual,
    proj: Conv,
}

pub struct Depth {
    patch: Conv,
    /// First row: the class token with its position.
    class: Vec<f32>,
    position: Vec<f32>,
    layers: Vec<Layer>,
    norm: Norm,
    proj: Vec<Conv>,
    resize: [Option<Conv>; 4],
    thin: Vec<Conv>,
    fuse: Vec<Fuse>,
    head: [Conv; 3],
}

pub const DEPTH_SIDE: usize = 518;

impl Depth {
    pub fn load(f: &Path) -> Result<Depth, String> {
        let c = &Cfb::open(f)?;
        let conv = |n: String, s| Conv::load(c, &n, s);
        let (neck, fus) = ("neck.reassemble_stage.layers", "neck.fusion_stage.layers");
        let fuse = (0..4).map(|i| {
            let r = |k: u8| Ok::<_, String>(Residual(conv(format!("{fus}.{i}.residual_layer{k}.convolution1"), 1)?, conv(format!("{fus}.{i}.residual_layer{k}.convolution2"), 1)?));
            Ok(Fuse { side: if i > 0 { Some(r(1)?) } else { None }, main: r(2)?, proj: conv(format!("{fus}.{i}.projection"), 1)? })
        }).collect::<Result<Vec<_>, String>>()?;
        Ok(Depth {
            patch: conv("backbone.embeddings.patch_embeddings.projection".into(), 14)?,
            class: c.f32("token")?.iter().zip(c.f32("position_class")?).map(|(a, b)| a + b).collect(),
            position: c.f32("position")?,
            layers: layers(c, ["backbone.encoder.layer", "norm1", "norm2", "attention", "o_proj"], false)?,
            norm: Norm::load(c, "backbone.layernorm")?,
            proj: (0..4).map(|i| conv(format!("{neck}.{i}.projection"), 1)).collect::<Result<_, _>>()?,
            resize: [Some(conv(format!("{neck}.0.resize"), 4)?), Some(conv(format!("{neck}.1.resize"), 2)?), None, Some(conv(format!("{neck}.3.resize"), 2)?)],
            thin: (0..4).map(|i| conv(format!("neck.convs.{i}"), 1)).collect::<Result<_, _>>()?,
            fuse,
            head: [conv("head.conv1".into(), 1)?, conv("head.conv2".into(), 1)?, conv("head.conv3".into(), 1)?],
        })
    }

    /// Inverse depth, in the network's own units.
    fn forward(&self, x: &T) -> T {
        let p = self.patch.run(x, 0);
        let (h, w) = (p.h, p.w);
        let mut t = tokens(p);
        add(&mut t, &self.position);
        let mut t = [&self.class[..], &t].concat();
        let mut maps = vec![];
        for (i, l) in self.layers.iter().enumerate() {
            l.run(&mut t);
            if i % 3 == 2 {
                let n = self.norm.run(&t);
                let (k, dim) = (maps.len(), self.class.len());
                let grid = T { c: dim, h, w, d: (0..dim).flat_map(|c| n[dim..].iter().skip(c).step_by(dim)).copied().collect() };
                let y = self.proj[k].run(&grid, 0);
                let y = match &self.resize[k] { Some(r) if k < 2 => r.grow(&y), Some(r) => r.run(&y, 1), None => y };
                maps.push(self.thin[k].run(&y, 1));
            }
        }
        let mut y = maps.pop().unwrap();
        for f in &self.fuse {
            if let Some(s) = &f.side { add(&mut y.d, &s.run(maps.pop().unwrap()).d) }
            y = f.main.run(y);
            let (h, w) = maps.last().map_or((y.h * 2, y.w * 2), |m| (m.h, m.w));
            y = f.proj.run(&y.resize(h, w), 0);
        }
        let y = self.head[0].run(&y, 1).resize(x.h, x.w);
        self.head[2].run(&self.head[1].run(&y, 1).relu(), 0).relu()
    }

    /// Display-coded picture to nearness (1 nearest, 0 farthest, within this photo) on a square, and the relief: the share of the
    /// nearest point's inverse depth that the scene spans. Near 0 everything is at one distance.
    pub fn nearness(&self, x: &Img) -> (Img, f64) {
        let d = self.forward(&square(x, DEPTH_SIDE, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])).d;
        let (lo, hi) = (ops::percentile(&d, 2.0), ops::percentile(&d, 98.0));
        let span = (hi - lo).max(1e-6);
        (Img { h: DEPTH_SIDE, w: DEPTH_SIDE, c: 1, d: d.iter().map(|&v| ((v as f64 - lo) / span).clamp(0.0, 1.0) as f32).collect() }, (hi - lo) / hi.max(1e-6))
    }
}

pub struct Embed {
    patch: Conv,
    position: Vec<f32>,
    layers: Vec<Layer>,
    norm: Norm,
    /// What the last step asks the picture.
    probe: Vec<f32>,
    att: Attention,
    norm2: Norm,
    mlp: Mlp,
}

impl Embed {
    pub fn load(f: &Path) -> Result<Embed, String> {
        let c = &Cfb::open(f)?;
        Ok(Embed {
            patch: Conv::load(c, "embeddings.patch_embedding", 16)?,
            position: c.f32("position")?,
            layers: layers(c, ["encoder.layers", "layer_norm1", "layer_norm2", "self_attn", "out_proj"], true)?,
            norm: Norm::load(c, "post_layernorm")?,
            probe: c.f32("token")?,
            att: Attention::load(c, "head.attention", "out_proj")?,
            norm2: Norm::load(c, "head.layernorm")?,
            mlp: Mlp::load(c, "head.mlp", true)?,
        })
    }

    /// Display-coded picture to a unit vector: pictures that show alike things point alike ways.
    pub fn run(&self, x: &Img) -> Vec<f32> {
        let mut t = tokens(self.patch.run(&square(x, 224, [0.5; 3], [0.5; 3]), 0));
        add(&mut t, &self.position);
        self.layers.iter().for_each(|l| l.run(&mut t));
        let mut y = self.att.run(&self.probe, &self.norm.run(&t));
        let more = self.mlp.run(&self.norm2.run(&y));
        add(&mut y, &more);
        let n = y.iter().map(|v| (v * v) as f64).sum::<f64>().sqrt().max(1e-9) as f32;
        y.iter().map(|v| v / n).collect()
    }
}
