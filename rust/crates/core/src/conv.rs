//! The inner loops of small convolution networks, eight numbers at a time.

/// Eight f32 side by side.
trait Lanes: Copy {
    unsafe fn splat(v: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    /// self + a b
    unsafe fn plus(self, a: Self, b: Self) -> Self;
    unsafe fn max0(self) -> Self;
}

impl Lanes for [f32; 8] {
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self { [v; 8] }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self { unsafe { (p as *const Self).read_unaligned() } }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) { unsafe { (p as *mut Self).write_unaligned(self) } }
    #[inline(always)]
    unsafe fn plus(mut self, a: Self, b: Self) -> Self { for i in 0..8 { self[i] += a[i] * b[i] } self }
    #[inline(always)]
    unsafe fn max0(self) -> Self { self.map(|v| v.max(0.0)) }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    impl super::Lanes for __m256 {
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self { unsafe { _mm256_set1_ps(v) } }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self { unsafe { _mm256_loadu_ps(p) } }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) { unsafe { _mm256_storeu_ps(p, self) } }
        #[inline(always)]
        unsafe fn plus(self, a: Self, b: Self) -> Self { unsafe { _mm256_fmadd_ps(a, b, self) } }
        #[inline(always)]
        unsafe fn max0(self) -> Self { unsafe { _mm256_max_ps(self, _mm256_setzero_ps()) } }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;
    impl super::Lanes for [float32x4_t; 2] {
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self { unsafe { [vdupq_n_f32(v); 2] } }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self { unsafe { [vld1q_f32(p), vld1q_f32(p.add(4))] } }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) { unsafe { vst1q_f32(p, self[0]); vst1q_f32(p.add(4), self[1]) } }
        #[inline(always)]
        unsafe fn plus(self, a: Self, b: Self) -> Self { unsafe { [vfmaq_f32(self[0], a[0], b[0]), vfmaq_f32(self[1], a[1], b[1])] } }
        #[inline(always)]
        unsafe fn max0(self) -> Self { unsafe { let z = vdupq_n_f32(0.0); [vmaxq_f32(self[0], z), vmaxq_f32(self[1], z)] } }
    }
}

trait Work {
    unsafe fn go<L: Lanes>(self);
}

/// Runs the work with the best instructions this processor has.
fn run<W: Work>(w: W) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide<W: Work>(w: W) { unsafe { w.go::<std::arch::x86_64::__m256>() } }
        // SAFETY: the processor was just asked for both
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") { return unsafe { wide(w) } }
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { w.go::<[std::arch::aarch64::float32x4_t; 2]>() };
    #[allow(unreachable_code)]
    unsafe { w.go::<[f32; 8]>() }
}

/// Outputs worked on together, and pixels side by side.
const M: usize = 6;
const P: usize = 16;
/// Strips of pixels copied together, so that they stay in the processor's own memory.
const STRIPS: usize = 8;

/// Every pixel's output channels = weights x its input channels + bias.
pub struct Point {
    /// groups of M outputs: for every input, its weight in each
    w: Vec<f32>,
    b: Vec<f32>,
    i: usize,
}

impl Point {
    /// w: out x in
    pub fn new(w: &[f32], b: &[f32]) -> Point {
        let i = w.len() / b.len();
        assert_eq!(w.len(), i * b.len());
        let mut p = vec![0.0; b.len().div_ceil(M) * M * i];
        for (c, r) in w.chunks_exact(i).enumerate() {
            for (j, v) in r.iter().enumerate() { p[(c / M * i + j) * M + c % M] = *v }
        }
        Point { w: p, b: b.to_vec(), i }
    }

    pub fn outputs(&self) -> usize { self.b.len() }

    /// The first n numbers of every plane. x: in planes, each starting `from` numbers after the one before it; o: out planes, `step` apart.
    /// # Safety
    /// Nothing else may use those numbers meanwhile.
    pub unsafe fn run(&self, x: &[f32], from: usize, o: Place, step: usize, n: usize, relu: bool) {
        assert!(n <= from && x.len() >= (self.i - 1) * from + n);
        run(PointWork { p: self, x, from, o, step, n, relu })
    }
}

/// Numbers several threads write to, each its own part.
#[derive(Clone, Copy)]
pub struct Place(*mut f32);
// SAFETY: whoever writes through it promises that the parts do not overlap
unsafe impl Send for Place {}
unsafe impl Sync for Place {}

impl Place {
    pub fn new(o: &mut [f32]) -> Place { Place(o.as_mut_ptr()) }
    /// # Safety
    /// The place moved to must lie inside the same numbers.
    pub unsafe fn at(self, i: usize) -> Place { Place(unsafe { self.0.add(i) }) }
    /// # Safety
    /// The n numbers from here must exist and nothing else may use them meanwhile.
    pub unsafe fn slice<'a>(self, n: usize) -> &'a mut [f32] { unsafe { std::slice::from_raw_parts_mut(self.0, n) } }
}

struct PointWork<'a> {
    p: &'a Point,
    x: &'a [f32],
    from: usize,
    o: Place,
    step: usize,
    n: usize,
    relu: bool,
}

thread_local! {
    static PACK: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(vec![]) };
}

impl Work for PointWork<'_> {
    #[inline(always)]
    unsafe fn go<L: Lanes>(self) {
        let PointWork { p, x, from, o, step, n, relu } = self;
        let (i, out) = (p.i, p.b.len());
        // few inputs are read where they are; many would push each other out of the cache
        let packed = i > 32 || n % P != 0;
        let mut pack = PACK.take();
        if packed { pack.resize(STRIPS * P * i, 0.0) }
        for s in (0..n).step_by(STRIPS * P) {
            let len = (STRIPS * P).min(n - s);
            if packed {
                for j in 0..i {
                    let (v, rest) = x[j * from + s..][..len].as_chunks::<P>();
                    for (k, v) in v.iter().enumerate() { *pack[(k * i + j) * P..].first_chunk_mut::<P>().unwrap() = *v }
                    pack[..STRIPS * P * i][if rest.is_empty() { 0..0 } else { let at = (v.len() * i + j) * P; at..at + rest.len() }].copy_from_slice(rest);
                }
            }
            for (g, w) in p.w.chunks_exact(M * i).enumerate() {
                let b: [f32; M] = std::array::from_fn(|m| p.b.get(g * M + m).copied().unwrap_or(0.0));
                for k in 0..len.div_ceil(P) {
                    let (q, next) = if packed { (&pack[k * i * P..][..i * P], P) } else { (&x[s + k * P..][..(i - 1) * from + P], from) };
                    // SAFETY: w and q walk over exactly the parts just cut; the caller answers for o
                    unsafe {
                        let mut a: [[L; 2]; M] = [[L::splat(0.0); 2]; M];
                        for m in 0..M { a[m] = [L::splat(b[m]); 2] }
                        let (mut w, mut q) = (w.as_ptr(), q.as_ptr());
                        for _ in 0..i {
                            let (x0, x1) = (L::load(q), L::load(q.add(8)));
                            for m in 0..M {
                                let v = L::splat(*w.add(m));
                                a[m] = [a[m][0].plus(x0, v), a[m][1].plus(x1, v)];
                            }
                            (w, q) = (w.add(M), q.wrapping_add(next));
                        }
                        let l = P.min(len - k * P);
                        for m in 0..M.min(out - g * M) {
                            let [mut u, mut v] = a[m];
                            if relu { (u, v) = (u.max0(), v.max0()) }
                            let to = o.at((g * M + m) * step + s + k * P).0;
                            let mut t = [0f32; P];
                            let d = if l == P { to } else { t.as_mut_ptr() };
                            u.store(d);
                            v.store(d.add(8));
                            if l < P { std::ptr::copy_nonoverlapping(d, to, l) }
                        }
                    }
                }
            }
        }
        PACK.set(pack);
    }
}

/// Narrowest picture `taps` takes.
pub const TAPS_MIN: usize = 32;

/// o[y][x] = bias + the sum over taps of weight * src[y step + x + offset].
pub fn taps(src: &[f32], taps: &[(usize, f32)], step: usize, w: usize, bias: f32, relu: bool, o: &mut [f32]) {
    let h = o.len() / w;
    assert!(w >= TAPS_MIN && o.len() == h * w && taps.iter().all(|t| (h - 1) * step + w + t.0 <= src.len()));
    run(TapsWork { src, taps, step, w, bias, relu, o })
}

struct TapsWork<'a> {
    src: &'a [f32],
    taps: &'a [(usize, f32)],
    step: usize,
    w: usize,
    bias: f32,
    relu: bool,
    o: &'a mut [f32],
}

impl Work for TapsWork<'_> {
    #[inline(always)]
    unsafe fn go<L: Lanes>(self) {
        for (y, o) in self.o.chunks_exact_mut(self.w).enumerate() {
            for x in (0..self.w).step_by(32) {
                // the last part may overlap the one before it
                let x = x.min(self.w - 32);
                // SAFETY: `taps` checked that every tap's whole picture lies inside src
                unsafe {
                    let (s, mut a) = (self.src.as_ptr().add(y * self.step + x), [L::splat(self.bias); 4]);
                    for (d, k) in self.taps {
                        let (p, k) = (s.add(*d), L::splat(*k));
                        a = [a[0].plus(L::load(p), k), a[1].plus(L::load(p.add(8)), k), a[2].plus(L::load(p.add(16)), k), a[3].plus(L::load(p.add(24)), k)];
                    }
                    let d = o.as_mut_ptr().add(x);
                    for (i, v) in a.into_iter().enumerate() { (if self.relu { v.max0() } else { v }).store(d.add(i * 8)) }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(n: usize, seed: u32) -> Vec<f32> { crate::rng::Rng::new(seed).normals(n) }

    #[test]
    fn same_as_written_out() {
        for (i, c, n) in [(1, 1, 5), (7, 13, 300), (64, 24, 1000)] {
            let (x, w, b) = (numbers(i * n, 1), numbers(i * c, 2), numbers(c, 3));
            let mut o = vec![9.0; c * n];
            unsafe { Point::new(&w, &b).run(&x, n, Place::new(&mut o), n, n, false) };
            for (k, v) in o.iter().enumerate() {
                let want = b[k / n] as f64 + (0..i).map(|j| w[k / n * i + j] as f64 * x[j * n + k % n] as f64).sum::<f64>();
                assert!((*v as f64 - want).abs() < 2e-5, "{i} {c} {n}: {v} {want}");
            }
        }
        let (src, t, mut o) = (numbers(60 * 9, 4), [(0, 0.5f32), (3, -1.25), (62, 2.0)], vec![0.0; 41 * 3]);
        taps(&src, &t, 120, 41, 0.25, true, &mut o);
        for (k, v) in o.iter().enumerate() {
            let want = 0.25 + t.iter().map(|(d, w)| *w as f64 * src[k / 41 * 120 + k % 41 + d] as f64).sum::<f64>();
            assert!((*v as f64 - want.max(0.0)).abs() < 2e-6);
        }
    }
}
