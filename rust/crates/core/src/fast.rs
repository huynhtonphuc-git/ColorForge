//! Powers and logarithms of f32 numbers, worked out in f64 and rounded once: right to the last bit but for about one value in ten thousand,
//! which is closer than the C libraries' own f32 functions, the same on every computer, and plain arithmetic that the compiler can run on
//! several pixels at once.
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Runs f compiled for AVX2 where the processor has it. Only the width of the work changes: the result is the same to the last bit, as
/// Rust never fuses a multiplication and an addition by itself.
#[inline(always)]
pub fn simd<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn wide<R, F: FnOnce() -> R>(f: F) -> R { f() }
        // SAFETY: the processor was just asked
        if std::is_x86_feature_detected!("avx2") { return unsafe { wide(f) } }
    }
    f()
}

const TWO52: u64 = 0x4330_0000_0000_0000;
const MANTISSA: u64 = 0x000f_ffff_ffff_ffff;
/// An f64 that holds a whole number in its lowest bits once it is added.
const ROUND: f64 = 6755399441055744.0;

/// log2 of a positive, normal f64, to about 1e-13.
#[inline(always)]
fn log2_64(x: f64) -> f64 {
    // x = m 2^e with m in sqrt(1/2)..sqrt(2)
    let b = x.to_bits().wrapping_add(0x3ff0_0000_0000_0000 - 0x3fe6_a09e_667f_3bcd);
    let e = f64::from_bits(TWO52 | b >> 52) - 4503599627370496.0 - 1023.0;
    let m = f64::from_bits((b & MANTISSA) + 0x3fe6_a09e_667f_3bcd);
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    // 2 atanh(s) / ln 2
    let p = 1.0 / 17.0;
    let p = p * z + 1.0 / 15.0;
    let p = p * z + 1.0 / 13.0;
    let p = p * z + 1.0 / 11.0;
    let p = p * z + 1.0 / 9.0;
    let p = p * z + 1.0 / 7.0;
    let p = p * z + 1.0 / 5.0;
    let p = p * z + 1.0 / 3.0;
    let p = p * z + 1.0;
    e + s * p * (2.0 * std::f64::consts::LOG2_E)
}

/// 2^x for |x| < 1000, to about 1e-13 of its value.
#[inline(always)]
fn exp2_64(x: f64) -> f64 {
    let k = x + ROUND;
    let r = (x - (k - ROUND)) * std::f64::consts::LN_2;
    let p = 1.0 / 39916800.0;
    let p = p * r + 1.0 / 3628800.0;
    let p = p * r + 1.0 / 362880.0;
    let p = p * r + 1.0 / 40320.0;
    let p = p * r + 1.0 / 5040.0;
    let p = p * r + 1.0 / 720.0;
    let p = p * r + 1.0 / 120.0;
    let p = p * r + 1.0 / 24.0;
    let p = p * r + 1.0 / 6.0;
    let p = p * r + 0.5;
    let p = p * r + 1.0;
    let p = p * r + 1.0;
    f64::from_bits(p.to_bits().wrapping_add(k.to_bits() << 52))
}

/// Every f32 that overflows or vanishes does so well inside this range.
#[inline(always)]
fn held(x: f64) -> f64 {
    x.clamp(-400.0, 400.0)
}

#[inline(always)]
fn log(x: f32, k: f64) -> f32 {
    let v = (log2_64(x as f64) * k) as f32;
    let v = if x > 0.0 { v } else { f32::NAN };
    let v = if x == 0.0 { f32::NEG_INFINITY } else { v };
    if x == f32::INFINITY { x } else { v }
}

#[inline(always)]
pub fn log10(x: f32) -> f32 { log(x, std::f64::consts::LOG10_2) }
#[inline(always)]
pub fn log2(x: f32) -> f32 { log(x, 1.0) }
#[inline(always)]
pub fn exp10(x: f32) -> f32 { exp2_64(held(x as f64 * std::f64::consts::LOG2_10)) as f32 }
#[inline(always)]
pub fn exp2(x: f32) -> f32 { exp2_64(held(x as f64)) as f32 }
#[inline(always)]
pub fn exp(x: f32) -> f32 { exp2_64(held(x as f64 * std::f64::consts::LOG2_E)) as f32 }

/// x^y for x >= 0 and y > 0.
#[inline(always)]
pub fn pow(x: f32, y: f64) -> f32 {
    let v = exp2_64(held(log2_64(x as f64) * y)) as f32;
    if x > 0.0 { v } else { 0.0 }
}

/// The cube root, with its sign.
#[inline(always)]
pub fn cbrt(x: f32) -> f32 {
    pow(x.abs(), 1.0 / 3.0).copysign(x)
}

/// The same functions on f64 numbers, to about 1e-13 of the value: for work that ends in f32 or in 16 bits.
pub mod wide {
    use super::{exp2_64, held, log2_64};
    /// For x > 0 (not subnormal).
    #[inline(always)]
    pub fn log2(x: f64) -> f64 { log2_64(x) }
    #[inline(always)]
    pub fn log10(x: f64) -> f64 { log2_64(x) * std::f64::consts::LOG10_2 }
    #[inline(always)]
    pub fn exp2(x: f64) -> f64 { exp2_64(held(x)) }
    #[inline(always)]
    pub fn exp10(x: f64) -> f64 { exp2_64(held(x * std::f64::consts::LOG2_10)) }
    #[inline(always)]
    pub fn exp(x: f64) -> f64 { exp2_64(held(x * std::f64::consts::LOG2_E)) }
    /// x^y for x >= 0 and y > 0.
    #[inline(always)]
    pub fn pow(x: f64, y: f64) -> f64 { let v = exp2_64(held(log2_64(x) * y)); if x > 0.0 { v } else { 0.0 } }
    #[inline(always)]
    pub fn cbrt(x: f64) -> f64 { pow(x.abs(), 1.0 / 3.0).copysign(x) }

    /// Sine and cosine of an angle in degrees, |x| < 1e6.
    #[inline(always)]
    pub fn sin_cos_deg(x: f64) -> (f64, f64) {
        let k = x * (1.0 / 90.0) + super::ROUND;
        let r = (x - (k - super::ROUND) * 90.0) * (super::PI / 180.0);
        let z = r * r;
        let s = -1.0 / 1307674368000.0;
        let s = s * z + 1.0 / 6227020800.0;
        let s = s * z - 1.0 / 39916800.0;
        let s = s * z + 1.0 / 362880.0;
        let s = s * z - 1.0 / 5040.0;
        let s = s * z + 1.0 / 120.0;
        let s = s * z - 1.0 / 6.0;
        let s = (s * z + 1.0) * r;
        let c = 1.0 / 20922789888000.0;
        let c = c * z - 1.0 / 87178291200.0;
        let c = c * z + 1.0 / 479001600.0;
        let c = c * z - 1.0 / 3628800.0;
        let c = c * z + 1.0 / 40320.0;
        let c = c * z - 1.0 / 720.0;
        let c = c * z + 1.0 / 24.0;
        let c = c * z - 0.5;
        let c = c * z + 1.0;
        let q = k.to_bits();
        let (a, b) = if q & 1 == 0 { (s, c) } else { (c, s) };
        (if q & 2 == 0 { a } else { -a }, if (q + 1) & 2 == 0 { b } else { -b })
    }

    /// The angle of (x, y) in degrees, -180..180.
    #[inline(always)]
    pub fn atan2_deg(y: f64, x: f64) -> f64 {
        /// atan(i / 4)
        const AT: [f64; 5] = [0.0, 0.244_978_663_126_864_15, 0.463_647_609_000_806_1, 0.643_501_108_793_284_4, super::FRAC_PI_4];
        let (a, b) = (x.abs(), y.abs());
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if hi == 0.0 { return 0.0 }
        let t = lo / hi;
        let i = (t * 4.0 + 0.5) as usize & 7;
        let c = i as f64 * 0.25;
        let z = (t - c) / (1.0 + t * c);
        let q = z * z;
        let p = 1.0 / 17.0;
        let p = p * q - 1.0 / 15.0;
        let p = p * q + 1.0 / 13.0;
        let p = p * q - 1.0 / 11.0;
        let p = p * q + 1.0 / 9.0;
        let p = p * q - 1.0 / 7.0;
        let p = p * q + 1.0 / 5.0;
        let p = p * q - 1.0 / 3.0;
        let r = AT[i.min(4)] + (z + z * q * p);
        let r = if a < b { super::FRAC_PI_2 - r } else { r };
        let r = if x < 0.0 { super::PI - r } else { r };
        r.copysign(y) * (180.0 / super::PI)
    }
}

/// The functions above as methods, in place of the standard ones: those call the system's C library, which is slow, cannot be worked out eight
/// at a time, and does not give the same last digits on Windows as on a Mac.
pub trait Fast: Copy {
    fn qexp(self) -> Self;
    fn qexp2(self) -> Self;
    fn qln(self) -> Self;
    fn qlog2(self) -> Self;
    fn qlog10(self) -> Self;
    /// x^y for x >= 0.
    fn qpow(self, y: Self) -> Self;
    fn qcbrt(self) -> Self;
    fn qtanh(self) -> Self;
    fn qhypot(self, o: Self) -> Self;
    /// An angle in degrees brought into 0..360.
    fn turn(self) -> Self;
}

impl Fast for f64 {
    #[inline(always)]
    fn qexp(self) -> f64 { wide::exp(self) }
    #[inline(always)]
    fn qexp2(self) -> f64 { wide::exp2(self) }
    #[inline(always)]
    fn qln(self) -> f64 { self.qlog2() * std::f64::consts::LN_2 }
    #[inline(always)]
    fn qlog2(self) -> f64 {
        let v = log2_64(self);
        let v = if self > 0.0 { v } else { f64::NAN };
        let v = if self == 0.0 { f64::NEG_INFINITY } else { v };
        if self == f64::INFINITY { self } else { v }
    }
    #[inline(always)]
    fn qlog10(self) -> f64 { self.qlog2() * std::f64::consts::LOG10_2 }
    #[inline(always)]
    fn qpow(self, y: f64) -> f64 { wide::pow(self, y) }
    #[inline(always)]
    fn qcbrt(self) -> f64 { wide::cbrt(self) }
    #[inline(always)]
    fn qtanh(self) -> f64 { let e = wide::exp(2.0 * self.clamp(-50.0, 50.0)); (e - 1.0) / (e + 1.0) }
    #[inline(always)]
    fn qhypot(self, o: f64) -> f64 { (self * self + o * o).sqrt() }
    #[inline(always)]
    fn turn(self) -> f64 {
        let r = self - ((self * (1.0 / 360.0) + ROUND) - ROUND) * 360.0;
        if r < 0.0 { r + 360.0 } else { r }
    }
}

impl Fast for f32 {
    #[inline(always)]
    fn qexp(self) -> f32 { exp(self) }
    #[inline(always)]
    fn qexp2(self) -> f32 { exp2(self) }
    #[inline(always)]
    fn qln(self) -> f32 { log(self, std::f64::consts::LN_2) }
    #[inline(always)]
    fn qlog2(self) -> f32 { log2(self) }
    #[inline(always)]
    fn qlog10(self) -> f32 { log10(self) }
    #[inline(always)]
    fn qpow(self, y: f32) -> f32 { pow(self, y as f64) }
    #[inline(always)]
    fn qcbrt(self) -> f32 { cbrt(self) }
    #[inline(always)]
    fn qtanh(self) -> f32 { (self as f64).qtanh() as f32 }
    #[inline(always)]
    fn qhypot(self, o: f32) -> f32 { (self as f64).qhypot(o as f64) as f32 }
    #[inline(always)]
    fn turn(self) -> f32 { (self as f64).turn() as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Distance from the true value in units of the last place, and how many were not the nearest f32.
    fn check(f: impl Fn(f32) -> f32, g: impl Fn(f64) -> f64, v: impl Iterator<Item = f32>) -> (f64, f64) {
        let (mut top, mut off, mut n) = (0f64, 0, 0);
        for x in v {
            let (a, t) = (f(x), g(x as f64));
            let near = t as f32;
            if !near.is_finite() || near.abs() < 1e-37 { assert!(a == near || (a - near).abs() < 1e-43, "{x}: {a} {near}"); continue }
            let ulp = (f32::from_bits(near.abs().to_bits() + 1) - near.abs()) as f64;
            top = top.max((a as f64 - t).abs() / ulp);
            off += (a != near) as usize;
            n += 1;
        }
        (top, off as f64 / n as f64)
    }

    #[test]
    fn nearest_f32_nearly_always() {
        let all = || (0..u32::MAX as u64).step_by(6151).map(|b| f32::from_bits(b as u32)).filter(|v| v.is_finite());
        let plus = || all().filter(|v| *v > 0.0);
        let small = || all().filter(|v| v.abs() < 130.0);
        for (name, (top, off)) in [
            ("log10", check(log10, f64::log10, plus())),
            ("log2", check(log2, f64::log2, plus())),
            ("exp10", check(exp10, |x| 10f64.powf(x), small())),
            ("exp2", check(exp2, f64::exp2, small())),
            ("exp", check(exp, f64::exp, small())),
            ("pow 2.4", check(|x| pow(x, 2.4), |x| x.powf(2.4), plus())),
            ("pow 1/2.4", check(|x| pow(x, 1.0 / 2.4), |x| x.powf(1.0 / 2.4), plus())),
            ("cbrt", check(cbrt, f64::cbrt, all())),
        ] {
            println!("{name}: {top:.5} units, {:.5} % not nearest", off * 100.0);
            assert!(top < 0.501 && off < 2e-4, "{name}: {top} {off}");
        }
    }

    #[test]
    fn edges() {
        assert_eq!(log10(0.0), f32::NEG_INFINITY);
        assert!(log10(-1.0).is_nan() && log2(f32::NAN).is_nan() && exp10(f32::NAN).is_nan());
        assert_eq!((exp10(f32::INFINITY), exp10(f32::NEG_INFINITY), exp10(0.0), exp(0.0)), (f32::INFINITY, 0.0, 1.0, 1.0));
        assert_eq!((pow(0.0, 0.5), pow(1.0, 2.4), log10(1.0), log10(1000.0), cbrt(-27.0), cbrt(0.0)), (0.0, 1.0, 0.0, 3.0, -3.0, 0.0));
        assert_eq!(log10(f32::from_bits(1)), (f32::from_bits(1) as f64).log10() as f32);
    }

    #[test]
    fn methods() {
        for i in -40_000..40_000 {
            let x = i as f64 * 0.013;
            let near = |a: f64, b: f64| assert!((a - b).abs() <= 3e-13 * b.abs().max(1.0), "{x}: {a} {b}");
            near(x.qtanh(), x.tanh());
            near(x.turn() / 360.0, x.rem_euclid(360.0) / 360.0);
            near(x.qhypot(3.7), x.hypot(3.7));
            near((x * 0.1).qexp() / (x * 0.1).exp(), 1.0);
            near((x.abs() + 1e-6).qln(), (x.abs() + 1e-6).ln());
        }
        assert!((-1f64).qlog10().is_nan() && 0f64.qlog2() == f64::NEG_INFINITY && f64::NAN.qpow(0.4) == 0.0);
    }

    #[test]
    fn wide_is_wide() {
        for i in 1..200_000 {
            let x = (i as f64 * 0.37).sin().abs() * 1e3 + 1e-9;
            let near = |a: f64, b: f64| assert!((a - b).abs() <= 3e-13 * b.abs().max(1.0), "{x}: {a} {b}");
            near(wide::log2(x), x.log2());
            near(wide::pow(x, 1.0 / 2.4) / x.powf(1.0 / 2.4), 1.0);
            let y = (i as f64 * 0.11).sin() * 30.0;
            near(wide::exp2(y) / y.exp2(), 1.0);
            let (a, b) = (wide::sin_cos_deg(y * 40.0), (y * 40.0).to_radians().sin_cos());
            near(a.0, b.0);
            near(a.1, b.1);
            near(wide::atan2_deg(y, x - 500.0) / 180.0, y.atan2(x - 500.0).to_degrees() / 180.0);
        }
    }
}
