//! Colour maths of the CineForge engine: Oklab from scene-linear BT.2020, and the fit into a screen's gamut that holds hue.
use cf_core::fast::Fast;
use cf_core::color::{apply, inv, mul, rgb_to_xyz, M3, V3};
use std::sync::LazyLock;

pub const BT2020: [[f64; 2]; 3] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];

// Oklab (Bjorn Ottosson, 2020), on linear sRGB
const M1: M3 = [[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]];
const M2: M3 = [[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]];

pub struct Space {
    /// linear BT.2020 to linear sRGB, and to the cone signals of Oklab
    pub srgb: M3,
    lms: M3,
    rgb: M3,
    m2i: M3,
    pub luma: V3,
}

pub static K: LazyLock<Space> = LazyLock::new(|| {
    let (w, s) = (rgb_to_xyz(&BT2020), rgb_to_xyz(&cf_core::color::SRGB));
    let srgb = mul(&inv(&s), &w);
    let lms = mul(&M1, &srgb);
    Space { srgb, lms, rgb: inv(&lms), m2i: inv(&M2), luma: w[1] }
});

/// A screen's colours.
pub struct Gamut {
    /// from linear BT.2020
    pub from: M3,
    m1: M3,
    m1i: M3,
    /// largest chroma / lightness at every half degree of hue; empty: Ottosson's formula for sRGB
    sat: Vec<f64>,
}

pub static SRGB: LazyLock<Gamut> = LazyLock::new(|| Gamut { from: K.srgb, m1: M1, m1i: inv(&M1), sat: vec![] });

pub static P3: LazyLock<Gamut> = LazyLock::new(|| {
    let p3 = rgb_to_xyz(&[[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]);
    let from = mul(&inv(&p3), &rgb_to_xyz(&BT2020));
    let m1 = mul(&M1, &mul(&inv(&rgb_to_xyz(&cf_core::color::SRGB)), &p3));
    let m1i = inv(&m1);
    let sat = (0..=720).map(|i| {
        let (s, c) = cf_core::fast::wide::sin_cos_deg(i as f64 * 0.5);
        let low = |v: f64| apply(&m1i, std::array::from_fn(|i| (1.0 + v * (K.m2i[i][1] * c + K.m2i[i][2] * s)).powi(3))).into_iter().fold(f64::INFINITY, f64::min);
        let out = (1..).map(|i| i as f64 * 0.01).find(|v| low(*v) < 0.0).unwrap();
        let (mut lo, mut hi) = (out - 0.01, out);
        for _ in 0..40 { let m = 0.5 * (lo + hi); if low(m) < 0.0 { hi = m } else { lo = m } }
        lo
    }).collect();
    Gamut { from, m1, m1i, sat }
});

fn lab(m: &M3, v: V3) -> V3 {
    apply(&M2, apply(m, v).map(Fast::qcbrt))
}

fn rgb(m: &M3, v: V3) -> V3 {
    apply(m, apply(&K.m2i, v).map(|v| v * v * v))
}

/// Linear BT.2020 to Oklab and back.
pub fn to_lab(v: V3) -> V3 { lab(&K.lms, v) }
pub fn from_lab(v: V3) -> V3 { rgb(&K.rgb, v) }
/// Linear sRGB to Oklab.
pub fn srgb_lab(v: V3) -> V3 { lab(&M1, v) }

pub fn luma(v: V3) -> f64 {
    v[0] * K.luma[0] + v[1] * K.luma[1] + v[2] * K.luma[2]
}

pub fn hue(a: f64, b: f64) -> f64 {
    wrap(cf_core::fast::wide::atan2_deg(b, a))
}

/// Into 0..360.
pub fn wrap(h: f64) -> f64 {
    let h = h.turn();
    if h == 360.0 { 0.0 } else { h }
}

/// Signed degrees from hue h to hue a, -180..180.
pub fn turn(a: f64, h: f64) -> f64 {
    (a - h + 180.0).turn() - 180.0
}

pub fn smooth(x: f64, a: f64, b: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn eotf(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).qpow(2.4) }
}

pub fn oetf(v: f64) -> f64 {
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.qpow(1.0 / 2.4) - 0.055 }
}

const TOL: f64 = 1e-6;

/// A screen's linear colour into 0..1 with hue held; lightness leans gently toward the hue's most colourful point.
/// Gamut clipping after Ottosson 2021 ("adaptive L0 toward L_cusp", alpha 0.05; MIT licence, Copyright (c) 2021 Bjorn Ottosson).
pub fn fit(g: &Gamut, v: V3) -> V3 {
    if inside(&v) { return v.map(|c| c.clamp(0.0, 1.0)) }
    let [l, a, b] = lab(&g.m1, v);
    let (l1, c1) = (l.clamp(0.0, 1.0), a.qhypot(b));
    if c1 < 1e-12 { return [l1.powi(3); 3] }
    let (a, b) = (a / c1, b / c1);
    let (l0, t) = edge(g, l1, c1, a, b);
    on_ray(g, l0, l1 - l0, c1, a, b, t.clamp(0.0, 1.0))
}

fn inside(v: &V3) -> bool { v.iter().all(|&c| (-TOL..=1.0 + TOL).contains(&c)) }

/// The colour t of the way from grey l0 to (l0 + dl, c1), moved back where the edge was missed.
fn on_ray(g: &Gamut, l0: f64, dl: f64, c1: f64, a: f64, b: f64, t: f64) -> V3 {
    let at = |t: f64| rgb(&g.m1i, [l0 + t * dl, t * c1 * a, t * c1 * b]);
    let mut o = at(t);
    if !inside(&o) {
        let (mut lo, mut hi) = (0.0, t.max(1.0));
        for _ in 0..12 {
            let mid = 0.5 * (lo + hi);
            if inside(&at(mid)) { lo = mid } else { hi = mid }
        }
        o = at(lo);
    }
    o.map(|c| c.clamp(0.0, 1.0))
}

/// How far outside the screen's gamut a colour may be, 1 = the edge, and still keep its own place inside (`assumption`).
const REACH: f64 = 1.5;
/// Roundness of the bend, as in the ACES reference gamut compression.
const BEND: f64 = 1.2;

/// Like `fit`, but colours are eased in from `start` of the way to the edge, so that different strong colours stay different.
/// The idea is that of ACES 2.0 (Academy, Apache-2.0); the maths here is ours, in Oklab.
pub fn ease(g: &Gamut, v: V3, start: f64) -> V3 {
    let [l, a, b] = lab(&g.m1, v);
    let (l1, c1) = (l.clamp(0.0, 1.0), a.qhypot(b));
    if c1 < 1e-9 { return if inside(&v) { v.map(|c| c.clamp(0.0, 1.0)) } else { [l1.powi(3); 3] } }
    let (a, b) = (a / c1, b / c1);
    let l0 = edge(g, l1, c1, a, b).0;
    // distance from grey, 1 at the edge
    let far = 1.0 / start;
    let t = way(g, l0, l1 - l0, c1 * a, c1 * b, far);
    if t >= far && inside(&v) { return v.map(|c| c.clamp(0.0, 1.0)) }
    let d = 1.0 / t.max(1e-9);
    let (x, room) = ((d - start).max(0.0), REACH - start);
    let s = room / (((1.0 - start) / room).qpow(-BEND) - 1.0).qpow(1.0 / BEND);
    let d = (start + x / (1.0 + (x / s).qpow(BEND)).qpow(1.0 / BEND)).min(1.0);
    on_ray(g, l0, l1 - l0, c1, a, b, t * d)
}

/// How far the line from grey l0 along (dl, a, b) stays in the gamut, at most `far` (regula falsi, Illinois form).
fn way(g: &Gamut, l0: f64, dl: f64, a: f64, b: f64, far: f64) -> f64 {
    let out = |t: f64| rgb(&g.m1i, [l0 + t * dl, t * a, t * b]).iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v - 1.0).max(-v));
    let (mut hi, mut fh) = (far, out(far));
    if fh <= 0.0 { return far }
    let (mut lo, mut fl) = (0.0, out(0.0));
    if fl >= 0.0 { return 0.0 }
    let mut side = 0;
    for _ in 0..40 {
        let t = (lo * fh - hi * fl) / (fh - fl);
        let f = out(t);
        if f.abs() < 1e-7 || hi - lo < 1e-9 { return t }
        if f > 0.0 { (hi, fh) = (t, f); if side == 1 { fl *= 0.5 } side = 1 } else { (lo, fl) = (t, f); if side == -1 { fh *= 0.5 } side = -1 }
    }
    lo
}

/// Where the line of this hue from a grey to (l1, c1) leaves the gamut: that grey, and the way there with 1 = (l1, c1), looked for up to 1.
fn edge(screen: &Gamut, l1: f64, c1: f64, a: f64, b: f64) -> (f64, f64) {
    let (m, n) = (&K.m2i, &screen.m1i);
    let k: V3 = std::array::from_fn(|i| m[i][1] * a + m[i][2] * b);
    // the cusp: the most colourful point of this hue
    let s = if screen.sat.is_empty() { max_saturation(a, b, k) } else { let h = 2.0 * hue(a, b); let i = (h as usize).min(719); screen.sat[i] + (h - i as f64) * (screen.sat[i + 1] - screen.sat[i]) };
    let top = apply(n, k.map(|k| (1.0 + s * k).powi(3)));
    let lc = (1.0 / top[0].max(top[1]).max(top[2]).max(1e-12)).qcbrt();
    let cc = lc * s;
    let d = l1 - lc;
    let g = 2.0 * if d > 0.0 { 1.0 - lc } else { lc };
    let e = 0.5 * g + d.abs() + 0.05 * c1 / g.max(1e-12);
    let side = if d == 0.0 { 0.0 } else { d.signum() };
    let l0 = (lc + 0.5 * side * (e - (e * e - 2.0 * g * d.abs()).max(0.0).sqrt())).clamp(0.0, 1.0);
    let dl = l1 - l0;
    let t = if dl * cc - (lc - l0) * c1 <= 0.0 {
        cc * l0 / (c1 * lc + cc * (l0 - l1)).max(1e-12)
    } else {
        let q = c1 * (lc - 1.0) + cc * (l0 - l1);
        let mut t = cc * (l0 - 1.0) / if q.abs() > 1e-12 { q } else { -1e-12 };
        let ds = k.map(|k| dl + c1 * k);
        for _ in 0..2 {
            let p = ds.map(|d| l0 + t * d);
            let f = apply(n, p.map(|p| p.powi(3))).map(|v| v - 1.0);
            let f1 = apply(n, std::array::from_fn(|i| 3.0 * ds[i] * p[i] * p[i]));
            let f2 = apply(n, std::array::from_fn(|i| 6.0 * ds[i] * ds[i] * p[i]));
            let best = (0..3).filter_map(|i| {
                let den = f1[i] * f1[i] - 0.5 * f[i] * f2[i];
                (f1[i] > 0.0 && den.abs() > 1e-18).then(|| t - f[i] * f1[i] / den).filter(|c| *c >= 0.0)
            }).fold(f64::INFINITY, f64::min);
            if best.is_finite() { t = best.clamp(0.0, 1.0) }
        }
        t
    };
    (l0, t)
}

/// Largest chroma / lightness in sRGB for a unit hue (Ottosson 2021).
fn max_saturation(a: f64, b: f64, k: V3) -> f64 {
    let (row, p) = if -1.88170328 * a - 0.80936493 * b > 1.0 {
        (0, [1.19086277, 1.76576728, 0.59662641, 0.75515197, 0.56771245])
    } else if 1.81444104 * a - 1.19445276 * b > 1.0 {
        (1, [0.73956515, -0.45954404, 0.08285427, 0.12541070, 0.14503204])
    } else {
        (2, [1.35733652, -0.00915799, -1.15130210, -0.50559606, 0.00692167])
    };
    let (w, s) = (SRGB.m1i[row], p[0] + p[1] * a + p[2] * b + p[3] * a * a + p[4] * a * b);
    let (mut f, mut f1, mut f2) = (0.0, 0.0, 0.0);
    for i in 0..3 {
        let v = 1.0 + s * k[i];
        f += w[i] * v.powi(3);
        f1 += w[i] * 3.0 * k[i] * v * v;
        f2 += w[i] * 6.0 * k[i] * k[i] * v;
    }
    let den = f1 * f1 - 0.5 * f * f2;
    if den.abs() > 1e-18 { s - f * f1 / den } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;


    /// Eased colours stay inside, in order and apart, hold their hue, and quiet colours are untouched.
    #[test]
    fn eased_colours_keep_apart() {
        for g in [&*SRGB, &*P3] { keep_apart(g) }
    }

    fn keep_apart(g: &Gamut) {
        let to = |v: V3| lab(&g.m1, v);
        let (mut reach, mut turned, mut jump) = (0f64, 0f64, 0f64);
        for h in (0..360).step_by(3) {
            let (s, c) = cf_core::fast::wide::sin_cos_deg(h as f64);
            for l in [0.25, 0.4, 0.55, 0.7, 0.85, 0.95] {
                let at = |k: f64| rgb(&g.m1i, [l, k * c, k * s]);
                let mut last = (0.0, 0.0);
                for i in 1..=80 {
                    let k = i as f64 * 0.005;
                    let (v, o) = (at(k), ease(g, at(k), 0.78));
                    assert!(o.iter().all(|v| (0.0..=1.0).contains(v)));
                    let now = (k, { let [_, a, b] = to(o); a.qhypot(b) });
                    // a growing chroma never comes out smaller by more than the edge search's error
                    assert!(now.1 > last.1 - 2e-3, "hue {h} light {l} chroma {k}: {} after {}", now.1, last.1);
                    jump = jump.max((now.1 - last.1) / 0.005);
                    if now.1 > 0.02 { let [_, a, b] = to(o); turned = turned.max(turn(hue(a, b), h as f64).abs()) }
                    if inside(&at(k * 1.5)) && l < 0.6 { assert!((0..3).all(|i| (o[i] - v[i]).abs() < 1e-9), "hue {h} light {l} chroma {k}") }
                    last = now;
                }
            }
        }
        for i in 0..600 {
            // every BT.2020 colour at full strength
            let t = (i % 200) as f64 / 200.0;
            let v = match i / 200 { 0 => [1.0 - t, t, 0.0], 1 => [0.0, 1.0 - t, t], _ => [t, 0.0, 1.0 - t] };
            let [l, a, b] = to(apply(&g.from, v));
            let c = a.qhypot(b);
            let l0 = edge(g, l, c, a / c, b / c).0;
            reach = reach.max(1.0 / way(g, l0, l - l0, a, b, 2.0));
        }
        println!("largest reach of BT.2020 {reach:.3}, turned {turned:.3} degrees, steepest {jump:.2}");
        assert!(turned < 0.5 && jump < 1.3);
    }
}
