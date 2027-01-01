//! Colour maths shared by every module: RGB spaces, Bradford, CAM16, CIELAB, constant-hue Oklab gamut mapping.
use crate::fast::Fast;
use crate::Img;

pub type M3 = [[f64; 3]; 3];
pub type V3 = [f64; 3];

pub const D65: V3 = [0.95047, 1.0, 1.08883];
pub const D50: V3 = [0.96422, 1.0, 0.82521];
pub const XYZ_TO_BT2020: M3 = [[1.7166512, -0.3556708, -0.2533663], [-0.6666844, 1.6164812, 0.0157685], [0.0176399, -0.0427706, 0.9421031]];
pub const BRADFORD: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
pub const SRGB: [[f64; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
pub const P3: [[f64; 2]; 3] = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];
pub const LUMA_2020: [f32; 3] = [0.2627, 0.6780, 0.0593];

pub fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn apply(m: &M3, v: V3) -> V3 {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub fn diag(v: V3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { v[i] } else { 0.0 }))
}

pub fn inv(m: &M3) -> M3 {
    let c = |a: usize, b: usize| {
        let (a1, a2, b1, b2) = ((a + 1) % 3, (a + 2) % 3, (b + 1) % 3, (b + 2) % 3);
        m[a1][b1] * m[a2][b2] - m[a1][b2] * m[a2][b1]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}

pub fn to32(m: &M3) -> [[f32; 3]; 3] {
    m.map(|r| r.map(|v| v as f32))
}

#[inline]
pub fn apply32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2], m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]]
}

/// Applies a matrix to every pixel of a three-channel image.
pub fn matrix(img: &mut Img, m: &M3) {
    let m = to32(m);
    img.each_px(|p| p.copy_from_slice(&apply32(&m, [p[0], p[1], p[2]])));
}

pub fn rgb_to_xyz(prim: &[[f64; 2]; 3]) -> M3 {
    let p: M3 = std::array::from_fn(|i| std::array::from_fn(|j| { let [x, y] = prim[j]; [x / y, 1.0, (1.0 - x - y) / y][i] }));
    let (x, y) = (0.3127, 0.3290);
    mul(&p, &diag(apply(&inv(&p), [x / y, 1.0, (1.0 - x - y) / y])))
}

/// Linear BT.2020 to another linear RGB space (both D65).
pub fn from_bt2020(prim: &[[f64; 2]; 3]) -> M3 {
    mul(&inv(&rgb_to_xyz(prim)), &inv(&XYZ_TO_BT2020))
}

pub fn bradford(src: V3, dst: V3) -> M3 {
    let (s, d) = (apply(&BRADFORD, src), apply(&BRADFORD, dst));
    mul(&inv(&BRADFORD), &mul(&diag([d[0] / s[0], d[1] / s[1], d[2] / s[2]]), &BRADFORD))
}

pub fn srgb_oetf(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.qpow(1.0 / 2.4) - 0.055 }
}

/// CAM16 surround: F, c, Nc.
#[derive(Clone, Copy, PartialEq)]
pub struct Surround(pub f64, pub f64, pub f64);
pub const DIM: Surround = Surround(0.9, 0.59, 0.9);
pub const DARK: Surround = Surround(0.8, 0.525, 0.8);

/// CAM16 viewing condition for a D65 white with Y = 100 and a 20 % background.
pub struct Cam16 {
    fl: f64,
    nbb: f64,
    z: f64,
    chroma_n: f64,
    d: V3,
    aw: f64,
    s: Surround,
}

const M16: M3 = [[0.401288, 0.650173, -0.051461], [-0.250268, 1.204414, 0.045854], [-0.002079, 0.048952, 0.953127]];

fn spow(x: f64, p: f64) -> f64 {
    x.signum() * x.abs().qpow(p)
}

impl Cam16 {
    pub fn new(l_white: f64, s: Surround) -> Cam16 {
        let la = l_white * 0.2;
        let w = apply(&M16, D65.map(|v| v * 100.0));
        let d = (s.0 * (1.0 - 1.0 / 3.6 * ((-la - 42.0) / 92.0).qexp())).clamp(0.0, 1.0);
        let n: f64 = 0.2;
        let k4 = (1.0 / (5.0 * la + 1.0)).powi(4);
        let mut c = Cam16 {
            fl: 0.2 * k4 * 5.0 * la + 0.1 * (1.0 - k4).powi(2) * (5.0 * la).qcbrt(),
            nbb: 0.725 * (1.0 / n).qpow(0.2),
            z: 1.48 + n.sqrt(),
            chroma_n: (1.64 - 0.29f64.qpow(n)).qpow(0.73),
            d: w.map(|v| 100.0 * d / v + 1.0 - d),
            aw: 1.0,
            s,
        };
        let a = c.compress(D65.map(|v| v * 100.0));
        c.aw = (2.0 * a[0] + a[1] + a[2] / 20.0) * c.nbb;
        c
    }

    fn compress(&self, xyz: V3) -> V3 {
        let r = apply(&M16, xyz);
        std::array::from_fn(|i| {
            let f = spow(self.fl * (self.d[i] * r[i]).abs() / 100.0, 0.42);
            400.0 * (self.d[i] * r[i]).signum() * f / (f + 27.13)
        })
    }

    /// Lightness J, chroma C and the cosine and sine of hue.
    pub fn forward(&self, xyz: V3) -> (f64, f64, f64, f64) {
        let [r, g, b] = self.compress(xyz);
        let (a, bb) = (r - 12.0 * g / 11.0 + b / 11.0, (r + g - 2.0 * b) / 9.0);
        let m = a.qhypot(bb);
        let (c, s) = if m > 0.0 { (a / m, bb / m) } else { (1.0, 0.0) };
        let j = 100.0 * spow((2.0 * r + g + b / 20.0) * self.nbb / self.aw, self.s.1 * self.z);
        // the 0.1 offsets of the published form cancel out, except in this sum
        let t = 50000.0 / 13.0 * self.s.2 * self.nbb * ecc(c, s) * m / (r + g + 21.0 * b / 20.0 + 0.305);
        (j, spow(t, 0.9) * spow(j / 100.0, 0.5) * self.chroma_n, c, s)
    }

    pub fn inverse(&self, (j, chroma, c, s): (f64, f64, f64, f64)) -> V3 {
        let t = if j == 0.0 { 0.0 } else { spow(chroma / (spow(j / 100.0, 0.5) * self.chroma_n), 1.0 / 0.9) };
        let p2 = self.aw * spow(j / 100.0, 1.0 / (self.s.1 * self.z)) / self.nbb;
        let p1 = 50000.0 / 13.0 * self.s.2 * self.nbb * ecc(c, s);
        // with a = m cos h and b = m sin h: t = p1 m / (R + G + 1.05 B + 0.305), and R, G, B are linear in p2, a, b
        let sum = |r: V3| r[0] + r[1] + 21.0 / 20.0 * r[2];
        let rgb = |p: f64, a: f64, b: f64| [(460.0 * p + 451.0 * a + 288.0 * b) / 1403.0, (460.0 * p - 891.0 * a - 261.0 * b) / 1403.0, (460.0 * p - 220.0 * a - 6300.0 * b) / 1403.0];
        let m = t * (sum(rgb(p2, 0.0, 0.0)) + 0.305) / (p1 - t * sum(rgb(0.0, c, s)));
        let v = rgb(p2, m * c, m * s);
        let lin = std::array::from_fn(|i| v[i].signum() * 100.0 / self.fl * (27.13 * v[i].abs() / (400.0 - v[i].abs())).qpow(1.0 / 0.42) / self.d[i]);
        apply(&inv(&M16), lin)
    }
}

/// Hue eccentricity (cos(h + 2) + 3.8) / 4, h in radians.
fn ecc(c: f64, s: f64) -> f64 {
    0.25 * (c * 2f64.cos() - s * 2f64.sin() + 3.8)
}

const OK_LMS: M3 = [[0.8190224379967030, 0.3619062600528904, -0.1288737815209879], [0.0329836539323885, 0.9292868615863434, 0.0361446663506424], [0.0481771893596242, 0.2642395317527308, 0.6335478284694309]];
const OK_LAB: M3 = [[0.2104542683093140, 0.7936177747023054, -0.0040720430116193], [1.9779985324311684, -2.4285922420485799, 0.4505937096174110], [0.0259040424655478, 0.7827717124575296, -0.8086757549230774]];

/// Gamut mapping into Display P3 [0, top] at constant Oklab hue and lightness.
pub struct OkGamut {
    to_lms: [[f32; 3]; 3],
    to_lab: [[f32; 3]; 3],
    lab_lms: [[f32; 3]; 3],
    to_p3: [[f32; 3]; 3],
    top: f32,
}

impl OkGamut {
    pub fn new(top: f32) -> OkGamut {
        let l = mul(&OK_LMS, &rgb_to_xyz(&P3));
        OkGamut { to_lms: to32(&l), to_lab: to32(&OK_LAB), lab_lms: to32(&inv(&OK_LAB)), to_p3: to32(&inv(&l)), top }
    }

    #[inline]
    pub fn fit(&self, q: [f32; 3]) -> [f32; 3] {
        let inside = |p: &[f32; 3]| p.iter().all(|&v| v >= 0.0 && v <= self.top);
        if inside(&q) {
            return q;
        }
        let ok = apply32(&self.to_lab, apply32(&self.to_lms, q.map(|v| v.max(-0.5))).map(Fast::qcbrt));
        let at = |k: f32| apply32(&self.to_p3, apply32(&self.lab_lms, [ok[0], ok[1] * k, ok[2] * k]).map(|v| v * v * v));
        let (mut lo, mut up) = (0f32, 1f32);
        for _ in 0..10 {
            let mid = 0.5 * (lo + up);
            if inside(&at(mid)) { lo = mid } else { up = mid }
        }
        at(lo).map(|v| v.clamp(0.0, self.top))
    }
}
