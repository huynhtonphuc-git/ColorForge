//! The scene's light, and the scene as the bridge camera would have recorded it under that light.
use cf_core::fast::Fast;
use crate::film::{Data, WAVES};
use cf_core::color::{apply, bradford, inv, mul, M3, V3, D65, XYZ_TO_BT2020};
use serde_json::Value;

/// Colour temperature and distance from the black-body line (Duv), as in Ohno 2013.
pub fn cct_duv(d: &Data, x: f64, y: f64) -> (f64, f64) {
    let k = -2.0 * x + 12.0 * y + 3.0;
    let (u, v) = (4.0 * x / k, 6.0 * y / k);
    let mut best = (f64::MAX, 5500.0, 0.0);
    for s in d.locus.windows(2) {
        let (du, dv) = (s[1][1] - s[0][1], s[1][2] - s[0][2]);
        let t = (((u - s[0][1]) * du + (v - s[0][2]) * dv) / (du * du + dv * dv)).clamp(0.0, 1.0);
        let (eu, ev) = (u - s[0][1] - t * du, v - s[0][2] - t * dv);
        let e = eu.qhypot(ev);
        if e < best.0 { best = (e, s[0][0] + t * (s[1][0] - s[0][0]), e.copysign(ev)) }
    }
    (best.1, best.2)
}

/// The light of a capture report; daylight when the file does not say.
pub fn from_report(d: &Data, r: &Value) -> (f64, f64) {
    let xy = &r["colour"]["white_xy"];
    match (xy[0].as_f64(), xy[1].as_f64()) {
        (Some(x), Some(y)) if x > 0.0 && y > 0.0 => { let (t, v) = cct_duv(d, x, y); (t.clamp(2000.0, 12000.0), v.clamp(-0.03, 0.03)) }
        _ => (5500.0, 0.0),
    }
}

/// Spectrum of the scene light, mean 1: CIE daylight from 4000 K, a black body below, with a green or magenta lobe for Duv.
pub fn spectrum(d: &Data, cct: f64, duv: f64) -> Vec<f64> {
    let t = cct.clamp(1800.0, 25000.0);
    let mut s: Vec<f64> = if t >= 4000.0 {
        let (a, b, c, e) = if t <= 7000.0 { (-4.607e9, 2.9678e6, 0.09911e3, 0.244063) } else { (-2.0064e9, 1.9018e6, 0.24748e3, 0.23704) };
        let x = a / t.powi(3) + b / (t * t) + c / t + e;
        let y = -3.0 * x * x + 2.87 * x - 0.275;
        let m = 0.0241 + 0.2562 * x - 0.7341 * y;
        let r = |v: f64| (v * 1000.0).round_ties_even() / 1000.0;
        let (m1, m2) = (r((-1.3515 - 1.7703 * x + 5.9114 * y) / m), r((0.03 - 31.4424 * x + 30.0717 * y) / m));
        d.daylight.iter().map(|s| (s[0] + m1 * s[1] + m2 * s[2]).max(1e-6)).collect()
    } else {
        d.wl.iter().map(|w| 1e14 * w.powi(-5) / (1.4388e7 / (w * t)).exp_m1()).collect()
    };
    if duv.abs() > 1e-6 {
        s.iter_mut().zip(&d.wl).for_each(|(v, w)| *v *= (duv * 1.5 * (-0.5 * ((w - 545.0) / 30.0).powi(2)).qexp()).qexp());
    }
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    s.iter_mut().for_each(|v| *v /= mean);
    s
}

/// CF-Scene to bridge-camera raw under this light: least squares over 190 measured surfaces and a grey; white stays exactly the light's colour.
pub fn bridge_matrix(d: &Data, cct: f64, duv: f64) -> M3 {
    let i = spectrum(d, cct, duv);
    let total: V3 = std::array::from_fn(|k| d.bridge.iter().map(|c| c[k]).sum());
    let sum = |f: &dyn Fn(usize) -> V3| (0..WAVES).fold([0.0; 3], |a, l| { let v = f(l); [a[0] + v[0], a[1] + v[1], a[2] + v[2]] });
    let cam = |l: usize, r: f64| -> V3 { std::array::from_fn(|k| r * i[l] * d.bridge[l][k] / total[k]) };
    let white = sum(&|l| d.cmf[l].map(|c| c * i[l]));
    let cw = sum(&|l| cam(l, 1.0));
    let to_rgb = mul(&XYZ_TO_BT2020, &bradford(white.map(|v| v / white[1]), D65));
    let (mut xx, mut xy) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
    for s in d.surfaces.chunks_exact(WAVES) {
        let x = apply(&to_rgb, sum(&|l| d.cmf[l].map(|c| c * s[l] * i[l] / white[1])));
        let y = sum(&|l| cam(l, s[l])).map(|v| v / cw[1]);
        for a in 0..3 { for b in 0..3 { xx[a][b] += x[a] * x[b]; xy[b][a] += x[a] * y[b]; } }
    }
    let m = mul(&xy, &inv(&xx));
    std::array::from_fn(|k| { let g = cw[k] / cw[1] / m[k].iter().sum::<f64>(); m[k].map(|v| v * g) })
}
