//! From the developed film to display light: the view, the Calibrate sliders and the gamut.
use cf_core::fast::Fast;
use crate::stock::*;
use cf_core::{color::*, ops::*, table::Lut3, wheels::Wheels, Img};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum View {
    Lightbox,
    /// the slide's own colorimetry
    Scan,
    /// a projected slide, matched to a monitor
    Projected,
    /// a 35 mm projector with its lens veil and room light
    Projector,
    /// the film scanner (Real Film Texture)
    Scanner,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Adjust {
    pub wheels: Wheels,
    pub exposure: f64,
    pub temp: f64,
    pub tint: f64,
    pub contrast: f64,
    pub low: f64,
    pub mid: f64,
    pub high: f64,
    pub saturation: f64,
    pub vibrance: f64,
    pub view: View,
}

impl Default for Adjust {
    fn default() -> Self {
        Adjust { wheels: Wheels::default(), exposure: 0.0, temp: 0.0, tint: 0.0, contrast: 0.0, low: 0.0, mid: 0.0, high: 0.0, saturation: 0.0, vibrance: 0.0, view: View::Lightbox }
    }
}

/// White balance sliders as channel gains that keep luminance.
pub fn manual_white(temp: f64, tint: f64) -> [f32; 3] {
    let g = [cf_core::fast::wide::exp2(temp / 200.0), cf_core::fast::wide::exp2(-tint / 200.0), cf_core::fast::wide::exp2(-temp / 200.0)];
    let y = g[0] * 0.2627 + g[1] * 0.6780 + g[2] * 0.0593;
    g.map(|v| (v / y) as f32)
}

/// A film and its colour tables; each table is made when first needed.
pub struct Tables {
    pub st: Stock,
    common: Arc<Common>,
    look: Option<Look>,
    made: [OnceLock<Lut3>; 8],
    /// near and wide scatter shares of the film scanner
    pub scatter: (f64, f64),
}

#[derive(Clone, Copy)]
enum T { Lightbox, Hdr, Scan, Projected, Projector, Scanner, ScannerSee, ProjectorSee }

impl Tables {
    pub fn new(st: Stock, common: Arc<Common>, look: Option<Look>, scatter: (f64, f64)) -> Tables {
        Tables { st, common, look, made: Default::default(), scatter }
    }

    fn get(&self, t: T) -> &Lut3 {
        self.made[t as usize].get_or_init(|| {
            let (st, cmf) = (&self.st, &self.common.cmf);
            let film = |v: Viewing| bake(st, cmf, &Light { lamp: &st.lamp, callier: 1.0, scanner: None }, |x| { let x = v.see(x); self.look.as_ref().map_or(x, |l| l.grade(x)) });
            match t {
                T::Lightbox => film(Viewing::lightbox(0.002)),
                T::Hdr => film(Viewing::hdr()),
                T::Scan => film(Viewing::plain()),
                T::Projected => film(Viewing::screen()),
                T::Projector => bake(st, cmf, &Light { lamp: &self.common.projector_lamp, callier: 1.03, scanner: None }, |x| x),
                T::Scanner => bake(st, cmf, &Light { lamp: &st.lamp, callier: 1.06, scanner: Some((0.15, 3.15)) }, |x| x),
                T::ScannerSee => appearance_lut(&Viewing::lightbox(0.0), 1.6),
                T::ProjectorSee => appearance_lut(&Viewing::projector(), 1.5),
            }
        })
    }
}

const P3_Y: [f32; 3] = [0.2290, 0.6917, 0.0793];
const ZONES: [(f32, f32); 3] = [(-3.5, 1.6), (-0.5, 1.2), (1.2, 1.0)];

/// The Calibrate sliders on display-linear P3, then the gamut.
struct Finish {
    zones: [f32; 3],
    contrast: f32,
    sat: f32,
    vib: f32,
    gamut: OkGamut,
}

impl Finish {
    fn new(a: &Adjust, top: f32) -> Finish {
        Finish { zones: [a.low, a.mid, a.high].map(|v| (v / 200.0) as f32), contrast: (a.contrast / 200.0) as f32, sat: (1.0 + a.saturation / 100.0) as f32, vib: (a.vibrance / 100.0) as f32, gamut: OkGamut::new(top) }
    }

    #[inline]
    fn px(&self, mut q: [f32; 3]) -> [f32; 3] {
        let luma = |q: &[f32; 3]| q[0] * P3_Y[0] + q[1] * P3_Y[1] + q[2] * P3_Y[2];
        if self.zones != [0.0; 3] {
            let l = (luma(&q).max(1e-5) / 0.18).qlog2();
            let d: f32 = self.zones.iter().zip(ZONES).map(|(s, (c, w))| s * (-0.5 * ((l - c) / w).powi(2)).qexp() * (l - c)).sum();
            q = q.map(|v| v * d.qexp2());
        }
        if self.contrast != 0.0 {
            let k = (luma(&q).max(1e-5) / 0.18).qpow(self.contrast);
            q = q.map(|v| v * k);
        }
        if self.sat != 1.0 || self.vib != 0.0 {
            let y = luma(&q);
            let mut k = self.sat;
            if self.vib != 0.0 {
                let (hi, lo) = (q[0].max(q[1]).max(q[2]), q[0].min(q[1]).min(q[2]));
                k *= 1.0 + self.vib * (1.0 - ((hi - lo) / hi.max(1e-5)).clamp(0.0, 1.0)).powi(2);
            }
            q = q.map(|v| y + k * (v - y));
        }
        self.gamut.fit(q)
    }
}

fn mix(a: &mut Img, ka: f32, parts: &[(f32, &Img)]) {
    use rayon::prelude::*;
    a.d.par_iter_mut().enumerate().for_each(|(i, v)| *v = ka * *v + parts.iter().map(|(k, p)| k * p.d[i]).sum::<f32>());
}

fn wide_blur(x: &Img, sigma: f64) -> Img {
    if x.h.max(x.w) >= 512 {
        let s = resize_area(x, (x.h / 8).max(32), (x.w / 8).max(32));
        return resize_linear(&gaussian(&s, (sigma / 8.0).max(0.3), Border::Reflect), x.h, x.w);
    }
    gaussian(x, sigma, Border::Reflect)
}

/// Highest value kept by HDR renders: only negative channels are mapped.
pub const HDR_TOP: f32 = 1e4;

/// Developed film to display-linear Display P3. `wheels` act on the film's exposure, before its dyes.
pub fn develop(t: &Tables, log_h: &Img, a: &Adjust, pitch: f64, hdr: bool) -> Img {
    let (l10, st) = (2f64.qlog10(), &t.st);
    let mut x = a.wheels.apply(log_h, st.grey() - a.exposure * l10, [(0.6, 0.35), (0.0, 0.35), (-0.9, 0.4)], 0.12);
    let off = manual_white(a.temp, a.tint).map(|g| g.qlog10() + (a.exposure * l10) as f32);
    let fin = Finish::new(a, if hdr { HDR_TOP } else { 1.0 });
    let see = match a.view {
        View::Scanner | View::Projector => {
            let (lut, see) = if a.view == View::Scanner { (t.get(T::Scanner), t.get(T::ScannerSee)) } else { (t.get(T::Projector), t.get(T::ProjectorSee)) };
            x.each_px(|p| p.copy_from_slice(&lut.at([p[0] + off[0], p[1] + off[1], p[2] + off[2]]).map(|v| v.max(0.0))));
            if a.view == View::Scanner {
                let (wn, ws) = t.scatter;
                let (sl, sn, ss) = (2.6 / pitch, 11.0 / pitch, 85.0 / pitch);
                let near = (sn >= 0.3).then(|| gaussian(&x, sn, Border::Reflect));
                let skirt = (ss >= 1.0).then(|| wide_blur(&x, ss));
                if sl >= 0.25 { x = gaussian(&x, sl, Border::Reflect) }
                let core = 1.0 - near.as_ref().map_or(0.0, |_| wn) - skirt.as_ref().map_or(0.0, |_| ws);
                let parts: Vec<(f32, &Img)> = [(wn as f32, near.as_ref()), (ws as f32, skirt.as_ref())].into_iter().filter_map(|(k, p)| p.map(|p| (k, p))).collect();
                mix(&mut x, core as f32, &parts);
            } else {
                let veil = wide_blur(&x, (0.025 * x.h.max(x.w) as f64).max(2.0));
                mix(&mut x, 0.988, &[(0.012, &veil)]);
                let y = x.d.chunks_exact(3).map(|p| (p[0] * 0.2627 + p[1] * 0.6780 + p[2] * 0.0593) as f64).sum::<f64>() / (x.h * x.w) as f64;
                let f = (0.002 + 0.025 * y).clamp(0.0, 0.05) as f32;
                x.each_px(|p| p.iter_mut().for_each(|v| *v = (*v + f) / (1.0 + f)));
            }
            see
        }
        v => {
            let base = match v { View::Scan => t.get(T::Scan), View::Projected => t.get(T::Projected), _ => t.get(T::Lightbox) };
            let m = to32(&to_p3());
            let (lut, k) = if hdr {
                // the HDR rendition is scaled so grey matches the SDR view
                let y = |l: &Lut3| { let p = l.at([st.grey() as f32; 3]); p[0] * LUMA_2020[0] + p[1] * LUMA_2020[1] + p[2] * LUMA_2020[2] };
                (t.get(T::Hdr), y(base) / y(t.get(T::Hdr)))
            } else { (base, 1.0) };
            x.each_px(|p| p.copy_from_slice(&fin.px(apply32(&m, lut.at([p[0] + off[0], p[1] + off[1], p[2] + off[2]]))).map(|v| v * k)));
            return x;
        }
    };
    x.each_px(|p| p.copy_from_slice(&fin.px(cbrt_at(see, [p[0], p[1], p[2]]))));
    x
}
