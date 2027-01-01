//! Solves the parameters that bring this photo to a look's targets: first computed from the measurements, then corrected on a small copy
//! by measuring what came out.
use cf_core::fast::Fast;
use crate::color::*;
use crate::grade::*;
use crate::look::Spec;
use crate::stats::{interest, palette_fit, weighted_median, Check, Stats};
use cf_core::{ops, Img};

const KEY_GAIN: f64 = 0.85;
/// Dye power for a density of 1, and where colours start to be eased into sRGB (ACES 2.0 starts at 0.75). Both `assumption`, by eye.
pub const DYE: f64 = 0.6;
const EASE: f64 = 0.78;
/// Share of films' lower mid-tones that a photo on a bright screen takes (`assumption`, by eye).
const MIDS: f64 = 0.45;
/// Warmth human editors add to mids and highlights, and how far they hold an existing cast back (measured).
const EDITOR_WARM: [f64; 3] = [0.0, 0.0072, 0.0108];
const CAST_HOLD: [f64; 3] = [0.0, 0.2, 0.3];

/// How much lower films put key, shadows and highlights (stops) and their colourfulness as a ratio. Measured against photo edits for
/// daylight; the dusk and night rows are assumptions.
fn cinema(tonal: &str) -> [f64; 4] {
    match tonal {
        "day_hard" => [0.7, 0.3, 0.25, 0.84],
        "day_soft" => [1.8, 1.1, 0.8, 0.64],
        "atmosphere" => [1.5, 0.5, 1.1, 0.57],
        _ => [0.35, 0.15, 0.12, 0.92],
    }
}

/// The scene tone, in stops about grey, that the display shows at `stops`.
pub fn scene_stops(stops: f64, d: &Display) -> f64 {
    let (c, want) = (Curve2::new(d), 0.18 * stops.qexp2());
    let (mut lo, mut hi) = (-14.0, (d.peak_in / 0.18).qlog2());
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if c.at(0.18 * mid.qexp2()) < want { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

fn vec((h, c): Wash) -> (f64, f64) { let (s, k) = cf_core::fast::wide::sin_cos_deg(h); (c * k, c * s) }
fn wash(x: f64, y: f64) -> Wash { (hue(x, y), x.qhypot(y)) }
fn sum(a: Wash, b: Wash) -> Wash { let (a, b) = (vec(a), vec(b)); wash(a.0 + b.0, a.1 + b.1) }

pub struct Targets {
    key: f64,
    spread: f64,
    chroma: f64,
}

pub fn plan(s: &Stats, y: &Spec, strength: f64) -> (Params, Targets) {
    let k = strength.clamp(0.0, 1.0);
    let on = k > 0.0;
    // mids stay readable where the new operators are on; darks and lights still go where films have them
    let film = (y.cine > 0.0 && on).then(|| { let mut f = cinema(y.tonal()); if y.fresh { f[0] *= MIDS } f });
    let b = Display::default();
    let shown = Display { contrast: b.contrast + (y.display_contrast - b.contrast) * k, mid_out: b.mid_out + (y.display_mid - b.mid_out) * k, white_desat_start: b.white_desat_start + (y.display_desat_start - b.white_desat_start) * k, ..b };

    // exposure: the key toward the look's. Brightening is held back where the frame has real highlights: then dark was meant
    let key = y.key - film.map_or(0.0, |f| y.cine * f[0]);
    let now = s.median + 0.5 * (s.subject_key - s.median);
    let mut ev = (KEY_GAIN * (key - now) * k).clamp(y.exposure_limit.0, y.exposure_limit.1);
    if ev > 0.6 && s.p99 > -0.5 { ev = 0.6 + 0.5 * (ev - 0.6) }
    let room = 4.5 - s.p99;
    if ev > room { ev = room.max(ev.min(0.0)) }
    if on {
        // a frame that would still sit 3 display stops under grey is underexposed, not low key
        let floor = scene_stops(-3.0, &shown);
        if now + ev < floor { ev = ev.max((floor - now).min(5.0).min(room.max(0.0))) }
    }
    let key = s.median + ev;

    // contrast about the photo's own median, then shadows and highlights each to their place
    let con = (1.0 + ((y.spread / s.spread.max(0.5)).qpow(0.7) - 1.0) * k).clamp(y.contrast_limit.0, y.contrast_limit.1);
    let spread = s.spread * con;
    let (mut below, mut above) = (y.shadow_share * spread, (1.0 - y.shadow_share) * spread);
    if let Some(f) = film { below += y.cine * k * (f[1] - f[0]); above += y.cine * k * (f[0] - f[2]) }
    let at = |v: f64| key + con * (v - s.median);
    let zone = |want: f64, v: f64| (0.7 * (want - at(v)) * k).clamp(-0.9, 1.0);
    let (sh, hi) = (zone(key - below, s.p5), zone(key + above, s.p95));

    // white balance, taken back in part
    let wb = y.wb_neutralize * k;
    let slope = match s.neutral_rgb {
        Some(n) if wb > 0.0 => {
            let g = n.map(|v| (1.0 / v.max(1e-6)).qpow(wb).clamp(0.85, 1.18));
            let l = luma(std::array::from_fn(|i| g[i] * n[i]));
            g.map(|v| v / l)
        }
        _ => [1.0; 3],
    };

    // palette turned to the photo's colour; one the photo barely supports is only suggested
    let (anchor, fit) = palette_fit(&s.hue_hist, &y.anchors, y.anchor_range);
    let ka = k * (0.55 + 0.45 * fit);
    let (wash_cap, split_cap) = (0.006 + 0.25 * s.chroma_p95, 0.016 + 0.34 * s.chroma_p95);
    let mut tints: [Wash; 3] = std::array::from_fn(|i| {
        let (off, c) = [y.tint_shadows, y.tint_mids, y.tint_highlights][i];
        let h = wrap(anchor + off);
        if c == 0.0 { return (h, 0.0) }
        let (u, have) = (vec((h, 1.0)), s.zone_ab[i]);
        let have = (have.0 * u.0 + have.1 * u.1).max(0.0) * (1.0 - wb);
        (h, (c - 0.5 * have).max(0.25 * c).min([split_cap, wash_cap, split_cap][i]) * ka)
    });
    if y.split > 0.0 && on {
        // the warm/cool separation the scene's light already has, made stronger in its own direction
        let (da, db) = (s.zone_ab[2].0 - s.zone_ab[0].0, s.zone_ab[2].1 - s.zone_ab[0].1);
        let (mag, u) = (da.qhypot(db), vec((SKIN, 1.0)));
        let base = if da * u.0 + db * u.1 >= -0.004 { SKIN } else { SKIN + 180.0 };
        let lean = if mag > 0.006 { turn(hue(da, db), base).clamp(-20.0, 20.0) } else { 0.0 };
        let h = wrap(base + lean);
        let a = (y.split * (0.6 + 0.4 * (mag / 0.03).min(1.0))).min(split_cap) * k;
        tints[2] = sum(tints[2], (h, 0.8 * a));
        tints[0] = sum(tints[0], (wrap(h + 180.0), a));
    }

    // chroma toward the look's and toward what editors make of such a photo
    let c_now = (s.chroma_p95 * (ev / 3.0).qexp2()).max(1e-4);
    let mut gain = (y.chroma_p95 / c_now).qpow(0.4).clamp(y.chroma_limit.0, y.chroma_limit.1);
    let editor = if on && y.light_anchors.is_empty() && y.role_targets.is_empty() { k * match y.tonal() { "night" => 0.3, "dusk" => 0.7, _ => 1.0 } } else { 0.0 };
    if editor > 0.0 { gain = (gain + editor * (0.25 * gain + 0.75 * (0.77 * c_now + 0.0415) / c_now - gain)).clamp(0.75, 1.7) }
    if let Some(f) = film { gain *= f[3].qpow(y.cine) }
    gain *= 1.0 - y.fade;
    let chroma = 1.0 + (gain - 1.0) * k;
    let cool = y.skip_editor_warm || (y.anchor_range.0 >= 180.0 && y.anchor_range.1 <= 290.0);
    if editor > 0.0 && !cool {
        let hold = ((chroma - 1.0) / 0.4).clamp(0.0, 1.0) * k;
        for i in 1..3 {
            let (a, b, z) = (vec(tints[i]), vec((SKIN, EDITOR_WARM[i] * editor)), s.zone_ab[i]);
            tints[i] = wash(a.0 + b.0 - CAST_HOLD[i] * hold * z.0, a.1 + b.1 - CAST_HOLD[i] * hold * z.1);
        }
    }

    // crowded warm hues spread apart, skin held
    let hue_vs_hue: Vec<Wash> = if !on { vec![] } else if !y.hue_vs_hue.is_empty() { y.hue_vs_hue.iter().map(|&(h, d)| (h, d * k)).collect() }
        else if matches!(y.palette(), "natural" | "complementary" | "warm_neutral" | "dusty_accent") && s.warm_frac > 0.45 && s.chroma_p95 > 0.03 { vec![(20.0, -4.0 * k), (SKIN, 0.0), (95.0, 4.5 * k), (145.0, 3.0 * k), (230.0, 0.0), (320.0, 0.0)] }
        else { vec![] };
    let sky = if s.sky_frac > 0.03 { y.sky_desat * k } else { 0.0 };

    // the look offers hues for the lights; the photo's own lights decide which are used
    let (mut lights, mut amb, mut amb_mid, mut amb_high) = (vec![], (0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
    if !y.light_anchors.is_empty() && on {
        let hist = if s.light_hue_hist.is_empty() { &s.hue_hist } else { &s.light_hue_hist };
        let share = |f: &dyn Fn(f64) -> bool| hist.iter().enumerate().filter(|(i, _)| f((*i as f64 + 0.5) * 360.0 / hist.len() as f64)).map(|(_, v)| v).sum::<f64>();
        lights = y.light_anchors.iter().copied().filter(|a| share(&|c| turn(c, *a).abs() < 50.0) >= 0.08).collect();
        if lights.is_empty() { lights = y.light_anchors.clone() }
        let cool = share(&|c| (180.0..280.0).contains(&c));
        amb = (wrap(y.ambient.0 + 30.0 * ((cool - 0.5) / 0.3).clamp(0.0, 1.0)), y.ambient.1 * k);
    }
    if !y.role_targets.is_empty() && on {
        // a film look gives its separation between zones, laid over the photo's own balance: each wash is the difference still missing
        let (m, q) = (y.role_targets[1], s.zone_ab[1]);
        let off = ((1.0 - y.role_cast) * (m.0 - q.0), (1.0 - y.role_cast) * (m.1 - q.1));
        let r: Vec<Wash> = y.role_targets.iter().zip(s.zone_ab).map(|(t, z)| {
            let (h, c) = wash((t.0 - off.0 - z.0) * y.role_reach * k, (t.1 - off.1 - z.1) * y.role_reach * k);
            (h, c.min(0.11))
        }).collect();
        (amb, amb_mid, amb_high) = (r[0], r[1], r[2]);
    }

    // skin keeps the photo's own hue unless that lies outside what skin is (40 to 62 degrees, from published measurements of 188 people)
    let skin = if y.fresh && on { (turn(s.skin_hue, SKIN), k * (s.skin_hue.clamp(40.0, 62.0) - s.skin_hue)) } else { (0.0, 0.0) };
    let (density, dye) = if y.fresh { (0.0, DYE * y.density * k) } else { (y.density * k, 0.0) };
    let peak = if on { (0.18 * (at(s.p99) + hi).qexp2() * 1.15).clamp(1.0, 64.0) } else { b.peak_in };
    let p = Params {
        exposure: ev, slope, contrast: con, pivot: 0.18 * key.qexp2(), shadows_ev: sh, highlights_ev: hi, local_tone: y.local_tone * k, local_contrast: 1.0 + (y.local_contrast - 1.0) * k, tint_shadows: tints[0], tint_mids: tints[1],
        tint_highlights: tints[2], hue_vs_hue, hue_vs_sat: if sky > 0.0 { vec![(190.0, 0.0), (245.0, -sky), (295.0, 0.0)] } else { vec![] },
        palette_anchors: if (y.pull != 0.0 || y.off_desat != 0.0) && on { y.anchors.iter().map(|o| wrap(anchor + o)).collect() } else { vec![] }, palette_pull: y.pull * ka, palette_off_desat: y.off_desat * ka, light_anchors: lights,
        light_pull: y.light_pull * k, light_boost: y.light_boost * k, ambient: amb, ambient_mid: amb_mid, ambient_high: amb_high, ambient_desat: y.ambient_desat * k, light_keep: y.light_keep * k, chroma, density, dye, skin_off: skin.0, skin_turn: skin.1,
        chroma_knee: if on { y.chroma_knee } else { 0.0 }, hue_drift: y.hue_drift * k, skin_compress: y.skin_compress * k * if y.fresh { 0.4 } else { 1.0 }, skin_protect: y.skin_protect * k, sat_shadows: y.sat_shadows * k, sat_highlights: y.sat_highlights * k,
        display: Display { peak_in: peak, ease: if y.fresh && on { EASE } else { 0.0 }, ..shown }, ..Default::default()
    };
    (p, Targets { key, spread, chroma: c_now * chroma })
}

pub fn solve(proxy: &Img, s: &Stats, y: &Spec, strength: f64, rounds: usize) -> Params {
    let (mut p, t) = plan(s, y, strength);
    if strength <= 0.0 { return p }
    let top = y.exposure_limit.1.max(p.exposure);
    for _ in 0..rounds {
        let got = Stats::of(&linear(proxy, &p, None));
        let (ek, es, ec) = (t.key - got.median, t.spread / got.spread.max(0.5), t.chroma / got.chroma_p95.max(1e-4));
        if ek.abs() < 0.05 && (es - 1.0).abs() < 0.03 && (ec - 1.0).abs() < 0.04 { break }
        let ev = (p.exposure + 0.8 * ek).max(y.exposure_limit.0).min(top);
        p.exposure = ev.min((4.5 - s.p99).max(ev.min(0.0)));
        p.contrast = (p.contrast * es.qpow(0.6)).clamp(y.contrast_limit.0, y.contrast_limit.1);
        p.chroma = (p.chroma * ec.qpow(0.8)).clamp((y.chroma_limit.0 * 0.9).min(0.75) * (1.0 - y.fade), (y.chroma_limit.1 * 1.1).max(1.7));
    }
    let neutral = render(proxy, &Params::neutral(proxy), None);
    // pulled back once; the new operators measure again until nothing is wrong
    for _ in 0..if y.fresh { 3 } else { 1 } {
        let mut out = linear(proxy, &p, None);
        p.display.peak_in = scene_white(&out);
        display(&mut out, &p.display);
        let c = Check::of(&neutral, &out);
        if !(c.skin_hue || c.skin_chroma || c.garish) { break }
        if c.skin_hue || c.skin_chroma || c.garish {
            if c.skin_hue {
                for t in [&mut p.tint_shadows, &mut p.tint_mids, &mut p.tint_highlights] { t.1 *= 0.65 }
                p.palette_pull *= 0.65;
                p.skin_protect = p.skin_protect.max(0.85 * strength);
            }
            if (c.skin_chroma || c.garish) && p.chroma > 1.0 { p.chroma = 1.0 + 0.5 * (p.chroma - 1.0) }
            if c.garish { p.chroma_knee = if p.chroma_knee > 0.0 { p.chroma_knee.min(0.24) } else { 0.24 } }
            p.display.peak_in = scene_white(&linear(proxy, &p, None));
        }
    }
    p
}

/// Separation of subject and background by the depth map. All 0 where the scene has no usable depth.
#[derive(Clone, Debug, Default)]
pub struct Depth {
    pub subject: f64,
    pub ev: f64,
    fg_ev: f64,
    cool: f64,
    desat: f64,
    warm: f64,
}

impl Depth {
    /// fresh: the background keeps more of its light (`assumption`, by eye).
    pub fn plan(proxy: &Img, near: &Img, relief: f64, strength: f64, fresh: bool) -> Depth {
        let k = ((relief - 0.25) / 0.35).clamp(0.0, 1.0) * strength.clamp(0.0, 1.0);
        let (h, w) = (proxy.h, proxy.w);
        let n: Vec<f64> = ops::resize_linear(near, h, w).d.iter().map(|v| *v as f64).collect();
        let st: Vec<f64> = proxy.d.chunks_exact(3).map(|p| (luma(px(p)).max(1e-6) / 0.18).qlog2()).collect();
        let lab: Vec<_> = proxy.d.chunks_exact(3).map(|p| to_lab(px(p))).collect();
        let c: Vec<f64> = lab.iter().map(|v| v[1].qhypot(v[2])).collect();
        // the plane the interest sits on, the farthest 3 % (sky) left out
        let mut sal = interest(h, w, &st, &c, 2.0);
        sal.iter_mut().zip(&n).for_each(|(s, n)| if *n <= 0.03 { *s = 0.0 });
        let subject = weighted_median(&n, &sal).unwrap_or(0.5);
        let back = k * (subject / 0.25).min(1.0);
        // a warm backdrop such as a sunset is cooled less
        let (b, a) = cf_core::fast::wide::sin_cos_deg(SKIN);
        let far: Vec<f64> = lab.iter().zip(&n).filter(|(_, n)| **n < (subject - 0.15).max(0.05)).map(|(v, _)| v[1] * a + v[2] * b).collect();
        let warm = if far.len() > 50 { far.iter().sum::<f64>() / far.len() as f64 } else { 0.0 };
        let cool = (1.0 - 0.5 * ((warm - 0.015) / 0.03).max(0.0)).clamp(0.5, 1.0);
        Depth { subject, ev: if fresh { 0.34 } else { 0.60 } * back, fg_ev: 0.30 * k, cool: 0.018 * back * cool, desat: 0.22 * back, warm: 0.006 * back }
    }

    pub fn put(&self, p: &mut Params, scale: f64) {
        let soft = scale.min(1.15);
        (p.depth_subject, p.depth_ev, p.depth_fg_ev, p.depth_cool, p.depth_desat, p.depth_subj_warm) = (self.subject, self.ev * scale, self.fg_ev * scale, self.cool * soft, self.desat * scale, self.warm * soft);
    }
}
