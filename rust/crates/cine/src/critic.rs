//! Look 1: five or six ways to grade this photo are solved on a small copy, measured and scored, and the best safe one is solved fully.
use cf_core::fast::Fast;
use crate::color::*;
use crate::film::{Library, Models};
use crate::grade::*;
use crate::look::{round, Spec};
use crate::plan::{solve, Depth};
use crate::stats::{coded_lab, interest, proxy, Check, Stats};
use crate::vision::Embed;
use cf_core::{color::V3, ops, solve::median, Img};
use rayon::prelude::*;

/// What a display-coded picture looks like to the critic.
struct State {
    c_sh: f64,
    c_mid: f64,
    c_deep: f64,
    c95: f64,
    spread: f64,
    hue_disp: f64,
    split: f64,
    /// subject against background: warmth, lightness, chroma ratio
    warm: f64,
    light: f64,
    colour: f64,
    subject: Vec<f64>,
}

fn mean(v: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (s, w) = v.fold((0.0, 0.0), |(s, t), (v, w)| (s + v * w, t + w));
    s / w.max(1e-6)
}

fn hue_spread(lab: &[V3]) -> f64 {
    let (mut a, mut b, mut c, mut n) = (0.0, 0.0, 0.0, 0);
    for v in lab {
        let k = v[1].qhypot(v[2]);
        if k > 0.02 { a += v[1]; b += v[2]; c += k; n += 1 }
    }
    if n < 50 { 0.0 } else { 1.0 - a.qhypot(b) / c.max(1e-9) }
}

impl State {
    fn of(x: &Img, subject: Option<&[f64]>) -> State {
        let lab = coded_lab(x);
        let y: Vec<f64> = lab.iter().map(|v| v[0].max(1e-4).powi(3)).collect();
        let mid = median(&y).max(1e-6);
        let st: Vec<f64> = y.iter().map(|y| (y / 0.18).qlog2().clamp(-10.0, 8.0)).collect();
        let c: Vec<f64> = lab.iter().map(|v| v[1].qhypot(v[2])).collect();
        let z: Vec<[f64; 3]> = y.iter().map(|y| zones((y / mid).qlog2())).collect();
        let zone = |k: usize, f: &dyn Fn(usize) -> f64| mean((0..c.len()).map(|i| (f(i), z[i][k])));
        let c_sh = zone(0, &|i| c[i]);
        let deep: Vec<f64> = lab.iter().zip(&c).filter(|(v, _)| v[0] < 0.30).map(|(_, c)| *c).collect();
        let subject = subject.map_or_else(|| {
            let s = interest(x.h, x.w, &st, &c, 4.0);
            let top = s.iter().copied().fold(1e-9, f64::max);
            s.iter().map(|v| ((v / top - 0.35) / 0.65).clamp(0.0, 1.0)).collect()
        }, |s| s.to_vec());
        let (b, a) = cf_core::fast::wide::sin_cos_deg(SKIN);
        let sides = |f: &dyn Fn(usize) -> f64| (mean((0..c.len()).map(|i| (f(i), subject[i]))), mean((0..c.len()).map(|i| (f(i), 1.0 - subject[i]))));
        let (warm, light, colour) = (sides(&|i| lab[i][1] * a + lab[i][2] * b), sides(&|i| lab[i][0]), sides(&|i| c[i]));
        State {
            c_sh, c_mid: zone(1, &|i| c[i]), c_deep: if deep.len() >= 30 { deep.iter().sum::<f64>() / deep.len() as f64 } else { c_sh }, c95: pct(c.clone(), 95.0), spread: pct(st.clone(), 95.0) - pct(st, 5.0), hue_disp: hue_spread(&lab),
            split: (zone(2, &|i| lab[i][1]) - zone(0, &|i| lab[i][1])).qhypot(zone(2, &|i| lab[i][2]) - zone(0, &|i| lab[i][2])), warm: warm.0 - warm.1, light: light.0 - light.1, colour: colour.0 / colour.1.max(0.01), subject,
        }
    }
}

/// The twelve measurements of craft.
fn craft(n: &State, neutral: &Img, graded: &Img) -> ([f64; 12], Check) {
    let (g, k) = (State::of(graded, Some(&n.subject)), Check::of(neutral, graded));
    ([
        1.0 - (g.c_sh / g.c_mid.max(0.01) - 0.55).clamp(0.0, 1.0),
        (g.hue_disp / n.hue_disp.max(0.08)).clamp(0.3, 2.0) - 1.0,
        -(g.c95 - 0.095).abs() / 0.05,
        -(g.spread - 5.6).abs() / 2.5,
        (g.warm - n.warm).clamp(-0.03, 0.04) * 30.0,
        (g.light - n.light).clamp(-1.0, 1.5),
        (g.colour - n.colour).clamp(-0.5, 0.8),
        (g.split - n.split).clamp(-0.02, 0.04) * 25.0,
        -k.gm_drift.abs() / 0.018,
        -(g.c_deep - 0.035).max(0.0) * 20.0,
        -k.skin_hue_shift / 12.0,
        -(k.crushed.max(0.0) * 5.0 + k.clipped.max(0.0) * 10.0),
    ], k)
}

/// The colour separation of film scenes like this one, as washes; the photo keeps its balance and mid-tones.
fn film_split(y: &Spec, v: Option<&[f32]>, lib: Option<&Library>) -> Option<Spec> {
    let r = lib?.similar_roles(v?, y.tonal())?;
    let d = |i: usize| (r[i].0 - r[1].0, r[i].1 - r[1].1);
    let (sh, hi) = (d(0), d(2));
    if (hi.0 - sh.0).qhypot(hi.1 - sh.1) < 0.012 { return None }
    let wash = |(a, b): (f64, f64)| (hue(a, b), round((a.qhypot(b) * 0.55).min(0.024), 4));
    Some(Spec { tint_shadows: wash(sh), tint_mids: (0.0, 0.0), tint_highlights: wash(hi), split: 0.0, skin_protect: y.skin_protect.max(0.65), sat_shadows: y.sat_shadows.max(0.30), ..free(y) })
}

/// The look without its palette.
fn free(y: &Spec) -> Spec { Spec { anchors: vec![0.0], anchor_range: (0.0, 0.0), pull: 0.0, off_desat: 0.0, ..y.clone() } }

/// Recipe name, look, and how strongly depth is used.
fn recipes(y: &Spec, s: &Stats, v: Option<&[f32]>, lib: Option<&Library>) -> Vec<(&'static str, Spec, f64)> {
    let mut o = vec![("base_cinema", y.clone(), 1.0)];
    let drama = |cine, lift: f64, top: f64, sat: f64, local: f64, skin: f64| Spec { cine, display_contrast: (y.display_contrast + lift).min(top), sat_shadows: y.sat_shadows.max(sat), local_contrast: y.local_contrast.max(local), skin_protect: y.skin_protect.max(skin), ..y.clone() };
    if !y.light_anchors.is_empty() || !y.role_targets.is_empty() {
        o.push(("filmic_depth_drama", drama(y.cine.clamp(0.80, 0.85), 0.05, 1.32, 0.36, 1.12, 0.0), 1.20));
        return o;
    }
    if s.warm_frac > 0.72 && s.cool_frac < 0.12 {
        // a warm scene keeps its warmth
        o.push(("golden_atmosphere", Spec { hue_vs_hue: vec![(20.0, -4.0), (50.0, 0.0), (95.0, 4.5), (145.0, 3.0), (230.0, 0.0), (320.0, 0.0)], sat_shadows: y.sat_shadows.max(0.32), skin_protect: y.skin_protect.max(0.70), ..y.clone() }, 1.10));
        o.push(("filmic_depth_drama", drama(0.82, 0.04, 1.30, 0.34, 1.10, 0.65), 1.18));
        return o;
    }
    if let Some(y) = film_split(y, v, lib) { o.push(("cinema_coherent_split", y, 1.05)) }
    o.push(("editorial_warm_split", Spec {
        wb_neutralize: 0.15, tint_shadows: (232.0, 0.016), tint_mids: (58.0, 0.008), tint_highlights: (58.0, 0.018), split: 0.024, hue_vs_hue: vec![(20.0, -4.0), (50.0, 0.0), (95.0, 5.0), (145.0, 3.5), (230.0, 0.0), (320.0, 0.0)],
        chroma_p95: y.chroma_p95.max(0.145), sat_shadows: y.sat_shadows.max(0.32), skin_protect: y.skin_protect.max(0.70), ..free(y)
    }, 1.05));
    o.push(("editorial_crisp_cool", Spec {
        wb_neutralize: 0.30, tint_shadows: (234.0, 0.020), tint_mids: (228.0, 0.006), tint_highlights: (220.0, 0.004), split: 0.010, skip_editor_warm: true, display_contrast: (y.display_contrast + 0.06).min(1.32), skin_compress: y.skin_compress.max(0.40),
        skin_protect: y.skin_protect.max(0.65), chroma_p95: y.chroma_p95.min(0.12), sat_shadows: y.sat_shadows.max(0.32), ..free(y)
    }, 1.05));
    o.push(if matches!(y.tonal(), "dusk" | "night") || s.cool_frac > 0.35 {
        ("blue_hour_cinema", Spec {
            wb_neutralize: 0.10, tint_shadows: (242.0, 0.024), tint_mids: (236.0, 0.008), tint_highlights: (56.0, 0.018), split: 0.026, skip_editor_warm: true, sat_shadows: y.sat_shadows.max(0.36), skin_protect: y.skin_protect.max(0.70), ..free(y)
        }, 1.05)
    } else {
        ("emerald_editorial", Spec {
            wb_neutralize: 0.18, tint_shadows: (238.0, 0.018), tint_mids: (82.0, 0.010), tint_highlights: (145.0, 0.006), split: 0.0, hue_vs_hue: vec![(50.0, 0.0), (95.0, -5.0), (138.0, 7.5), (185.0, 0.0), (240.0, -4.0)],
            chroma_p95: y.chroma_p95.max(0.145), sat_shadows: y.sat_shadows.max(0.30), skin_protect: y.skin_protect.max(0.75), ..free(y)
        }, 1.05)
    });
    o.push(("filmic_depth_drama", drama(0.85, 0.05, 1.32, 0.36, 1.12, 0.65), 1.22));
    o
}

/// What the engine knows about a photo when it grades it.
pub struct Scene<'a> {
    pub proxy: &'a Img,
    pub stats: &'a Stats,
    pub near: Option<(&'a Img, f64)>,
    pub seen: Option<&'a [f32]>,
}

/// The winning look with its parameters, its recipe's name and its lead over the plain cinema look.
pub fn select(c: &Scene, y: &Spec, strength: f64, m: &Models, lib: Option<&Library>, eye: Option<&Embed>) -> (Spec, Params, &'static str, f64) {
    let base = render(c.proxy, &Params::neutral(c.proxy), None);
    let depth = c.near.map(|(n, relief)| Depth::plan(c.proxy, n, relief, strength));
    let small = proxy(c.proxy, 160.0);
    let neutral = ops::resize_area(&base, small.h, small.w);
    let state = State::of(&neutral, None);
    let fit = |h, w| c.near.map(|(n, _)| ops::resize_linear(n, h, w));
    let near = fit(small.h, small.w);
    let show = |p: &mut Params, white: bool| {
        let mut x = linear(&small, p, near.as_ref());
        if white { p.display.peak_in = scene_white(&x) }
        display(&mut x, &p.display);
        let (f, k) = craft(&state, &neutral, &x);
        (x, f, k)
    };
    let deepen = |p: &mut Params, k: f64| if let Some(d) = &depth { d.put(p, k) };

    let mut tried: Vec<_> = recipes(y, c.stats, c.seen, lib).into_par_iter().map(|(name, y, k)| {
        let mut p = solve(&small, c.stats, &y, strength, 1);
        deepen(&mut p, k);
        let (x, f, bad) = show(&mut p, true);
        (name, y, k, x, f, bad.bad())
    }).collect();
    if tried.iter().any(|t| !t.5) { tried.retain(|t| !t.5) } else { tried.truncate(1) }
    let scores: Vec<f64> = tried.par_iter().map(|t| {
        let seen = c.seen.zip(eye).map(|(v, eye)| {
            let e = eye.run(&eight(&t.3));
            (e.iter().zip(v).map(|(a, b)| a - b).collect::<Vec<f32>>(), lib.map_or(0.0, |l| l.nearer(v, &e, y.tonal())))
        });
        m.score(&t.4, seen.as_ref().map(|(d, f)| (&d[..], *f)))
    }).collect();
    let mut win = (0..scores.len()).fold(0, |a, b| if scores[b] > scores[a] { b } else { a });
    let plain = tried.iter().position(|t| t.0 == "base_cinema");
    let lead = scores[win] - scores[plain.unwrap_or(win)];
    // a recipe must win clearly
    let lead = match plain { Some(b) if lead < 0.04 => { win = b; 0.0 } _ => lead };
    let (name, y, k, ..) = tried.swap_remove(win);

    let mut p = solve(c.proxy, c.stats, &y, strength, 3);
    deepen(&mut p, k);
    let mut best = m.craft(&show(&mut p.clone(), false).1);
    let start = p.clone();
    let mut tweaks: Vec<Box<dyn Fn(&mut Params)>> = vec![
        Box::new(|p| p.sat_shadows = (start.sat_shadows + 0.06).min(0.42)),
        Box::new(|p| p.chroma = (start.chroma * 1.04).min(1.45)),
        Box::new(|p| p.chroma = (start.chroma * 0.96).max(0.70)),
    ];
    if start.depth_ev > 0.0 { tweaks.push(Box::new(|p| { p.depth_ev = start.depth_ev * 1.15; p.depth_subj_warm = (start.depth_subj_warm + 0.002).min(0.010) })) }
    for t in tweaks {
        let mut q = p.clone();
        t(&mut q);
        let (_, f, bad) = show(&mut q, true);
        let s = m.craft(&f);
        if !bad.bad() && s > best + 0.015 { best = s; t(&mut p) }
    }
    p.display.peak_in = scene_white(&linear(c.proxy, &p, fit(c.proxy.h, c.proxy.w).as_ref()));
    (y, p, name, lead)
}

/// Through 8 bits, as a file would hold it.
pub fn eight(x: &Img) -> Img { x.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() / 255.0) }
