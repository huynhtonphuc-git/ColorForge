//! Look 1: five or six ways to grade this photo are solved on a small copy, measured and scored, and the best safe one is solved fully.
use cf_core::fast::Fast;
use crate::color::*;
use crate::film::{Library, Models};
use crate::grade::*;
use crate::look::{compose, palette, round, Spec, Tonal};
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
    let depth = c.near.map(|(n, relief)| Depth::plan(c.proxy, n, relief, strength, y.fresh));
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

/// A grade to choose from: name, why, look, how strongly depth is used, and whether it is black and white.
struct Idea { name: &'static str, why: String, spec: Spec, depth: f64, mono: bool, colour: bool }

/// Different pictures of one photo. Every number here is an `assumption`, by eye.
fn ideas(s: &Stats, t: &Tonal) -> Vec<Idea> {
    let day = !matches!(t.name, "dusk" | "night");
    let base = Spec { fresh: true, skin_protect: 0.7, cine: 0.55, ..free(&compose(t, &palette("natural"))) };
    let idea = |name, why: &str, depth, spec| Idea { name, why: why.into(), spec, depth, mono: false, colour: matches!(name, "Golden light" | "Teal and orange" | "Cold blue") };
    let lit = s.light_frac > 0.01;
    let mut o = vec![
        idea("Golden light", if s.warm_frac > s.cool_frac { "the warm light already here, carried through the whole frame" } else { "a warm counterpoint to this cool scene" }, 1.0, Spec {
            name: format!("{}+golden", t.name), wb_neutralize: 0.0, tint_shadows: (48.0, 0.018), tint_mids: (68.0, 0.034), tint_highlights: (76.0, 0.050), split: 0.0, chroma_p95: base.chroma_p95.max(0.15), ..base.clone()
        }),
        idea("Teal and orange", if s.warm_frac.min(s.cool_frac) > 0.15 { "warm and cool are both in the scene; this sets them against each other" } else { "cool shadows behind warm skin and lights, for depth by colour" }, 1.1, Spec {
            name: format!("{}+teal_orange", t.name), wb_neutralize: 0.2, tint_shadows: (218.0, 0.056), tint_mids: (52.0, 0.008), tint_highlights: (62.0, 0.042), split: 0.02, display_contrast: t.contrast() + 0.06, sat_shadows: 0.15, ..base.clone()
        }),
        idea("Cold blue", if s.cool_frac > s.warm_frac { "the scene is already cool; this takes it to dusk" } else { "a cold reading of the scene, warm things kept as accents" }, 1.0, Spec {
            name: format!("{}+cold", t.name), wb_neutralize: 0.0, tint_shadows: (250.0, 0.050), tint_mids: (240.0, 0.036), tint_highlights: (222.0, 0.026), skip_editor_warm: true, split: 0.0, key: t.key() - 0.4, cine: 0.7, fade: 0.15, ..base.clone()
        }),
        idea("Silver", "little colour and hard contrast, as a print that kept its silver", 0.6, Spec {
            name: format!("{}+silver", t.name), wb_neutralize: 0.3, fade: 0.5, display_contrast: 1.5, local_contrast: 1.18, split: 0.012, cine: 0.3, skin_protect: 0.3, ..base.clone()
        }),
        idea("Low key", if lit { "the lamps carry the picture and the rest falls into the dark" } else { "the frame sinks into shadow and the subject holds the light" }, 1.15, Spec {
            name: format!("{}+low_key", t.name), key: t.key() - if day { 0.5 } else { 0.25 }, display_contrast: 1.35, cine: 0.8, sat_shadows: 0.4, split: 0.014, local_contrast: 1.12, ..base.clone()
        }),
        Idea { name: "Black and white", why: String::new(), depth: 0.6, mono: true, colour: false, spec: Spec { name: format!("{}+mono", t.name), display_contrast: 1.35, local_contrast: 1.15, cine: 0.35, ..base.clone() } },
    ];
    if day {
        o.push(idea("Soft pastel", "light and open, with quiet colour and gentle contrast", 0.5, Spec {
            name: format!("{}+pastel", t.name), key: t.key() + 0.5, spread: t.spread() * 0.8, display_contrast: 1.02, cine: 0.0, fade: 0.2, tint_shadows: (290.0, 0.010), tint_highlights: (72.0, 0.012), sat_shadows: 0.1, density: base.density * 0.4, ..base.clone()
        }));
    }
    o
}

/// The filter in front of black-and-white film that parts the tones of this photo best.
fn filter(x: &Img, skin: bool) -> (&'static str, [f64; 3]) {
    let all: Vec<_> = crate::adjust::FILTERS[..5].iter().map(|f| (f.1, f.2)).collect();
    let parts = |m: [f64; 3]| {
        let v: Vec<f64> = x.d.chunks_exact(3).map(|p| ((p[0] as f64 * m[0] + p[1] as f64 * m[1] + p[2] as f64 * m[2]).max(1e-4) / 0.18).qlog2()).collect();
        let step = |i: usize, j: usize| (v[i] - v[j]).abs().min(2.0);
        (0..(x.h - 1) * x.w).filter(|i| i % x.w != x.w - 1).map(|i| step(i, i + 1) + step(i, i + x.w)).sum::<f64>()
    };
    // green darkens skin and red flattens it; another filter than none must be worth it
    let n = if skin { 3 } else { all.len() };
    all[..n].iter().copied().enumerate().map(|(i, f)| (parts(f.1) * if i == 0 { 1.03 } else { 1.0 }, f)).reduce(|a, b| if b.0 > a.0 { b } else { a }).unwrap().1
}

/// How different two pictures look: mean distance in Oklab, colour counted three times.
fn apart(a: &[V3], b: &[V3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| ((a[0] - b[0]).powi(2) + 9.0 * ((a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))).sqrt()).sum::<f64>() / a.len() as f64
}

/// Least distance between two looks on offer (`assumption`: clearly different side by side).
const APART: f64 = 0.035;

/// Up to three further looks that differ from `shown` and from each other, none with a fault: name, reason, look, parameters.
/// The black and white one always comes last where there is one. all: every idea without a fault, alike or not.
pub fn others(c: &Scene, t: &Tonal, strength: f64, m: &Models, shown: &[&Params], all: bool) -> Vec<(String, String, Spec, Params)> {
    let base = render(c.proxy, &Params::neutral(c.proxy), None);
    let depth = c.near.map(|(n, relief)| Depth::plan(c.proxy, n, relief, strength, true));
    let small = proxy(c.proxy, 160.0);
    let neutral = ops::resize_area(&base, small.h, small.w);
    let state = State::of(&neutral, None);
    let near = c.near.map(|(n, _)| ops::resize_linear(n, small.h, small.w));
    let made = |p: &Params| render(&small, p, near.as_ref());
    let mut seen: Vec<Vec<V3>> = shown.iter().map(|p| coded_lab(&made(p))).collect();
    seen.push(coded_lab(&neutral));
    let mut pool: Vec<_> = ideas(c.stats, t).into_par_iter().map(|i| {
        let mut p = solve(c.proxy, c.stats, &i.spec, strength, 3);
        if let Some(d) = &depth { d.put(&mut p, i.depth) }
        let mut why = i.why.clone();
        if i.mono {
            let (name, mix) = filter(&small, c.stats.skin_frac > 0.05);
            why = format!("colour left out; {name} parts the tones of this scene best");
            p = Params { mono: Some(std::array::from_fn(|k| K.luma[k] + strength * (mix[k] - K.luma[k]))), depth_cool: 0.0, depth_subj_warm: 0.0, ..p.tone_only() };
        }
        p.display.peak_in = scene_white(&linear(&small, &p, near.as_ref()));
        let x = made(&p);
        let (f, k) = craft(&state, &neutral, &x);
        // black and white has no skin colour to keep
        let bad = if i.mono { k.crushed > 0.10 || k.clipped > 0.03 } else { k.bad() };
        (i, why, p, coded_lab(&x), m.craft(&f), bad)
    }).filter(|o| !o.5).collect();
    let mono = pool.iter().position(|o| o.0.mono).map(|i| pool.remove(i));
    let mut out = if all { std::mem::take(&mut pool) } else { vec![] };
    // one that differs by its colour, one by its light and dark
    for colour in [true, false] {
        // the most different one, a better made one first among equals
        let best = pool.iter().enumerate().filter(|(_, o)| o.0.colour == colour).map(|(i, o)| (i, seen.iter().map(|s| apart(s, &o.3)).fold(f64::INFINITY, f64::min), o.4)).filter(|b| b.1 >= APART).max_by(|a, b| (a.1 + 0.02 * a.2).total_cmp(&(b.1 + 0.02 * b.2)));
        let Some((i, ..)) = best else { continue };
        let o = pool.remove(i);
        seen.push(o.3.clone());
        out.push(o);
    }
    out.into_iter().chain(mono).map(|(i, why, p, ..)| (i.name.to_string(), why, i.spec, p)).collect()
}

/// Through 8 bits, as a file would hold it.
pub fn eight(x: &Img) -> Img { x.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() / 255.0) }
