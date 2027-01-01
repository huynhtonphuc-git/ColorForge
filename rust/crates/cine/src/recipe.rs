//! A look kept by name: what it aims for, not how one photo got there. Each photo it is used on is solved for it anew, so a set of
//! photos comes out alike in tone and colour even where their light differed.
use crate::critic::Scene;
use crate::grade::{linear, scene_white, Params, Wash};
use crate::look::{compose, palette, recommend, Spec};
use crate::plan::{scene_stops, solve, Depth};
use crate::stats::Stats;
use crate::color::{eotf, hue};
use cf_core::{color::V3, fast::Fast, ops, Img};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Recipe {
    pub name: String,
    pub spec: Spec,
    /// how strongly depth is used
    pub depth: f64,
    pub mono: Option<V3>,
    /// the user's controls
    #[serde(default)]
    pub grade: Value,
}

/// A sketch of a picture the user likes: 8-bit sRGB.
pub struct Sketch { pub h: usize, pub w: usize, pub px: Vec<u8> }

impl Sketch {
    pub fn read(v: &Value) -> Option<Sketch> {
        let n = |k: &str| v[k].as_u64().map(|v| v as usize);
        let px: Vec<u8> = v["px"].as_array()?.iter().map(|v| v.as_u64().map(|v| v.min(255) as u8)).collect::<Option<_>>()?;
        let s = Sketch { h: n("h")?, w: n("w")?, px };
        (s.h >= 16 && s.w >= 16 && s.h.checked_mul(s.w)?.checked_mul(3)? == s.px.len()).then_some(s)
    }
}

impl Recipe {
    /// The tone and the colour of its darks, middles and lights, measured in another picture. No pixel of it is used.
    pub fn like(s: &Sketch, name: &str) -> Recipe {
        let back = cf_core::color::inv(&crate::color::K.srgb);
        let x = Img { h: s.h, w: s.w, c: 3, d: s.px.chunks_exact(3).flat_map(|p| cf_core::color::apply(&back, [p[0], p[1], p[2]].map(|v| eotf(v as f64 / 255.0))).map(|v| v as f32)).collect() };
        let st = Stats::of(&x);
        let (t, _) = recommend(&st, None, None);
        let base = compose(t, &palette("natural"));
        let d = crate::grade::Display { contrast: base.display_contrast, mid_out: base.display_mid, ..Default::default() };
        // the picture is display light; the look aims in scene light
        let at = |v: f64| scene_stops(v.clamp(-7.0, 2.2), &d);
        let (key, lo, hi) = (at(st.median), at(st.p5), at(st.p95));
        let spread = (hi - lo).clamp(2.0, 9.0);
        let wash = |(a, b): (f64, f64)| -> Wash { (hue(a, b), a.qhypot(b)) };
        let grey = st.chroma_p95 < 0.012;
        let lit = st.light_frac > 0.01;
        let mut lights: Vec<(f64, f64)> = if lit { st.light_hue_hist.iter().enumerate().map(|(i, v)| (*v, (i as f64 + 0.5) * 10.0)).filter(|v| v.0 > 0.12).collect() } else { vec![] };
        lights.sort_by(|a, b| b.0.total_cmp(&a.0));
        let spec = Spec {
            name: format!("{}+picture", t.name), key: key.clamp(-3.5, 1.2), spread, shadow_share: ((key - lo) / spread).clamp(0.35, 0.65), exposure_limit: (-3.0, 2.0), contrast_limit: (0.7, 1.7), anchors: vec![0.0], anchor_range: (0.0, 0.0), split: 0.0,
            chroma_p95: st.chroma_p95.max(0.01), chroma_limit: (0.3, 1.6), tint_shadows: wash((0.0, 0.0)), skip_editor_warm: true, hue_drift: 0.0, sat_highlights: 0.0, sat_shadows: 0.0, chroma_knee: 0.33, wb_neutralize: 0.0,
            light_anchors: lights.iter().take(3).map(|v| v.1).collect(), light_pull: if lit { 0.4 } else { 0.0 }, role_targets: st.zone_ab.to_vec(), role_reach: 0.85, role_cast: 0.75, light_keep: 0.0, skin_protect: 0.5, fresh: true, ..base
        };
        Recipe { name: name.into(), spec, depth: 0.6, mono: grey.then_some(crate::color::K.luma), grade: Value::Null }
    }

    /// Solved for a photo.
    pub fn cook(&self, c: &Scene, strength: f64) -> Params {
        let mut p = solve(c.proxy, c.stats, &self.spec, strength, 3);
        if let Some((n, r)) = c.near.filter(|_| self.depth > 0.0) { Depth::plan(c.proxy, n, r, strength, self.spec.fresh).put(&mut p, self.depth) }
        if let Some(m) = self.mono { p = Params { mono: Some(m), depth_cool: 0.0, depth_subj_warm: 0.0, depth_desat: 0.0, ..p.tone_only() } }
        let near = c.near.map(|(n, _)| ops::resize_linear(n, c.proxy.h, c.proxy.w));
        p.display.peak_in = scene_white(&linear(c.proxy, &p, near.as_ref()));
        p
    }
}
