//! What graded films did with similar scenes, as numbers only, and two small models trained by CineForge's author: one nudges a look's
//! targets toward what suits the scene, the other ranks finished candidates.
use cf_core::fast::Fast;
use crate::grade::Display;
use crate::look::{round, Palette, Spec, Tonal};
use crate::plan::scene_stops;
use cf_core::cfb::Cfb;
use serde::Deserialize;
use std::path::Path;

/// One family of film looks: medians of a group of frames.
#[derive(Clone, Deserialize)]
pub struct Look {
    pub id: usize,
    group: String,
    pub name: String,
    pub films: usize,
    roles: Vec<(f64, f64)>,
    /// hue, share and chroma of its light sources
    accents: Vec<(f64, f64, f64)>,
    chroma_p95: f64,
}

pub struct Library {
    emb: Vec<f32>,
    roles: Vec<f32>,
    film: Vec<i32>,
    look: Vec<i32>,
    class: Vec<u8>,
    classes: Vec<String>,
    pub looks: Vec<Look>,
}

pub const DIM: usize = 768;

pub fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

/// Film light that may stand as reference for a tonal style: a sunlit photo is never graded toward a night frame.
fn light_for(tonal: &str) -> &'static [&'static str] {
    match tonal {
        "dusk" => &["day_soft", "day_overcast", "mixed", "practical", "artificial", "fire", "night_moon"],
        "night" => &["practical", "artificial", "fire", "night_moon"],
        _ => &["day_sunny", "day_soft", "day_overcast", "mixed"],
    }
}

fn ints(c: &Cfb, n: &str) -> Result<Vec<i32>, String> { Ok(c.f64(n)?.iter().map(|v| *v as i32).collect()) }

impl Library {
    pub fn load(dir: &Path) -> Result<Library, String> {
        let c = Cfb::open(dir.join("library.cfb"))?;
        let f = dir.join("looks.json");
        let looks = serde_json::from_slice(&std::fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?).map_err(|e| format!("{}: {e}", f.display()))?;
        Ok(Library { emb: c.f32("emb")?, roles: c.f32("roles")?, film: ints(&c, "film")?, look: ints(&c, "look")?, class: ints(&c, "cls")?.iter().map(|v| *v as u8).collect(), classes: serde_json::from_value(c.meta["classes"].clone()).map_err(|e| e.to_string())?, looks })
    }

    fn emb(&self, i: usize) -> &[f32] { &self.emb[i * DIM..][..DIM] }

    /// The frames that show the most similar scenes in fitting light, at most two from one film, with their likeness.
    pub fn similar(&self, v: &[f32], n: usize, tonal: &str) -> Vec<(usize, f32)> {
        let ok: Vec<bool> = self.classes.iter().map(|c| light_for(tonal).contains(&c.as_str())).collect();
        let mut s: Vec<(usize, f32)> = (0..self.film.len()).filter(|&i| ok[self.class[i] as usize]).map(|i| (i, dot(self.emb(i), v))).collect();
        s.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut seen = std::collections::HashMap::new();
        s.into_iter().filter(|(i, _)| { let k = seen.entry(self.film[*i]).or_insert(0); *k += 1; *k <= 2 }).take(n).collect()
    }

    /// Of similar frames the six whose looks agree most; averaging opposite looks would give grey.
    fn coherent(&self, pool: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let role = |i: usize| &self.roles[i * 6..][..6];
        let n = pool.len().min(6);
        let near = |c: usize| {
            let mut d: Vec<(f32, usize)> = pool.iter().enumerate().map(|(j, p)| (role(pool[c].0).iter().zip(role(p.0)).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt(), j)).collect();
            d.sort_by(|a, b| a.0.total_cmp(&b.0));
            d.truncate(n);
            d
        };
        let best = (0..(pool.len() / 2).max(1)).map(near).min_by(|a, b| { let s = |v: &[(f32, usize)]| v.iter().map(|v| v.0).sum::<f32>(); s(a).total_cmp(&s(b)) }).unwrap();
        best.iter().map(|&(_, j)| pool[j]).collect()
    }

    /// Mean role colours of the coherent similar frames; None with too few of them.
    pub fn similar_roles(&self, v: &[f32], tonal: &str) -> Option<[(f64, f64); 3]> {
        let pool = self.similar(v, 18, tonal);
        if pool.len() < 4 { return None }
        let g = self.coherent(&pool);
        let w: Vec<f64> = g.iter().map(|p| (p.1 as f64).max(1e-4)).collect();
        let t: f64 = w.iter().sum();
        let at = |k: usize| g.iter().zip(&w).map(|(p, w)| self.roles[p.0 * 6 + k] as f64 * w / t).sum::<f64>();
        Some(std::array::from_fn(|z| (at(2 * z), at(2 * z + 1))))
    }

    /// How much nearer to similar film scenes a picture moved.
    pub fn nearer(&self, from: &[f32], to: &[f32], tonal: &str) -> f64 {
        let p = self.similar(from, 20, tonal);
        if p.is_empty() { return 0.0 }
        p.iter().map(|(i, _)| dot(self.emb(*i), to) as f64 - dot(self.emb(*i), from) as f64).sum::<f64>() / p.len() as f64
    }

    /// The looks to offer: right light, distinct from each other, ranked by how often films used each for scenes like this one
    /// (without the picture's embedding, by how many films use them).
    pub fn pick(&self, tonal: &str, v: Option<&[f32]>, n: usize) -> Vec<&Look> {
        let groups: &[&str] = match tonal { "dusk" => &["day", "dark"], "night" => &["dark"], _ => &["day"] };
        let mut votes = vec![0f64; self.looks.len()];
        if let Some(v) = v {
            for (i, s) in self.similar(v, 60, tonal) { if let Some(k) = self.looks.iter().position(|l| l.id as i32 == self.look[i]) { votes[k] += s as f64 } }
        }
        let mut o: Vec<usize> = (0..self.looks.len()).filter(|&i| groups.contains(&self.looks[i].group.as_str())).collect();
        o.sort_by(|&a, &b| votes[b].total_cmp(&votes[a]).then(self.looks[b].films.cmp(&self.looks[a].films)));
        let mut out: Vec<&Look> = vec![];
        for l in o.iter().map(|&i| &self.looks[i]) {
            let apart = |o: &&Look| l.roles.iter().zip(&o.roles).map(|(a, b)| (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sum::<f64>().sqrt() >= 0.02;
            if out.len() < n && out.iter().all(apart) { out.push(l) }
        }
        out
    }
}

impl Look {
    /// How far a film look goes is an assumption, judged by eye. Films are less colourful than photo edits; its chroma meets them halfway.
    pub fn palette(&self) -> Palette {
        Palette {
            name: format!("design:film{:02}", self.id), chroma_p95: 0.5 * (self.chroma_p95 + 0.081), chroma_limit: (0.9, 1.4), skin_protect: 0.85, hue_drift: 0.0, sat_highlights: 0.0, density: 0.3, chroma_knee: 0.33, display_desat_start: 0.8,
            light_anchors: self.accents.iter().map(|a| a.0).collect(), light_pull: 0.7, light_boost: 0.4, role_targets: self.roles.clone(), role_reach: 0.6, role_cast: 0.4, ..Default::default()
        }
    }
}

pub struct Models {
    w: Vec<f32>,
    b: Vec<f32>,
    bank: Vec<f32>,
    bank_y: Vec<f64>,
    class: Vec<f64>,
    global: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    trust: Vec<f64>,
    targets: Vec<String>,
    tonal: Vec<String>,
    ridge: f64,
    knn: usize,
    tau: f64,
    critic_emb: Vec<f64>,
    critic_craft: Vec<f64>,
    critic_film: f64,
    emb_scale: f64,
    scale: Vec<f64>,
}

impl Models {
    pub fn load(dir: &Path) -> Result<Models, String> {
        let c = Cfb::open(dir.join("critic.cfb"))?;
        let names = |k: &str| serde_json::from_value(c.meta[k].clone()).map_err(|e| e.to_string());
        let num = |k: &str| c.num(k).ok_or_else(|| format!("critic.cfb without {k}"));
        Ok(Models {
            w: c.f32("prior_W")?, b: c.f32("prior_b")?, bank: c.f32("prior_bank_emb")?, bank_y: c.f64("prior_bank_y")?, class: c.f64("prior_class_medians")?, global: c.f64("prior_global_median")?, lo: c.f64("prior_p05")?, hi: c.f64("prior_p95")?,
            trust: c.f64("prior_reliability")?, targets: names("targets")?, tonal: names("tonal")?, ridge: num("blend_ridge")?, knn: num("knn_k")? as usize, tau: num("knn_tau")?, critic_emb: c.f64("w_emb")?, critic_craft: c.f64("w_craft")?,
            critic_film: num("w_cinema")?, emb_scale: num("emb_scale")?.max(1e-6), scale: c.f64("scale")?.iter().map(|v| v.max(1e-6)).collect(),
        })
    }

    /// A look's tone and colourfulness moved a little toward what the trained model expects for this scene. Returns how it was read.
    pub fn refine(&self, y: &mut Spec, tonal: &Tonal, v: Option<&[f32]>) -> Option<&'static str> {
        if !y.light_anchors.is_empty() || !y.role_targets.is_empty() { return None }
        let n = self.targets.len();
        let class = self.tonal.iter().position(|t| t == tonal.name).map_or(&self.global[..], |i| &self.class[i * n..][..n]);
        let (guess, sure, mode) = match v {
            Some(v) => {
                let mut s: Vec<(f64, usize)> = self.bank.chunks_exact(DIM).enumerate().map(|(i, b)| (dot(b, v) as f64, i)).collect();
                s.sort_by(|a, b| b.0.total_cmp(&a.0));
                s.truncate(self.knn);
                let w: Vec<f64> = s.iter().map(|q| ((q.0 - s[0].0) / self.tau.max(1e-4)).qexp()).collect();
                let t: f64 = w.iter().sum();
                let g: Vec<f64> = (0..n).map(|j| {
                    let ridge = v.iter().enumerate().map(|(i, v)| (v * self.w[i * n + j]) as f64).sum::<f64>() + self.b[j] as f64;
                    self.ridge * ridge + (1.0 - self.ridge) * s.iter().zip(&w).map(|(q, w)| self.bank_y[q.1 * n + j] * w / t).sum::<f64>()
                }).collect();
                let top = &s[..s.len().min(5)];
                (g, ((top.iter().map(|q| q.0).sum::<f64>() / top.len() as f64 - 0.52) / 0.24).clamp(0.20, 1.0), "siglip_ridge_knn")
            }
            None => (class.to_vec(), 0.35, "class_fallback"),
        };
        let at = |k: &str| self.targets.iter().position(|t| t == k).unwrap();
        let want = |k: &str| { let i = at(k); guess[i].clamp(self.lo[i], self.hi[i]) };
        let usual = |k: &str| class[at(k)];
        let eff = |k: &str| 0.4 * round(sure, 3) * self.trust[at(k)];

        // where the display shows the wanted key and range, in scene stops
        let d = Display { contrast: y.display_contrast, mid_out: y.display_mid, ..Default::default() };
        let key = (0.55 * want("disp_key") + 0.45 * usual("disp_key")).clamp(-4.5, 1.2);
        let spread = (0.60 * want("disp_spread") + 0.40 * usual("disp_spread")).clamp(2.0, 9.0);
        let share = want("shadow_share").clamp(0.46, 0.58);
        let (lo, hi) = (scene_stops((key - share * spread).clamp(-7.5, 2.5), &d), scene_stops((key + (1.0 - share) * spread).clamp(-2.5, 3.8), &d));
        let toward = |now: f64, aim: f64, k: &str, lo: f64, hi: f64| round((now + eff(k) * (aim - now)).clamp(lo, hi), 4);
        let cool = y.skip_editor_warm || (y.anchor_range.0 >= 180.0 && y.anchor_range.1 <= 290.0);
        if !cool && y.split > 0.0 { y.split = toward(y.split, (want("split_warm").max(0.0) * 1.4).min(0.042), "split_warm", 0.0, 0.042) }
        y.key = round(y.key + (scene_stops(key, &d) - y.key).clamp(-0.35, 0.35) * eff("disp_key"), 4);
        y.spread = round((y.spread + ((hi - lo).max(1.5) - y.spread).clamp(-0.65, 0.65) * eff("disp_spread")).max(2.0), 4);
        y.shadow_share = toward(y.shadow_share, share, "shadow_share", 0.46, 0.58);
        y.chroma_p95 = toward(y.chroma_p95, y.chroma_p95 * (want("chroma_p95") / y.chroma_p95.max(1e-4)).clamp(0.85, 1.18), "chroma_p95", 0.0, 1.0);
        y.sat_shadows = toward(y.sat_shadows, (1.0 - want("sat_sh_ratio")).clamp(0.14, 0.42), "sat_sh_ratio", 0.14, 0.42);
        y.sat_highlights = toward(y.sat_highlights, (0.30 - 0.14 * (want("sat_hi_ratio") - 1.0)).clamp(0.12, 0.35), "sat_hi_ratio", 0.12, 0.35);
        y.split = round(y.split, 4);
        Some(mode)
    }

    pub fn craft(&self, f: &[f64; 12]) -> f64 {
        f.iter().zip(&self.critic_craft).zip(&self.scale[1..]).map(|((f, w), s)| f / s * w).sum()
    }

    /// seen: the picture's embedding minus the neutral one, and how much nearer to film it came.
    pub fn score(&self, f: &[f64; 12], seen: Option<(&[f32], f64)>) -> f64 {
        self.craft(f) + seen.map_or(0.0, |(d, film)| d.iter().zip(&self.critic_emb).map(|(d, w)| *d as f64 / self.emb_scale * w).sum::<f64>() + self.critic_film * film / self.scale[0])
    }
}

/// Starting point of a film look: the tone is the cinema look's own.
pub fn spec(t: &Tonal, l: &Look, cine: f64) -> Spec { Spec { cine, ..crate::look::compose(t, &l.palette()) } }

