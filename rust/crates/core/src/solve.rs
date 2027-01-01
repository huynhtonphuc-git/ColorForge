//! Small numerical tools: least squares, curve fits, statistics and the monotone spline.

/// Singular value decomposition of a tall matrix given by columns (one-sided Jacobi): a = u s v^T. Returns (u s by columns, v by columns).
fn svd(mut a: Vec<Vec<f64>>) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| (i == j) as u8 as f64).collect()).collect();
    for _ in 0..60 {
        let mut off = 0f64;
        for p in 0..n {
            for q in p + 1..n {
                let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
                let (pp, qq, pq) = (dot(&a[p], &a[p]), dot(&a[q], &a[q]), dot(&a[p], &a[q]));
                if pq == 0.0 || pq.abs() <= 1e-15 * (pp * qq).sqrt() { continue }
                off = off.max(pq.abs() / (pp * qq).sqrt());
                let z = (qq - pp) / (2.0 * pq);
                let t = z.signum() / (z.abs() + (1.0 + z * z).sqrt());
                let t = if z == 0.0 { 1.0 } else { t };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for m in [&mut a, &mut v] {
                    let (l, r) = m.split_at_mut(q);
                    for (x, y) in l[p].iter_mut().zip(r[0].iter_mut()) {
                        (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
                    }
                }
            }
        }
        if off < 1e-14 { break }
    }
    (a, v)
}

/// Singular values, largest first, and the right singular vectors in the same order.
pub fn singular(columns: Vec<Vec<f64>>) -> Vec<(f64, Vec<f64>)> {
    let (us, v) = svd(columns);
    let mut r: Vec<(f64, Vec<f64>)> = us.iter().map(|c| c.iter().map(|x| x * x).sum::<f64>().sqrt()).zip(v).collect();
    r.sort_by(|a, b| b.0.total_cmp(&a.0));
    r
}

/// The shortest least-squares solution of sum_j columns[j] x_j = b.
pub fn lstsq(columns: Vec<Vec<f64>>, b: &[f64]) -> Vec<f64> {
    let n = columns.len();
    let (us, v) = svd(columns);
    let s2: Vec<f64> = us.iter().map(|c| c.iter().map(|x| x * x).sum()).collect();
    let top = s2.iter().copied().fold(0.0, f64::max);
    let mut x = vec![0.0; n];
    for k in 0..n {
        if s2[k] <= top * 1e-24 { continue }
        let y = us[k].iter().zip(b).map(|(a, b)| a * b).sum::<f64>() / s2[k];
        (0..n).for_each(|i| x[i] += v[k][i] * y);
    }
    x
}

/// Slope and intercept of the straight line through the points.
pub fn line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (sxy, sxx) = x.iter().zip(y).fold((0.0, 0.0), |(a, b), (x, y)| (a + (x - mx) * (y - my), b + (x - mx) * (x - mx)));
    let k = sxy / sxx;
    (k, my - k * mx)
}

/// Least squares in two unknowns within bounds (Levenberg-Marquardt). soft: scale of the soft-L1 loss, or None for plain squares.
pub fn fit2(f: impl Fn([f64; 2]) -> Vec<f64>, p0: [f64; 2], lo: [f64; 2], hi: [f64; 2], soft: Option<f64>) -> [f64; 2] {
    let cost = |r: &[f64]| -> f64 { match soft { None => r.iter().map(|v| v * v).sum(), Some(s) => r.iter().map(|v| 2.0 * s * s * ((1.0 + (v / s).powi(2)).sqrt() - 1.0)).sum() } };
    let clip = |p: [f64; 2]| [p[0].clamp(lo[0], hi[0]), p[1].clamp(lo[1], hi[1])];
    let mut p = clip(p0);
    let mut r = f(p);
    let mut c = cost(&r);
    let mut lam = 1e-3;
    for _ in 0..500 {
        let e = 1e-6;
        let j: [Vec<f64>; 2] = std::array::from_fn(|k| {
            let (mut a, mut b) = (p, p);
            a[k] += e;
            b[k] -= e;
            f(a).iter().zip(f(b)).map(|(x, y)| (x - y) / (2.0 * e)).collect()
        });
        let w: Vec<f64> = r.iter().map(|v| soft.map_or(1.0, |s| 1.0 / (1.0 + (v / s).powi(2)).sqrt())).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).zip(&w).map(|((a, b), w)| a * b * w).sum::<f64>();
        let g = [dot(&j[0], &r), dot(&j[1], &r)];
        let (h00, h01, h11) = (dot(&j[0], &j[0]), dot(&j[0], &j[1]), dot(&j[1], &j[1]));
        // a value held by its bound takes no part in the step
        let held: [bool; 2] = std::array::from_fn(|k| (p[k] <= lo[k] && g[k] > 0.0) || (p[k] >= hi[k] && g[k] < 0.0));
        let mut moved = false;
        while lam < 1e12 {
            let (a, d, b) = (h00 * (1.0 + lam) + 1e-300, h11 * (1.0 + lam) + 1e-300, h01);
            let s = match held {
                [true, true] => [0.0, 0.0],
                [true, false] => [0.0, -g[1] / d],
                [false, true] => [-g[0] / a, 0.0],
                _ => { let det = a * d - b * b; [(-g[0] * d + g[1] * b) / det, (-g[1] * a + g[0] * b) / det] }
            };
            let q = clip([p[0] + s[0], p[1] + s[1]]);
            let rq = f(q);
            let cq = cost(&rq);
            if cq < c {
                moved = (q[0] - p[0]).abs().max((q[1] - p[1]).abs()) > 1e-10;
                (p, r, c) = (q, rq, cq);
                lam = (lam * 0.2).max(1e-12);
                break;
            }
            lam *= 4.0;
        }
        if !moved { break }
    }
    p
}

/// numpy.percentile of f64 values.
pub fn percentile(v: &[f64], p: f64) -> f64 {
    let mut a = v.to_vec();
    if a.is_empty() { return f64::NAN }
    a.sort_by(f64::total_cmp);
    let t = p / 100.0 * (a.len() - 1) as f64;
    let i = (t as usize).min(a.len() - 1);
    a[i] + (t - i as f64) * (a[(i + 1).min(a.len() - 1)] - a[i])
}

pub fn median(v: &[f64]) -> f64 {
    percentile(v, 50.0)
}

/// Cubic spline that never overshoots its points (Fritsch-Butland), as scipy's PchipInterpolator, going on past both ends.
pub struct Pchip {
    x: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl Pchip {
    pub fn new(x: &[f64], y: &[f64]) -> Pchip {
        let n = x.len();
        assert!(n > 2 && y.len() == n);
        let h: Vec<f64> = x.windows(2).map(|a| a[1] - a[0]).collect();
        let m: Vec<f64> = y.windows(2).zip(&h).map(|(a, h)| (a[1] - a[0]) / h).collect();
        let sign = |v: f64| if v > 0.0 { 1 } else if v < 0.0 { -1 } else { 0 };
        let mut d = vec![0.0; n];
        for k in 1..n - 1 {
            if sign(m[k - 1]) == sign(m[k]) && m[k] != 0.0 {
                let (a, b) = (2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]);
                d[k] = (a + b) / (a / m[k - 1] + b / m[k]);
            }
        }
        let edge = |h0: f64, h1: f64, m0: f64, m1: f64| {
            let e = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
            if sign(e) != sign(m0) { 0.0 } else if sign(m0) != sign(m1) && e.abs() > 3.0 * m0.abs() { 3.0 * m0 } else { e }
        };
        d[0] = edge(h[0], h[1], m[0], m[1]);
        d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
        Pchip { x: x.into(), y: y.into(), d }
    }

    pub fn at(&self, v: f64) -> f64 {
        let i = self.x.partition_point(|&a| a <= v).clamp(1, self.x.len() - 1) - 1;
        let h = self.x[i + 1] - self.x[i];
        let m = (self.y[i + 1] - self.y[i]) / h;
        let t = v - self.x[i];
        let q = (self.d[i] + self.d[i + 1] - 2.0 * m) / h;
        self.y[i] + t * (self.d[i] + t * ((m - self.d[i]) / h - q + t * q / h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits() {
        // four points, five unknowns: the shortest solution, as numpy.linalg.lstsq
        let x = lstsq(vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![0.0, 1.0]], &[2.0, 3.0]);
        x.iter().zip([1.0, 1.0, 1.0]).for_each(|(a, b)| assert!((a - b).abs() < 1e-12, "{x:?}"));
        let t: Vec<f64> = (0..20).map(|i| i as f64 / 10.0).collect();
        let p = fit2(|p| t.iter().map(|t| p[0] * (1.0 + p[1] * t).ln() - 0.7 * (1.0 + 2.5 * t).ln()).collect(), [1.0, 1.0], [0.0; 2], [9.0; 2], Some(0.02));
        assert!((p[0] - 0.7).abs() < 1e-7 && (p[1] - 2.5).abs() < 1e-7, "{p:?}");
        let p = fit2(|p| t.iter().map(|t| p[0] * t + p[1] - 3.0 * t - 1.0).collect(), [0.0; 2], [-9.0; 2], [2.0, 9.0], None);
        assert!(p[0] == 2.0 && (p[1] - 1.95).abs() < 1e-7, "{p:?}");
        let s = Pchip::new(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]);
        assert!((s.at(1.3) - 1.3).abs() < 1e-12 && (s.at(-1.0) + 1.0).abs() < 1e-12 && (s.at(3.0) - 3.0).abs() < 1e-12);
    }
}
