//! Sinkhorn optimal transport with certificates.
//!
//! Entropic OT via Sinkhorn iteration is everywhere, but the usual output —
//! a transport plan and a cost — comes with no statement of how wrong it is:
//! marginals are only approximately met, and the entropic cost is biased
//! relative to true OT. The maintained Rust OT crate (`rust-optimal-transport`)
//! has been stale since 2022. This crate returns, with every plan:
//!   * the exact marginal violation,
//!   * a rigorous bracket `[lower, upper]` on the *true* (unregularized) OT
//!     cost, via dual potentials (lower) and Altschuler-style rounding to a
//!     feasible plan (upper),
//!   * or an explicit `CannotCertify` when the bracket is wider than the
//!     caller's tolerance — honest refusal instead of a confident number.
//!
//! Log-domain stabilization throughout, so small epsilon does not underflow.
//! Exact 1-D OT (quantile formula) included as ground truth / fast path.

#[derive(Clone, Debug)]
pub struct OtCertificate {
    /// Transport plan, row-major n x m.
    pub plan: Vec<Vec<f64>>,
    /// Entropic cost <C, P> of the returned plan.
    pub plan_cost: f64,
    /// Rigorous lower bound on true OT cost (dual feasible potentials).
    pub lower_bound: f64,
    /// Rigorous upper bound: cost of a rounded exactly-feasible plan.
    pub upper_bound: f64,
    /// max marginal violation of `plan`.
    pub marginal_error: f64,
    pub iterations: usize,
}

#[derive(Clone, Debug)]
pub enum OtResult {
    Certified(OtCertificate),
    /// Bracket wider than requested tolerance; carries the best bracket found.
    CannotCertify { lower_bound: f64, upper_bound: f64, marginal_error: f64 },
}

/// Round a near-feasible plan to exactly feasible (Altschuler–Weed–Rigollet):
/// scale rows/columns down to meet marginals, add rank-1 correction.
fn round_plan(p: &[Vec<f64>], a: &[f64], b: &[f64]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b.len();
    let mut q = p.to_vec();
    // Row scaling down.
    for i in 0..n {
        let rs: f64 = q[i].iter().sum();
        if rs > 0.0 {
            let f = (a[i] / rs).min(1.0);
            for v in &mut q[i] {
                *v *= f;
            }
        }
    }
    // Column scaling down.
    for j in 0..m {
        let cs: f64 = (0..n).map(|i| q[i][j]).sum();
        if cs > 0.0 {
            let f = (b[j] / cs).min(1.0);
            for i in 0..n {
                q[i][j] *= f;
            }
        }
    }
    // Rank-1 correction for the residual marginals.
    let ra: Vec<f64> = (0..n).map(|i| a[i] - q[i].iter().sum::<f64>()).collect();
    let rb: Vec<f64> = (0..m).map(|j| b[j] - (0..n).map(|i| q[i][j]).sum::<f64>()).collect();
    let tot: f64 = ra.iter().sum();
    if tot > 1e-15 {
        for i in 0..n {
            for j in 0..m {
                q[i][j] += ra[i] * rb[j] / tot;
            }
        }
    }
    q
}

fn cost(c: &[Vec<f64>], p: &[Vec<f64>]) -> f64 {
    c.iter().zip(p).flat_map(|(cr, pr)| cr.iter().zip(pr).map(|(x, y)| x * y)).sum()
}

/// Sinkhorn with certificate. `eps` entropic regularization, `tol` required
/// bracket width relative to cost scale, `max_iter` iteration cap.
pub fn sinkhorn_certified(
    cost_m: &[Vec<f64>],
    a: &[f64],
    b: &[f64],
    eps: f64,
    tol: f64,
    max_iter: usize,
) -> OtResult {
    let n = a.len();
    let m = b.len();
    assert!(eps > 0.0 && cost_m.len() == n && cost_m[0].len() == m);
    // Log-domain potentials f (n), g (m): P_ij = exp((f_i + g_j - C_ij)/eps).
    let mut f = vec![0.0; n];
    let mut g = vec![0.0; m];
    let loga: Vec<f64> = a.iter().map(|v| v.ln()).collect();
    let logb: Vec<f64> = b.iter().map(|v| v.ln()).collect();
    let mut iterations = 0;
    // Epsilon-annealing: warm-start from larger eps, where convergence is
    // fast, down to the target. Without this, small-eps Sinkhorn crawls.
    let stages = [eps * 16.0, eps * 8.0, eps * 4.0, eps * 2.0, eps];
    let per_stage = (max_iter / stages.len()).max(50);
    for (stage, &e) in stages.iter().enumerate() {
        let budget = if stage == stages.len() - 1 { max_iter } else { per_stage };
        for it in 0..budget {
            iterations += 1;
            for i in 0..n {
                let mx = (0..m).map(|j| (g[j] - cost_m[i][j]) / e).fold(f64::NEG_INFINITY, f64::max);
                let s: f64 = (0..m).map(|j| ((g[j] - cost_m[i][j]) / e - mx).exp()).sum();
                f[i] = e * (loga[i] - mx - s.ln());
            }
            for j in 0..m {
                let mx = (0..n).map(|i| (f[i] - cost_m[i][j]) / e).fold(f64::NEG_INFINITY, f64::max);
                let s: f64 = (0..n).map(|i| ((f[i] - cost_m[i][j]) / e - mx).exp()).sum();
                g[j] = e * (logb[j] - mx - s.ln());
            }
            if it % 20 == 19 {
                let (_, me) = plan_and_error(cost_m, &f, &g, e, a, b);
                if me < 1e-13 {
                    break;
                }
            }
        }
    }
    let (plan, marginal_error) = plan_and_error(cost_m, &f, &g, eps, a, b);
    // Dual lower bound: potentials (f,g) from entropic problem satisfy
    // f_i + g_j - C_ij <= eps * log P_ij ... not dual feasible for exact OT.
    // Make feasible: shift g down by max violation of f_i+g_j <= C_ij.
    let mut viol = f64::NEG_INFINITY;
    for i in 0..n {
        for j in 0..m {
            viol = viol.max(f[i] + g[j] - cost_m[i][j]);
        }
    }
    let lower = a.iter().zip(&f).map(|(x, y)| x * y).sum::<f64>()
        + b.iter().zip(&g).map(|(x, y)| x * (y - viol.max(0.0))).sum::<f64>();
    let rounded = round_plan(&plan, a, b);
    let upper = cost(cost_m, &rounded);
    let scale = upper.abs().max(1.0);
    if upper - lower <= tol * scale {
        OtResult::Certified(OtCertificate {
            plan_cost: cost(cost_m, &plan),
            plan,
            lower_bound: lower,
            upper_bound: upper,
            marginal_error,
            iterations,
        })
    } else {
        OtResult::CannotCertify { lower_bound: lower, upper_bound: upper, marginal_error }
    }
}

fn plan_and_error(
    c: &[Vec<f64>],
    f: &[f64],
    g: &[f64],
    eps: f64,
    a: &[f64],
    b: &[f64],
) -> (Vec<Vec<f64>>, f64) {
    let n = a.len();
    let m = b.len();
    let plan: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..m).map(|j| ((f[i] + g[j] - c[i][j]) / eps).exp()).collect())
        .collect();
    let mut me = 0.0f64;
    for i in 0..n {
        me = me.max((plan[i].iter().sum::<f64>() - a[i]).abs());
    }
    for j in 0..m {
        me = me.max(((0..n).map(|i| plan[i][j]).sum::<f64>() - b[j]).abs());
    }
    (plan, me)
}

/// Exact 1-D OT cost for empirical distributions with weights, cost |x-y|^p
/// (p=1 or 2) via quantile integration over merged breakpoints.
pub fn ot_1d_exact(x: &[f64], wx: &[f64], y: &[f64], wy: &[f64], p: u32) -> f64 {
    let mut xs: Vec<(f64, f64)> = x.iter().cloned().zip(wx.iter().cloned()).collect();
    let mut ys: Vec<(f64, f64)> = y.iter().cloned().zip(wy.iter().cloned()).collect();
    xs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    ys.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mut i, mut j) = (0usize, 0usize);
    let (mut rx, mut ry) = (xs[0].1, ys[0].1);
    let mut total = 0.0;
    loop {
        let w = rx.min(ry);
        total += w * (xs[i].0 - ys[j].0).abs().powi(p as i32);
        rx -= w;
        ry -= w;
        if rx < 1e-15 {
            i += 1;
            if i >= xs.len() {
                break;
            }
            rx = xs[i].1;
        }
        if ry < 1e-15 {
            j += 1;
            if j >= ys.len() {
                break;
            }
            ry = ys[j].1;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bracket_contains_exact_1d() {
        // 1-D points embedded as cost matrix; exact answer from ot_1d_exact.
        let x: [f64; 4] = [0.0, 1.0, 3.0, 6.0];
        let y: [f64; 4] = [0.5, 2.0, 2.5, 5.0];
        let a = vec![0.25; 4];
        let b = vec![0.25; 4];
        let c: Vec<Vec<f64>> = x.iter().map(|xi| y.iter().map(|yj| (xi - yj).powi(2)).collect()).collect();
        let exact = ot_1d_exact(&x, &a, &y, &b, 2);
        match sinkhorn_certified(&c, &a, &b, 0.01, 0.05, 5000) {
            OtResult::Certified(cert) => {
                assert!(cert.lower_bound <= exact + 1e-9, "{} <= {exact}", cert.lower_bound);
                assert!(cert.upper_bound >= exact - 1e-9, "{} >= {exact}", cert.upper_bound);
                assert!(cert.marginal_error < 1e-6);
            }
            OtResult::CannotCertify { lower_bound, upper_bound, .. } => {
                panic!("should certify: [{lower_bound}, {upper_bound}] exact {exact}")
            }
        }
    }
    #[test]
    fn identity_transport_zero_cost() {
        let n = 5;
        let a = vec![0.2; n];
        let c: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| ((i as f64 - j as f64) * 0.5).powi(2)).collect())
            .collect();
        match sinkhorn_certified(&c, &a, &a, 0.001, 0.01, 20000) {
            OtResult::Certified(cert) => {
                assert!(cert.upper_bound < 0.01, "upper {}", cert.upper_bound);
                assert!(cert.lower_bound <= 0.0 + 1e-9);
            }
            other => panic!("expected certified, got {other:?}"),
        }
    }
    #[test]
    fn honest_refusal_when_tol_impossible() {
        // Huge eps => entropic bias huge => bracket wide => refuse tight tol.
        let c = vec![vec![0.0, 10.0], vec![10.0, 0.0]];
        let a = vec![0.5, 0.5];
        match sinkhorn_certified(&c, &a, &a, 100.0, 1e-9, 200) {
            OtResult::CannotCertify { lower_bound, upper_bound, .. } => {
                assert!(lower_bound <= 0.0 + 1e-9 && upper_bound >= 0.0);
            }
            OtResult::Certified(cert) => panic!("must not certify: {cert:?}"),
        }
    }
    #[test]
    fn ot_1d_known_values() {
        // Shift by 1: W1 = 1, W2^2 = 1.
        assert!((ot_1d_exact(&[0.0, 2.0], &[0.5, 0.5], &[1.0, 3.0], &[0.5, 0.5], 1) - 1.0).abs() < 1e-12);
        assert!((ot_1d_exact(&[0.0], &[1.0], &[3.0], &[1.0], 2) - 9.0).abs() < 1e-12);
    }
}
