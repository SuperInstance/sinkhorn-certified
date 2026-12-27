# sinkhorn-certified

Sinkhorn optimal transport that returns a **rigorous bracket on the true
(unregularized) OT cost** — or honestly refuses. Zero dependencies, MIT.

## The problem
Entropic OT output usually arrives with no error statement: marginals are
approximately met and the entropic cost is biased. Rust's OT crate
(`rust-optimal-transport`) has been stale since 2022-02 (crates.io,
2026-12-27). This crate returns, with every plan: exact marginal violation,
a dual-potential lower bound, an Altschuler-rounded feasible-plan upper
bound, and `CannotCertify` when the bracket exceeds your tolerance.

## Measured (examples/demo.rs)
Points {0,1,3,6} -> {0.5,2,2.5,5}, squared cost. Exact OT = 0.625000
(1-D quantile formula, included). Brackets: eps=0.1 -> [0.486, 0.625]
(cannot certify at 5% tol — correctly refused); eps=0.01 -> [0.611, 0.625],
marginal error 2.3e-15; eps=0.001 -> [0.624, 0.625]. The bracket always
contains the exact value in tests; log-domain stabilization plus
epsilon-annealing warm starts keep small eps tractable.

## Usage
```rust
use sinkhorn_certified::*;
let c = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
match sinkhorn_certified(&c, &[0.5, 0.5], &[0.5, 0.5], 0.01, 0.05, 10_000) {
    OtResult::Certified(cert) => println!("[{}, {}]", cert.lower_bound, cert.upper_bound),
    OtResult::CannotCertify { .. } => println!("refused, honestly"),
}
```

## Limitations
- Dense cost matrices; no sparse/low-rank/gromov variants (POT in Python
  remains the broad toolbox — near-miss routing for research breadth).
- Bracket width shrinks with eps but iteration count grows; the refusal
  state is a feature: it tells you eps/tol are mismatched.

## What goes with this
`entropy-estimators` (entropic bias bookkeeping), `manski-bounds`
(partial identification — same honesty family), `anytime-valid`,
`mixing-certificates`.

## Help improve this crate
Issues and PRs welcome — especially counterexamples: a certificate that
verifies but shouldn't, or a case that should certify and doesn't, is the
most valuable bug report possible here. If you use this in production,
a note saying so (and what for) helps prioritize.
