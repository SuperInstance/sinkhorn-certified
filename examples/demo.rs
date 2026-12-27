use sinkhorn_certified::*;
fn main() {
    let x: [f64;4] = [0.0,1.0,3.0,6.0]; let y: [f64;4] = [0.5,2.0,2.5,5.0];
    let a = vec![0.25;4]; let b = vec![0.25;4];
    let c: Vec<Vec<f64>> = x.iter().map(|xi| y.iter().map(|yj| (xi-yj).powi(2)).collect()).collect();
    println!("exact OT (1-D quantile): {:.6}", ot_1d_exact(&x,&a,&y,&b,2));
    for eps in [0.1, 0.01, 0.001] {
        match sinkhorn_certified(&c,&a,&b,eps,0.05,20000) {
            OtResult::Certified(cert) => println!("eps={eps}: bracket [{:.6}, {:.6}] marginal_err {:.2e} iters {}",
                cert.lower_bound, cert.upper_bound, cert.marginal_error, cert.iterations),
            OtResult::CannotCertify{lower_bound,upper_bound,..} =>
                println!("eps={eps}: cannot certify, bracket [{lower_bound:.6}, {upper_bound:.6}]"),
        }
    }
}
