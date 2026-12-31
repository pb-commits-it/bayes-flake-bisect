//! Pure-Rust regularized incomplete beta $I_x(a, b)$, IEEE-754 bit-space quantile inversion,
//! and symmetric narrower-posterior split-panel 64-point Gauss-Legendre Beta tail quadrature.

use std::fmt;

use super::lgamma::ln_beta;

/// Errors returned by regularized incomplete beta and quadrature routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BetaError {
    InvalidShape,
    InvalidProbability,
    InvalidX,
    InvalidDelta,
    DidNotConverge,
}

impl fmt::Display for BetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "Beta shape parameters must be finite and > 0"),
            Self::InvalidProbability => {
                write!(f, "probability must be finite and within [0.0, 1.0]")
            }
            Self::InvalidX => write!(f, "evaluation point x must be finite"),
            Self::InvalidDelta => write!(f, "delta must be finite and within (-1.0, 1.0)"),
            Self::DidNotConverge => {
                write!(f, "incomplete beta continued fraction did not converge")
            }
        }
    }
}

impl std::error::Error for BetaError {}

/// Positive half of the 64-point Gauss-Legendre nodes and weights on `[-1, 1]`.
/// Full 64-point rule uses `(-x, w)` and `(+x, w)` for each pair.
pub(crate) const GL64_POS: [(f64, f64); 32] = [
    (2.435_029_266_342_443e-2, 4.869_095_700_913_973e-2),
    (7.299_312_178_779_904e-2, 4.857_546_744_150_339e-2),
    (1.214_628_192_961_205_6e-1, 4.834_476_223_480_29e-2),
    (1.696_444_204_239_928e-1, 4.799_938_859_645_833e-2),
    (2.174_236_437_400_070_8e-1, 4.754_016_571_483_031_5e-2),
    (2.646_871_622_087_674e-1, 4.696_818_281_620_999e-2),
    (3.113_228_719_902_109_7e-1, 4.628_479_658_131_439_5e-2),
    (3.572_201_583_376_681e-1, 4.549_162_792_741_812e-2),
    (4.022_701_579_639_916e-1, 4.459_055_816_375_658e-2),
    (4.463_660_172_534_641e-1, 4.358_372_452_932_347e-2),
    (4.894_031_457_070_529_6e-1, 4.247_351_512_365_362_5e-2),
    (5.312_794_640_198_946e-1, 4.126_256_324_262_355e-2),
    (5.718_956_462_026_34e-1, 3.995_374_113_272_036e-2),
    (6.111_553_551_723_933e-1, 3.855_015_317_861_56e-2),
    (6.489_654_712_546_573e-1, 3.705_512_854_024_007e-2),
    (6.852_363_130_542_333e-1, 3.547_221_325_688_236e-2),
    (7.198_818_501_716_109e-1, 3.380_516_183_714_161e-2),
    (7.528_199_072_605_319e-1, 3.205_792_835_485_160_6e-2),
    (7.839_723_589_433_414e-1, 3.023_465_707_240_242_6e-2),
    (8.132_653_151_227_975e-1, 2.833_967_261_425_946e-2),
    (8.406_292_962_525_804e-1, 2.637_746_971_505_464_5e-2),
    (8.659_993_981_540_929e-1, 2.435_270_256_871_093_3e-2),
    (8.893_154_459_951_141e-1, 2.227_017_380_838_321e-2),
    (9.105_221_370_785_028e-1, 2.013_482_315_353_022e-2),
    (9.295_691_721_319_396e-1, 1.795_171_577_569_733_6e-2),
    (9.464_113_748_584_028e-1, 1.572_603_047_602_478_7e-2),
    (9.610_087_996_520_538e-1, 1.346_304_789_671_873_6e-2),
    (9.733_268_277_899_11e-1, 1.116_813_946_013_107_6e-2),
    (9.833_362_538_846_26e-1, 8.846_759_826_363_935e-3),
    (9.910_133_714_767_443e-1, 6.504_457_968_978_368e-3),
    (9.963_401_167_719_552e-1, 4.147_033_260_562_521e-3),
    (9.993_050_417_357_722e-1, 1.783_280_721_696_267_8e-3),
];

#[inline]
pub(crate) fn validate_shapes(a: f64, b: f64) -> Result<(), BetaError> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(BetaError::InvalidShape);
    }
    Ok(())
}

/// Evaluates the regularized incomplete beta function $I_x(a, b) = P(X \le x)$ for
/// $X \sim \text{Beta}(a, b)$ using the DLMF 8.17.22 modified Lentz continued fraction
/// with symmetry reflection and shape-scaled iteration ceiling.
pub fn beta_cdf(x: f64, a: f64, b: f64) -> Result<f64, BetaError> {
    validate_shapes(a, b)?;
    if !x.is_finite() {
        return Err(BetaError::InvalidX);
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x >= 1.0 {
        return Ok(1.0);
    }
    let threshold = (a + 1.0) / (a + b + 2.0);
    if x > threshold {
        let comp = betai_cf(1.0 - x, b, a)?;
        Ok((1.0 - comp).clamp(0.0, 1.0))
    } else {
        betai_cf(x, a, b)
    }
}

fn betai_cf(x: f64, a: f64, b: f64) -> Result<f64, BetaError> {
    const FPMIN: f64 = 1.0e-300;
    const EPS: f64 = 1.0e-14;

    let max_iter = (((a + b).sqrt().ceil() as usize).saturating_mul(8)).clamp(500, 20_000);
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut converged = false;

    for m in 1..=max_iter {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even recurrence step d_{2m}
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd recurrence step d_{2m+1}
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() < EPS {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(BetaError::DidNotConverge);
    }

    let ln_front = a * x.ln() + b * (-x).ln_1p() - ln_beta(a, b) - a.ln();
    let val = if h > 0.0 {
        (ln_front + h.ln()).exp()
    } else {
        ln_front.exp() * h
    };
    Ok(val.clamp(0.0, 1.0))
}

/// Evaluates the exact Beta quantile $Q(p; a, b) = I^{-1}_p(a, b)$ using 62-step IEEE-754 `u64`
/// bit-space bisection over `[0.0, 1.0]`, achieving 1-ULP precision across normal and subnormal scales.
pub fn beta_quantile(p: f64, a: f64, b: f64) -> Result<f64, BetaError> {
    validate_shapes(a, b)?;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(BetaError::InvalidProbability);
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok(1.0);
    }

    let mut lo: u64 = 0.0_f64.to_bits();
    let mut hi: u64 = 1.0_f64.to_bits();
    while lo + 1 < hi {
        let mid = lo + ((hi - lo) >> 1);
        let x = f64::from_bits(mid);
        let cdf = beta_cdf(x, a, b)?;
        if cdf < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let x_lo = f64::from_bits(lo);
    let x_hi = f64::from_bits(hi);
    if lo == 0 {
        return Ok(x_hi);
    }
    let err_lo = (beta_cdf(x_lo, a, b)? - p).abs();
    let err_hi = (beta_cdf(x_hi, a, b)? - p).abs();
    if err_lo <= err_hi {
        Ok(x_lo)
    } else {
        Ok(x_hi)
    }
}

#[inline]
pub(crate) fn beta_variance(a: f64, b: f64) -> f64 {
    let s = a + b;
    (a * b) / (s * s * (s + 1.0))
}

/// Integrates `f_Beta(t; a_outer, b_outer) * g(t, 1 - t)` over `[lo, hi]` split at sorted interior
/// `breakpoints`, applying 64-point Gauss-Legendre quadrature on each sub-panel.
///
/// Passing both `x` and `1 - x` avoids precision loss near `x = 1`. When `a_outer < 1` or
/// `b_outer < 1`, applies the exact singularity-removing power substitution $u = x^{a}$ on
/// sub-panels in `(0, 0.5]` and $v = (1 - x)^{b}$ on sub-panels in `[0.5, 1)`.
pub(crate) fn integrate_beta_expectation<F>(
    a_outer: f64,
    b_outer: f64,
    lo: f64,
    hi: f64,
    breakpoints: &[f64],
    mut g: F,
) -> Result<f64, BetaError>
where
    F: FnMut(f64, f64) -> Result<f64, BetaError>,
{
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Ok(0.0);
    }
    let mut knots = Vec::with_capacity(breakpoints.len() + 3);
    knots.push(lo);
    if (a_outer < 1.0 || b_outer < 1.0) && lo < 0.5 && 0.5 < hi {
        knots.push(0.5);
    }
    for &bp in breakpoints {
        if bp.is_finite() && bp > lo && bp < hi {
            knots.push(bp);
        }
    }
    knots.push(hi);
    knots.sort_by(f64::total_cmp);

    let lb = ln_beta(a_outer, b_outer);
    let mut total = 0.0_f64;

    for win in knots.windows(2) {
        let a_seg = win[0];
        let b_seg = win[1];
        if b_seg <= a_seg {
            continue;
        }

        if a_outer < 1.0 && b_seg <= 0.5 {
            let u_lo = a_seg.powf(a_outer);
            let u_hi = b_seg.powf(a_outer);
            let half = 0.5 * (u_hi - u_lo);
            if half <= 0.0 {
                continue;
            }
            let mid = 0.5 * (u_lo + u_hi);
            let inv_a = 1.0 / a_outer;
            let ln_pref = half.ln() - a_outer.ln() - lb;
            let mut panel_sum = 0.0_f64;
            for &(node, weight) in &GL64_POS {
                for sign in [-1.0_f64, 1.0_f64] {
                    let u = mid + sign * half * node;
                    if u <= 0.0 {
                        continue;
                    }
                    let x = u.powf(inv_a);
                    if x <= 0.0 || x >= 1.0 {
                        continue;
                    }
                    let ln_term = (b_outer - 1.0) * (-x).ln_1p() + ln_pref;
                    if ln_term < -745.0 {
                        continue;
                    }
                    let gv = g(x, 1.0 - x)?;
                    if gv != 0.0 {
                        panel_sum += weight * ln_term.exp() * gv;
                    }
                }
            }
            total += panel_sum;
        } else if b_outer < 1.0 && a_seg >= 0.5 {
            let v_lo = (1.0 - b_seg).powf(b_outer);
            let v_hi = (1.0 - a_seg).powf(b_outer);
            let half = 0.5 * (v_hi - v_lo);
            if half <= 0.0 {
                continue;
            }
            let mid = 0.5 * (v_lo + v_hi);
            let inv_b = 1.0 / b_outer;
            let ln_pref = half.ln() - b_outer.ln() - lb;
            let mut panel_sum = 0.0_f64;
            for &(node, weight) in &GL64_POS {
                for sign in [-1.0_f64, 1.0_f64] {
                    let v = mid + sign * half * node;
                    if v <= 0.0 {
                        continue;
                    }
                    let omx = v.powf(inv_b);
                    if omx <= 0.0 || omx >= 1.0 {
                        continue;
                    }
                    let x = 1.0 - omx;
                    let ln_term = (a_outer - 1.0) * (-omx).ln_1p() + ln_pref;
                    if ln_term < -745.0 {
                        continue;
                    }
                    let gv = g(x, omx)?;
                    if gv != 0.0 {
                        panel_sum += weight * ln_term.exp() * gv;
                    }
                }
            }
            total += panel_sum;
        } else {
            let half = 0.5 * (b_seg - a_seg);
            if half <= 0.0 {
                continue;
            }
            let mid = 0.5 * (a_seg + b_seg);
            let ln_half = half.ln();
            let mut panel_sum = 0.0_f64;

            for &(node, weight) in &GL64_POS {
                for sign in [-1.0_f64, 1.0_f64] {
                    let x = mid + sign * half * node;
                    if x <= 0.0 || x >= 1.0 {
                        continue;
                    }
                    let ln_term =
                        (a_outer - 1.0) * x.ln() + (b_outer - 1.0) * (-x).ln_1p() - lb + ln_half;
                    if ln_term < -745.0 {
                        continue;
                    }
                    let gv = g(x, 1.0 - x)?;
                    if gv != 0.0 {
                        panel_sum += weight * ln_term.exp() * gv;
                    }
                }
            }
            total += panel_sum;
        }
    }

    Ok(total.clamp(0.0, 1.0))
}

/// Computes exact $P(p_1 > p_0)$ for independent $p_1 \sim \text{Beta}(a_1, b_1)$ and
/// $p_0 \sim \text{Beta}(a_0, b_0)$ via symmetric narrower-posterior split-panel 64-point
/// Gauss-Legendre quadrature.
pub fn beta_prob_gt(a1: f64, b1: f64, a0: f64, b0: f64) -> Result<f64, BetaError> {
    validate_shapes(a1, b1)?;
    validate_shapes(a0, b0)?;
    beta_prob_diff_nonneg(a1, b1, a0, b0, 0.0)
}

/// Computes the exact equal-tailed `level` credible interval `(lo, hi)` for $\text{Beta}(a, b)$,
/// where `level` lies strictly inside `(0.0, 1.0)` (e.g., `0.95`).
pub fn beta_credible_interval(a: f64, b: f64, level: f64) -> Result<(f64, f64), BetaError> {
    validate_shapes(a, b)?;
    if !level.is_finite() || level <= 0.0 || level >= 1.0 {
        return Err(BetaError::InvalidProbability);
    }
    let tail = 0.5 * (1.0 - level);
    let lo = beta_quantile(tail, a, b)?;
    let hi = beta_quantile(1.0 - tail, a, b)?;
    Ok((lo, hi))
}

/// Computes exact one-sample exceedance probability $P(p_1 > \text{threshold})$ for
/// $p_1 \sim \text{Beta}(a_1, b_1)$.
pub fn beta_prob_exceeds(a1: f64, b1: f64, threshold: f64) -> Result<f64, BetaError> {
    validate_shapes(a1, b1)?;
    if !threshold.is_finite() {
        return Err(BetaError::InvalidX);
    }
    if threshold <= 0.0 {
        return Ok(1.0);
    }
    if threshold >= 1.0 {
        return Ok(0.0);
    }
    if threshold > 0.5 {
        // Exact reflection 1 - I_t(a, b) = I_{1 - t}(b, a) avoids cancellation near 1.
        beta_cdf(1.0 - threshold, b1, a1)
    } else {
        let cdf = beta_cdf(threshold, a1, b1)?;
        Ok((1.0 - cdf).clamp(0.0, 1.0))
    }
}

/// Computes exact two-sample drift probability $P(p_1 - p_0 > \Delta)$ for independent
/// $p_1 \sim \text{Beta}(a_1, b_1)$ and $p_0 \sim \text{Beta}(a_0, b_0)$ with $\Delta \in (-1, 1)$
/// via symmetric narrower-posterior split-panel 64-point Gauss-Legendre quadrature.
pub fn beta_prob_diff_exceeds(
    a1: f64,
    b1: f64,
    a0: f64,
    b0: f64,
    delta: f64,
) -> Result<f64, BetaError> {
    validate_shapes(a1, b1)?;
    validate_shapes(a0, b0)?;
    if !delta.is_finite() || delta <= -1.0 || delta >= 1.0 {
        return Err(BetaError::InvalidDelta);
    }
    if delta >= 0.0 {
        beta_prob_diff_nonneg(a1, b1, a0, b0, delta)
    } else {
        // Exact symmetry for negative delta: P(p1 - p0 > -d) = 1 - P(p0 - p1 > d).
        let comp = beta_prob_diff_nonneg(a0, b0, a1, b1, -delta)?;
        Ok((1.0 - comp).clamp(0.0, 1.0))
    }
}

/// Internal symmetric narrower-posterior split-panel integrator for $P(p_1 - p_0 > \Delta)$
/// with $\Delta \in [0, 1)$.
pub(crate) fn beta_prob_diff_nonneg(
    a1: f64,
    b1: f64,
    a0: f64,
    b0: f64,
    delta: f64,
) -> Result<f64, BetaError> {
    const TAIL_Q: f64 = 1.0e-13;
    const OTHER_Q: [f64; 5] = [1.0e-10, 0.01, 0.5, 0.99, 1.0 - 1.0e-10];
    const SELF_Q: [f64; 7] = [
        1.0e-10,
        1.0e-6,
        0.01,
        0.5,
        0.99,
        1.0 - 1.0e-6,
        1.0 - 1.0e-10,
    ];

    let var0 = beta_variance(a0, b0);
    let var1 = beta_variance(a1, b1);

    if var0 <= var1 {
        let q0_lo = if a0 < 1.0 {
            0.0
        } else {
            beta_quantile(TAIL_Q, a0, b0)?
        };
        let q0_hi = if b0 < 1.0 {
            1.0
        } else {
            beta_quantile(1.0 - TAIL_Q, a0, b0)?
        };
        let lo = q0_lo.max(0.0);
        let hi = q0_hi.min(1.0 - delta);
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Ok(0.0);
        }
        let mut bps = Vec::with_capacity(OTHER_Q.len() + SELF_Q.len());
        for &q in &OTHER_Q {
            bps.push(beta_quantile(q, a1, b1)? - delta);
        }
        for &q in &SELF_Q {
            bps.push(beta_quantile(q, a0, b0)?);
        }
        integrate_beta_expectation(a0, b0, lo, hi, &bps, |p0, om_p0| {
            // 1 - I_{p0 + delta}(a1, b1) = I_{1 - p0 - delta}(b1, a1) avoids cancellation near 1.
            let rem = om_p0 - delta;
            if rem <= 0.0 {
                Ok(0.0)
            } else if om_p0 < 0.5 {
                beta_cdf(rem, b1, a1)
            } else {
                let cdf = beta_cdf(p0 + delta, a1, b1)?;
                Ok((1.0 - cdf).max(0.0))
            }
        })
    } else {
        let q1_lo = if a1 < 1.0 {
            0.0
        } else {
            beta_quantile(TAIL_Q, a1, b1)?
        };
        let q1_hi = if b1 < 1.0 {
            1.0
        } else {
            beta_quantile(1.0 - TAIL_Q, a1, b1)?
        };
        let lo = q1_lo.max(delta);
        let hi = q1_hi.min(1.0);
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Ok(0.0);
        }
        let mut bps = Vec::with_capacity(OTHER_Q.len() + SELF_Q.len());
        for &q in &OTHER_Q {
            bps.push(beta_quantile(q, a0, b0)? + delta);
        }
        for &q in &SELF_Q {
            bps.push(beta_quantile(q, a1, b1)?);
        }
        integrate_beta_expectation(a1, b1, lo, hi, &bps, |p1, om_p1| {
            if om_p1 < 0.5 && delta == 0.0 {
                let sf = beta_cdf(om_p1, b0, a0)?;
                Ok((1.0 - sf).max(0.0))
            } else {
                beta_cdf(p1 - delta, a0, b0)
            }
        })
    }
}
