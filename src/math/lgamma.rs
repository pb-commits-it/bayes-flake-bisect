//! Closed-form Lanczos log-gamma and log-beta functions in IEEE-754 `f64`.

use std::f64::consts::PI;

const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Computes $\ln \Gamma(z)$ for $z > 0$ using the 9-term Lanczos approximation ($g = 7$).
///
/// Relative accuracy is better than $10^{-13}$ across $(0, \infty)$ with no overflow
/// for large counts ($z > 10^6$).
#[inline]
pub fn ln_gamma(z: f64) -> f64 {
    if !z.is_finite() || z <= 0.0 {
        return f64::NAN;
    }
    if z < 0.5 {
        // Reflection formula: Gamma(z) * Gamma(1 - z) = pi / sin(pi * z)
        let sin_term = (PI * z).sin().abs();
        return PI.ln() - sin_term.ln() - ln_gamma(1.0 - z);
    }
    let z_minus_1 = z - 1.0;
    let mut x = LANCZOS_COEFFS[0];
    for (i, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        x += coeff / (z_minus_1 + i as f64);
    }
    let t = z_minus_1 + LANCZOS_G + 0.5;
    0.5 * (2.0 * PI).ln() + (z_minus_1 + 0.5) * t.ln() - t + x.ln()
}

/// Computes $\ln B(a, b) = \ln \Gamma(a) + \ln \Gamma(b) - \ln \Gamma(a + b)$ for $a > 0, b > 0$.
#[inline]
pub fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_identities() {
        assert!((ln_gamma(1.0) - 0.0).abs() < 1e-14);
        assert!((ln_gamma(2.0) - 0.0).abs() < 1e-14);
        assert!((ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-13);
        assert!((ln_beta(1.0, 1.0) - 0.0).abs() < 1e-14);
        assert!((ln_beta(2.0, 3.0) - (1.0 / 12.0_f64).ln()).abs() < 1e-13);
        assert!(ln_gamma(0.0).is_nan());
        assert!(ln_gamma(-1.0).is_nan());
    }
}
