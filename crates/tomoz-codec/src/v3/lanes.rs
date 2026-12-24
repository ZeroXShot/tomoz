//! Arithmetic on eight floating-point numbers at a time.
//!
//! Only additions, multiplications, divisions and operations on the bits of
//! the numbers, whose results IEEE 754 defines exactly: they are the same on
//! every machine. Compilers turn these loops into vector instructions.

use std::array::from_fn;
use std::ops::{Add, Div, Mul, Sub};

/// Numbers in an [`F`].
pub(super) const LANE: usize = 8;

/// Eight numbers.
#[derive(Clone, Copy, Debug)]
pub(super) struct F(pub [f32; LANE]);

macro_rules! operator {
    ($($name:ident $method:ident $op:tt)*) => {$(
        impl $name for F {
            type Output = Self;

            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                Self(from_fn(|i| self.0[i] $op other.0[i]))
            }
        }
    )*};
}

operator!(Add add + Sub sub - Mul mul * Div div /);

/// Adding it leaves the nearest integer in the lowest bits of the sum.
const ROUND: f32 = 12_582_912.0;

impl F {
    #[inline(always)]
    pub(super) const fn splat(v: f32) -> Self {
        Self([v; LANE])
    }

    #[inline(always)]
    pub(super) fn from_fn(f: impl FnMut(usize) -> f32) -> Self {
        Self(from_fn(f))
    }

    #[inline(always)]
    pub(super) fn max(self, other: Self) -> Self {
        Self(from_fn(|i| if self.0[i] > other.0[i] { self.0[i] } else { other.0[i] }))
    }

    #[inline(always)]
    pub(super) fn clamp(self, low: f32, high: f32) -> Self {
        let above = self.max(Self::splat(low));
        Self(from_fn(|i| if above.0[i] < high { above.0[i] } else { high }))
    }

    /// `e^x`, with `x` limited to 87 in magnitude; the relative error is below
    /// 1e-5.
    #[inline(always)]
    pub(super) fn exp(self) -> Self {
        let x = self.clamp(-87.0, 87.0);
        let shifted = x * Self::splat(std::f32::consts::LOG2_E) + Self::splat(ROUND);
        let r = x - (shifted - Self::splat(ROUND)) * Self::splat(std::f32::consts::LN_2);
        let term = |c: f32| Self::splat(c);
        let p = term(1.0 / 24.0) + r * term(1.0 / 120.0);
        let p = term(1.0) + r * (term(1.0) + r * (term(0.5) + r * (term(1.0 / 6.0) + r * p)));
        // The integer goes to the exponent.
        let power = Self(shifted.0.map(|s| f32::from_bits((s.to_bits() << 23).wrapping_add(0x3F80_0000))));
        p * power
    }

    /// Binary logarithm of positive numbers, with an error below 1e-5.
    #[inline(always)]
    pub(super) fn log2(self) -> Self {
        let exponent = Self(self.0.map(|v| (v.to_bits() >> 23) as i32 as f32 - 126.5));
        let mantissa = Self(self.0.map(|v| f32::from_bits((v.to_bits() & 0x007F_FFFF) | 0x3F80_0000)));
        let root = Self::splat(std::f32::consts::SQRT_2);
        let s = (mantissa - root) / (mantissa + root);
        let square = s * s;
        let series = Self::splat(1.0) + square * (Self::splat(1.0 / 3.0) + square * Self::splat(0.2));
        exponent + Self::splat(2.0 * std::f32::consts::LOG2_E) * s * series
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functions_are_accurate() {
        for i in -8700..=8700 {
            let x = i as f32 / 100.0;
            let (got, exact) = (F::splat(x).exp().0[3], f64::from(x).exp());
            assert!((f64::from(got) / exact - 1.0).abs() < 1e-5, "e^{x}: {got}, not {exact}");
            let y = exact as f32;
            let (got, exact) = (F::splat(y).log2().0[5], f64::from(y).log2());
            assert!((f64::from(got) - exact).abs() < 1.5e-5, "log2({y}): {got}, not {exact}");
        }
        assert_eq!(F::splat(100.0).exp().0.map(f32::to_bits), F::splat(87.0).exp().0.map(f32::to_bits));
    }
}
