//! Integers that are computed together.
//!
//! A decoder advances in four strips of columns at once. What it computes for
//! each is written once, for any type that implements [`Lanes`]: [`Four`]
//! uses the vector registers of the processor and [`One`] takes the columns
//! that are left over. Arithmetic wraps around.
#![allow(unsafe_code)]

use core::array::from_fn;
use core::fmt::Debug;
use core::ops::{Add, BitAnd, BitOr, BitXor, Mul, Sub};

use crate::OUTPUTS;

/// `N` signed 32-bit integers. Comparisons give masks: -1 where they hold and
/// 0 elsewhere.
pub trait Lanes<const N: usize>:
    Copy
    + Debug
    + From<[i32; N]>
    + Into<[i32; N]>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
{
    /// The same value in every lane.
    #[must_use]
    fn splat(value: i32) -> Self;

    /// Lane by lane, the values at the same position of `rows`.
    #[must_use]
    fn columns(rows: [&[i16; OUTPUTS]; N]) -> [Self; OUTPUTS];

    /// Lane by lane, the values at the same position of `pairs`.
    #[must_use]
    fn unzip(pairs: [&[i32; 2]; N]) -> [Self; 2];

    /// `self * 2^BITS`.
    #[must_use]
    fn shl<const BITS: i32>(self) -> Self;

    /// `self / 2^BITS`, rounded down.
    #[must_use]
    fn shr<const BITS: i32>(self) -> Self;

    /// The bits of `self` as an unsigned number, divided by `2^BITS`.
    #[must_use]
    fn shr_unsigned<const BITS: i32>(self) -> Self;

    /// [`log2_8`](crate::log2_8) of positive numbers below 2^24, for which the
    /// conversion to floating point is exact: its exponent and the first bits
    /// of its fraction are the logarithm.
    #[must_use]
    fn log2_8(self) -> Self;

    /// Absolute value.
    #[must_use]
    fn abs(self) -> Self;

    /// The lesser of both.
    #[must_use]
    fn min(self, other: Self) -> Self;

    /// The greater of both.
    #[must_use]
    fn max(self, other: Self) -> Self;

    /// Mask of the lanes that are equal.
    #[must_use]
    fn equals(self, other: Self) -> Self;

    /// Mask of the lanes that are less than in `other`.
    #[must_use]
    fn less(self, other: Self) -> Self;

    /// Mask of the lanes that have some bit in common with `bits`.
    #[must_use]
    fn has(self, bits: Self) -> Self;

    /// `yes` where the mask `self` is set and `no` elsewhere.
    #[must_use]
    fn select(self, yes: Self, no: Self) -> Self;

    /// Whether any lane of the mask `self` is set.
    #[must_use]
    fn any(self) -> bool;

    /// `self` where `mask` is not set and zero elsewhere.
    #[inline(always)]
    #[must_use]
    fn unless(self, mask: Self) -> Self {
        mask.select(Self::splat(0), self)
    }

    /// `self` limited to `least..=most`.
    #[inline(always)]
    #[must_use]
    fn clamp(self, least: Self, most: Self) -> Self {
        self.max(least).min(most)
    }
}

/// `bits >> 20` of the floating-point number 1.0: eight times the bias of the
/// exponent.
const LOG2_8_OF_ZERO: i32 = 127 << 3;

/// A single integer.
pub type One = Array<1>;

/// Four integers in a vector register.
#[cfg(target_arch = "aarch64")]
pub type Four = neon::Vector;
/// Four integers in a vector.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub type Four = wasm::Vector;
/// Four integers, which compilers are good at putting in a vector register.
#[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
pub type Four = Array<4>;

/// Integers one by one.
#[derive(Clone, Copy, Debug)]
pub struct Array<const N: usize>([i32; N]);

impl<const N: usize> From<[i32; N]> for Array<N> {
    #[inline(always)]
    fn from(values: [i32; N]) -> Self {
        Self(values)
    }
}

impl<const N: usize> From<Array<N>> for [i32; N] {
    #[inline(always)]
    fn from(values: Array<N>) -> Self {
        values.0
    }
}

impl<const N: usize> Array<N> {
    #[inline(always)]
    fn map(self, f: impl Fn(i32) -> i32) -> Self {
        Self(from_fn(|i| f(self.0[i])))
    }

    #[inline(always)]
    fn zip(self, other: Self, f: impl Fn(i32, i32) -> i32) -> Self {
        Self(from_fn(|i| f(self.0[i], other.0[i])))
    }
}

/// Implements an operator of a type of lanes.
macro_rules! operator {
    ([$($generics:tt)*] $type:ty, $trait:ident::$name:ident, |$a:ident, $b:ident| $body:expr) => {
        impl<$($generics)*> $trait for $type {
            type Output = Self;
            #[inline(always)]
            fn $name(self, other: Self) -> Self {
                let ($a, $b) = (self, other);
                $body
            }
        }
    };
}

operator!([const N: usize] Array<N>, Add::add, |a, b| a.zip(b, i32::wrapping_add));
operator!([const N: usize] Array<N>, Sub::sub, |a, b| a.zip(b, i32::wrapping_sub));
operator!([const N: usize] Array<N>, Mul::mul, |a, b| a.zip(b, i32::wrapping_mul));
operator!([const N: usize] Array<N>, BitAnd::bitand, |a, b| a.zip(b, |a, b| a & b));
operator!([const N: usize] Array<N>, BitOr::bitor, |a, b| a.zip(b, |a, b| a | b));
operator!([const N: usize] Array<N>, BitXor::bitxor, |a, b| a.zip(b, |a, b| a ^ b));

impl<const N: usize> Lanes<N> for Array<N> {
    #[inline(always)]
    fn splat(value: i32) -> Self {
        Self([value; N])
    }

    #[inline(always)]
    fn columns(rows: [&[i16; OUTPUTS]; N]) -> [Self; OUTPUTS] {
        from_fn(|k| Self(from_fn(|i| i32::from(rows[i][k]))))
    }

    #[inline(always)]
    fn unzip(pairs: [&[i32; 2]; N]) -> [Self; 2] {
        from_fn(|k| Self(from_fn(|i| pairs[i][k])))
    }

    #[inline(always)]
    fn shl<const BITS: i32>(self) -> Self {
        self.map(|a| a << BITS)
    }

    #[inline(always)]
    fn shr<const BITS: i32>(self) -> Self {
        self.map(|a| a >> BITS)
    }

    #[inline(always)]
    fn shr_unsigned<const BITS: i32>(self) -> Self {
        self.map(|a| (a as u32 >> BITS) as i32)
    }

    #[inline(always)]
    fn log2_8(self) -> Self {
        self.map(|a| (((a as f32).to_bits() >> 20) as i32) - LOG2_8_OF_ZERO)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.map(i32::wrapping_abs)
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        self.zip(other, Ord::min)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.zip(other, Ord::max)
    }

    #[inline(always)]
    fn equals(self, other: Self) -> Self {
        self.zip(other, |a, b| -i32::from(a == b))
    }

    #[inline(always)]
    fn less(self, other: Self) -> Self {
        self.zip(other, |a, b| -i32::from(a < b))
    }

    #[inline(always)]
    fn has(self, bits: Self) -> Self {
        self.zip(bits, |a, bits| -i32::from(a & bits != 0))
    }

    #[inline(always)]
    fn select(self, yes: Self, no: Self) -> Self {
        Self(from_fn(|i| if self.0[i] == 0 { no.0[i] } else { yes.0[i] }))
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0.iter().fold(0, |any, a| any | a) != 0
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use core::ops::{Add, BitAnd, BitOr, BitXor, Mul, Sub};

    use super::{LOG2_8_OF_ZERO, Lanes};
    use crate::OUTPUTS;

    /// Four integers in an Advanced SIMD register.
    #[derive(Clone, Copy, Debug)]
    #[repr(transparent)]
    pub struct Vector(int32x4_t);

    // SAFETY (of every block of this module that only uses intrinsics on
    // registers): Advanced SIMD is part of the AArch64 baseline.
    macro_rules! simd {
        ($body:expr) => {
            Vector(unsafe { $body })
        };
    }

    impl From<[i32; 4]> for Vector {
        /// Goes through general registers: a load would have to wait for the
        /// four stores of values that have just been computed.
        #[inline(always)]
        fn from(values: [i32; 4]) -> Self {
            let pair = |a: i32, b: i32| u64::from(a as u32) | (u64::from(b as u32) << 32);
            let (low, high) = (pair(values[0], values[1]), pair(values[2], values[3]));
            simd!(vreinterpretq_s32_u64(vcombine_u64(vcreate_u64(low), vcreate_u64(high))))
        }
    }

    impl From<Vector> for [i32; 4] {
        #[inline(always)]
        fn from(values: Vector) -> Self {
            let mut out = [0; 4];
            // SAFETY: `out` has room for the four lanes.
            unsafe { vst1q_s32(out.as_mut_ptr(), values.0) };
            out
        }
    }

    operator!([] Vector, Add::add, |a, b| simd!(vaddq_s32(a.0, b.0)));
    operator!([] Vector, Sub::sub, |a, b| simd!(vsubq_s32(a.0, b.0)));
    operator!([] Vector, Mul::mul, |a, b| simd!(vmulq_s32(a.0, b.0)));
    operator!([] Vector, BitAnd::bitand, |a, b| simd!(vandq_s32(a.0, b.0)));
    operator!([] Vector, BitOr::bitor, |a, b| simd!(vorrq_s32(a.0, b.0)));
    operator!([] Vector, BitXor::bitxor, |a, b| simd!(veorq_s32(a.0, b.0)));

    impl Lanes<4> for Vector {
        #[inline(always)]
        fn splat(value: i32) -> Self {
            simd!(vdupq_n_s32(value))
        }

        #[inline(always)]
        fn columns(rows: [&[i16; OUTPUTS]; 4]) -> [Self; OUTPUTS] {
            // SAFETY: every row has the eight values that are read.
            unsafe {
                let r = rows.map(|row| vld1q_s16(row.as_ptr()));
                let (a, b) = (vzip1q_s16(r[0], r[2]), vzip1q_s16(r[1], r[3]));
                let (c01, c23) = (vzip1q_s16(a, b), vzip2q_s16(a, b));
                let (a, b) = (vzip2q_s16(r[0], r[2]), vzip2q_s16(r[1], r[3]));
                let (c45, c67) = (vzip1q_s16(a, b), vzip2q_s16(a, b));
                let low = |c| Self(vmovl_s16(vget_low_s16(c)));
                let high = |c| Self(vmovl_high_s16(c));
                [low(c01), high(c01), low(c23), high(c23), low(c45), high(c45), low(c67), high(c67)]
            }
        }

        #[inline(always)]
        fn unzip(pairs: [&[i32; 2]; 4]) -> [Self; 2] {
            // SAFETY: every pair has the two values that are read.
            unsafe {
                let p = pairs.map(|pair| vld1_s32(pair.as_ptr()));
                let (a, b) = (vcombine_s32(p[0], p[1]), vcombine_s32(p[2], p[3]));
                [Self(vuzp1q_s32(a, b)), Self(vuzp2q_s32(a, b))]
            }
        }

        #[inline(always)]
        fn shl<const BITS: i32>(self) -> Self {
            simd!(vshlq_n_s32::<BITS>(self.0))
        }

        #[inline(always)]
        fn shr<const BITS: i32>(self) -> Self {
            simd!(vshrq_n_s32::<BITS>(self.0))
        }

        #[inline(always)]
        fn shr_unsigned<const BITS: i32>(self) -> Self {
            simd!(vreinterpretq_s32_u32(vshrq_n_u32::<BITS>(vreinterpretq_u32_s32(self.0))))
        }

        #[inline(always)]
        fn log2_8(self) -> Self {
            let bits = simd!(vreinterpretq_s32_f32(vcvtq_f32_s32(self.0)));
            bits.shr_unsigned::<20>() - Self::splat(LOG2_8_OF_ZERO)
        }

        #[inline(always)]
        fn abs(self) -> Self {
            simd!(vabsq_s32(self.0))
        }

        #[inline(always)]
        fn min(self, other: Self) -> Self {
            simd!(vminq_s32(self.0, other.0))
        }

        #[inline(always)]
        fn max(self, other: Self) -> Self {
            simd!(vmaxq_s32(self.0, other.0))
        }

        #[inline(always)]
        fn equals(self, other: Self) -> Self {
            simd!(vreinterpretq_s32_u32(vceqq_s32(self.0, other.0)))
        }

        #[inline(always)]
        fn less(self, other: Self) -> Self {
            simd!(vreinterpretq_s32_u32(vcltq_s32(self.0, other.0)))
        }

        #[inline(always)]
        fn has(self, bits: Self) -> Self {
            simd!(vreinterpretq_s32_u32(vtstq_s32(self.0, bits.0)))
        }

        #[inline(always)]
        fn select(self, yes: Self, no: Self) -> Self {
            simd!(vbslq_s32(vreinterpretq_u32_s32(self.0), yes.0, no.0))
        }

        #[inline(always)]
        fn any(self) -> bool {
            // SAFETY: Advanced SIMD is part of the AArch64 baseline.
            unsafe { vmaxvq_u32(vreinterpretq_u32_s32(self.0)) != 0 }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use core::arch::wasm32::*;
    use core::ops::{Add, BitAnd, BitOr, BitXor, Mul, Sub};

    use super::{LOG2_8_OF_ZERO, Lanes};
    use crate::OUTPUTS;

    /// Four integers in a vector.
    #[derive(Clone, Copy, Debug)]
    #[repr(transparent)]
    pub struct Vector(v128);

    impl From<[i32; 4]> for Vector {
        #[inline(always)]
        fn from([a, b, c, d]: [i32; 4]) -> Self {
            Self(i32x4(a, b, c, d))
        }
    }

    impl From<Vector> for [i32; 4] {
        #[inline(always)]
        fn from(values: Vector) -> Self {
            let mut out = [0; 4];
            // SAFETY: `out` has room for the four lanes.
            unsafe { v128_store(out.as_mut_ptr().cast(), values.0) };
            out
        }
    }

    operator!([] Vector, Add::add, |a, b| Self(i32x4_add(a.0, b.0)));
    operator!([] Vector, Sub::sub, |a, b| Self(i32x4_sub(a.0, b.0)));
    operator!([] Vector, Mul::mul, |a, b| Self(i32x4_mul(a.0, b.0)));
    operator!([] Vector, BitAnd::bitand, |a, b| Self(v128_and(a.0, b.0)));
    operator!([] Vector, BitOr::bitor, |a, b| Self(v128_or(a.0, b.0)));
    operator!([] Vector, BitXor::bitxor, |a, b| Self(v128_xor(a.0, b.0)));

    impl Lanes<4> for Vector {
        #[inline(always)]
        fn splat(value: i32) -> Self {
            Self(i32x4_splat(value))
        }

        #[inline(always)]
        fn columns(rows: [&[i16; OUTPUTS]; 4]) -> [Self; OUTPUTS] {
            // SAFETY: every row has the eight values that are read.
            let r = rows.map(|row| unsafe { v128_load(row.as_ptr().cast()) });
            let low = |a, b| i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b);
            let high = |a, b| i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b);
            let (a, b) = (low(r[0], r[2]), low(r[1], r[3]));
            let (c01, c23) = (low(a, b), high(a, b));
            let (a, b) = (high(r[0], r[2]), high(r[1], r[3]));
            let (c45, c67) = (low(a, b), high(a, b));
            let first = |c| Self(i32x4_extend_low_i16x8(c));
            let second = |c| Self(i32x4_extend_high_i16x8(c));
            [first(c01), second(c01), first(c23), second(c23), first(c45), second(c45), first(c67), second(c67)]
        }

        #[inline(always)]
        fn unzip(pairs: [&[i32; 2]; 4]) -> [Self; 2] {
            let [a, b, c, d] = pairs.map(|pair| pair.as_ptr().cast::<u64>());
            // SAFETY: every pair has the 64 bits that are read.
            let (a, b) = unsafe {
                (v128_load64_lane::<1>(v128_load64_zero(a), b), v128_load64_lane::<1>(v128_load64_zero(c), d))
            };
            [Self(i32x4_shuffle::<0, 2, 4, 6>(a, b)), Self(i32x4_shuffle::<1, 3, 5, 7>(a, b))]
        }

        #[inline(always)]
        fn shl<const BITS: i32>(self) -> Self {
            Self(i32x4_shl(self.0, BITS as u32))
        }

        #[inline(always)]
        fn shr<const BITS: i32>(self) -> Self {
            Self(i32x4_shr(self.0, BITS as u32))
        }

        #[inline(always)]
        fn shr_unsigned<const BITS: i32>(self) -> Self {
            Self(u32x4_shr(self.0, BITS as u32))
        }

        #[inline(always)]
        fn log2_8(self) -> Self {
            Self(u32x4_shr(f32x4_convert_i32x4(self.0), 20)) - Self::splat(LOG2_8_OF_ZERO)
        }

        #[inline(always)]
        fn abs(self) -> Self {
            Self(i32x4_abs(self.0))
        }

        #[inline(always)]
        fn min(self, other: Self) -> Self {
            Self(i32x4_min(self.0, other.0))
        }

        #[inline(always)]
        fn max(self, other: Self) -> Self {
            Self(i32x4_max(self.0, other.0))
        }

        #[inline(always)]
        fn equals(self, other: Self) -> Self {
            Self(i32x4_eq(self.0, other.0))
        }

        #[inline(always)]
        fn less(self, other: Self) -> Self {
            Self(i32x4_lt(self.0, other.0))
        }

        #[inline(always)]
        fn has(self, bits: Self) -> Self {
            Self(i32x4_ne((self & bits).0, i32x4_splat(0)))
        }

        #[inline(always)]
        fn select(self, yes: Self, no: Self) -> Self {
            Self(v128_bitselect(yes.0, no.0, self.0))
        }

        #[inline(always)]
        fn any(self) -> bool {
            v128_any_true(self.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every operation, on values in every range.
    fn results<const N: usize, T: Lanes<N>>(a: [i32; N], b: [i32; N], c: [i32; N]) -> Vec<[i32; N]> {
        let (a, b, c) = (T::from(a), T::from(b), T::from(c));
        let mut out = vec![a, T::splat(7), a + b, a - b, a * b, a & b, a | b, a ^ b, a.shl::<9>(), a.shl::<0>()];
        out.extend([a.shr::<9>(), a.shr::<31>(), a.shr_unsigned::<16>(), a.shr_unsigned::<28>()]);
        out.extend([(a & T::splat((1 << 24) - 1) | T::splat(1)).log2_8(), a.abs(), a.has(b), a.has(T::splat(1))]);
        out.extend([a.min(b), a.max(b), a.equals(b), a.equals(a), a.less(b), b.less(a), a.less(a)]);
        out.extend([a.less(b).select(b, c), a.unless(b.less(c)), a.clamp(T::splat(-9), T::splat(3000))]);
        out.extend([a, a.less(b), a.equals(b)].map(|m| T::splat(i32::from(m.any()))));
        out.into_iter().map(Into::into).collect()
    }

    #[test]
    fn logarithms_are_exact() {
        for x in (1..1 << 24).step_by(4) {
            let four = Four::from([x, x + 1, x + 2, x + 3]).log2_8();
            let expected = [x, x + 1, x + 2, x + 3].map(|x| crate::log2_8(x as u32));
            assert_eq!(<[i32; 4]>::from(four)[..3], expected[..3], "{x}");
            assert!(x + 3 == 1 << 24 || <[i32; 4]>::from(four)[3] == expected[3], "{x}");
        }
        assert_eq!(<[i32; 1]>::from(One::from([777_777]).log2_8()), [crate::log2_8(777_777)]);
    }

    #[test]
    fn lanes_are_independent() {
        let mut state = 11u64;
        let mut random = move || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as i32 >> ((state >> 20) & 31)
        };
        for round in 0..20_000 {
            let mut lanes = || -> [i32; 4] { from_fn(|_| random()) };
            let (a, mut b, c) = (lanes(), lanes(), lanes());
            if round % 3 == 0 {
                b[round % 4] = a[round % 4];
            }
            let four = results::<4, Four>(a, b, c);
            assert_eq!(four, results::<4, Array<4>>(a, b, c), "{a:?} {b:?} {c:?}");
            for i in 0..4 {
                let one = results::<1, One>([a[i]], [b[i]], [c[i]]);
                // The last three ask about all lanes.
                let n = one.len() - 3;
                assert!(one[..n].iter().zip(&four).all(|(one, four)| one[0] == four[i]), "{a:?} {b:?} {c:?}");
            }
            let rows: [[i16; OUTPUTS]; 4] = from_fn(|_| from_fn(|_| random() as i16));
            let columns = Four::columns(rows.each_ref());
            for (k, column) in columns.into_iter().enumerate() {
                assert_eq!(<[i32; 4]>::from(column), rows.map(|row| i32::from(row[k])));
            }
            let pairs = [[a[0], b[0]], [a[1], b[1]], [a[2], b[2]], [a[3], b[3]]];
            assert_eq!(Four::unzip(pairs.each_ref()).map(<[i32; 4]>::from), [a, b]);
        }
        let set = |i: usize| -> [i32; 4] { from_fn(|k| -i32::from(k == i)) };
        assert!((0..4).all(|i| Four::from(set(i)).any()) && !Four::from(set(4)).any());
    }
}
