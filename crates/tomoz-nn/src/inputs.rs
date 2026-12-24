//! Network inputs from what surrounds a sample.
//!
//! An input is a difference `d` relative to the activity `a` around the
//! sample. It is computed with 16-bit integers only:
//!
//! ```text
//! m     = (saturate16(d << exponent) * mantissa + 2^14) >> 15
//! input = (saturate8(m) + saturate8(m >> 4) + 1) >> 1
//! ```
//!
//! where `mantissa * 2^exponent` is about `2^20 / a`, so that `m` is about
//! `32 * d / a`: inputs are fine up to four times the activity and coarse up
//! to 64 times.
//!
//! Every vector instruction set has rounding products and averages; the
//! saturating shift is an instruction of NEON only, and a product after
//! limiting `d` elsewhere.
#![allow(unsafe_code)]

use core::ops::Range;

use crate::Kernel;

/// Inputs per sample.
pub const INPUTS: usize = 32;

/// Samples computed together.
const STRIP: usize = 16;

/// The logarithm that activities are measured with: `8 * log2(x)`, linear
/// between powers of two, for `x >= 1`.
#[inline(always)]
#[must_use]
pub const fn log2_8(x: u32) -> i32 {
    let zeros = x.leading_zeros();
    // The leading one adds 8 to the three bits after it.
    240 - 8 * zeros as i32 + ((x << zeros) >> 28) as i32
}

/// Everything the inputs of a sample need to know about its activity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Scale(u32);

/// Scales of the usual activities.
const TABLE: [Scale; 2048] = {
    let mut table = [Scale(0); 2048];
    let mut i = 4;
    while i < 2048 {
        table[i] = Scale::compute(i as u32);
        i += 1;
    }
    table
};

impl Scale {
    const fn compute(activity4: u32) -> Self {
        let inverse = (1 << 22) / activity4;
        let bits = 32 - inverse.leading_zeros();
        let exponent = bits.saturating_sub(14);
        Self((inverse >> exponent) | (exponent << 16) | ((log2_8(activity4) as u32) << 24))
    }

    /// Of an activity in units of 1/4, at least 4 and less than 2^22.
    #[inline(always)]
    #[must_use]
    pub fn new(activity4: i32) -> Self {
        debug_assert!((4..1 << 22).contains(&activity4));
        match TABLE.get(activity4 as usize) {
            Some(&scale) => scale,
            None => Self::compute(activity4 as u32),
        }
    }

    /// 14 bits.
    #[inline(always)]
    #[must_use]
    pub const fn mantissa(self) -> i16 {
        self.0 as i16
    }

    /// At most 7.
    #[inline(always)]
    #[must_use]
    pub const fn exponent(self) -> u32 {
        (self.0 >> 16) & 0xFF
    }

    /// [`log2_8`] of the activity.
    #[inline(always)]
    #[must_use]
    pub const fn log2_8(self) -> i32 {
        (self.0 >> 24) as i32
    }
}

/// What the inputs of a row of samples are computed from, with one entry per
/// column: the first inputs are neighbouring samples relative to a reference,
/// the next one is the activity (its logarithm minus 16) and the last ones
/// are differences as they are.
#[derive(Clone, Copy, Debug)]
pub struct InputRows<'a> {
    /// Neighbouring samples, one row per input.
    pub values: &'a [&'a [u16]],
    /// Differences, one row per input.
    pub differences: &'a [&'a [i16]],
    /// The value that every neighbouring sample is compared with.
    pub reference: &'a [u16],
    /// From the activities.
    pub scales: &'a [Scale],
}

impl InputRows<'_> {
    /// Whether the rows give [`INPUTS`] inputs and reach column `end`.
    fn reach(&self, end: usize) -> bool {
        self.values.len() + 1 + self.differences.len() == INPUTS
            && self.reference.len() >= end
            && self.scales.len() >= end
            && self.values.iter().all(|row| row.len() >= end)
            && self.differences.iter().all(|row| row.len() >= end)
    }
}

/// Computes the inputs of the samples in `columns`: `out` receives a row of
/// [`INPUTS`] for each.
///
/// # Panics
///
/// Panics if `rows` do not give [`INPUTS`] inputs or some buffer is too short.
pub fn inputs_into(kernel: Kernel, rows: &InputRows<'_>, columns: Range<usize>, out: &mut [i8]) {
    assert!(rows.reach(columns.end), "rows too short or not {INPUTS}");
    let out = &mut out[..columns.len() * INPUTS];
    if columns.len() < STRIP {
        let (out, _) = out.as_chunks_mut::<INPUTS>();
        out.iter_mut().zip(columns).for_each(|(out, x)| *out = single(rows, x));
        return;
    }
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: Advanced SIMD is part of the AArch64 baseline; the rows
        // reach the last column and `out` has a row for each.
        Kernel::Neon | Kernel::NeonDot => unsafe { neon::inputs_into(rows, columns, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the kernel is only selected when the CPU supports AVX2.
        Kernel::Avx2 => unsafe { avx2::inputs_into(rows, columns, out) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: the rows reach the last column and `out` has a row for each.
        Kernel::Wasm128 | Kernel::Wasm128Mul8 => unsafe { wasm::inputs_into(rows, columns, out) },
        _ => portable(rows, columns, out),
    }
}

/// Starts of the strips that cover `columns`, at least as many as a strip has.
/// The last strip overlaps the one before it instead of leaving a tail.
#[inline(always)]
fn strips(columns: Range<usize>) -> impl Iterator<Item = usize> {
    let last = columns.end - STRIP;
    (columns.start..columns.end).step_by(STRIP).map(move |x| x.min(last))
}

/// The inputs of a single sample.
fn single(rows: &InputRows<'_>, x: usize) -> [i8; INPUTS] {
    let scale = rows.scales[x];
    let reference = i32::from(rows.reference[x]);
    let mut d = [0i32; INPUTS];
    let (values, rest) = d.split_at_mut(rows.values.len());
    values.iter_mut().zip(rows.values).for_each(|(d, row)| *d = i32::from(row[x]) - reference);
    rest[1..].iter_mut().zip(rows.differences).for_each(|(d, row)| *d = i32::from(row[x]));
    let (mantissa, exponent) = (i32::from(scale.mantissa()), scale.exponent());
    let mut out = d.map(|d| {
        let saturated = |v: i32| v.clamp(i16::MIN.into(), i16::MAX.into());
        let m = (saturated(saturated(d) << exponent) * mantissa + (1 << 14)) >> 15;
        ((m.clamp(-128, 127) + (m >> 4).clamp(-128, 127) + 1) >> 1) as i8
    });
    out[rows.values.len()] = (scale.log2_8() - 16) as i8;
    out
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;
    use core::ops::Range;

    use super::{INPUTS, InputRows, STRIP, strips};

    /// Scales of a strip.
    struct Scales {
        mantissa: __m256i,
        /// `2^exponent`.
        power: __m256i,
        /// Largest differences that the power does not take out of 16 bits.
        /// Beyond them inputs saturate anyway.
        most: __m256i,
        activity: [i8; STRIP],
    }

    impl Scales {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn new(scales: &[super::Scale; STRIP]) -> Self {
            // SAFETY: a scale is a `u32`; there are 16.
            let words = unsafe {
                let src = scales.as_ptr().cast::<__m256i>();
                [_mm256_loadu_si256(src), _mm256_loadu_si256(src.add(1))]
            };
            // Packing works within halves of the vectors.
            let ordered = |v| _mm256_permute4x64_epi64::<0xD8>(v);
            let low = words.map(|w| _mm256_and_si256(w, _mm256_set1_epi32(0xFFFF)));
            let high = words.map(|w| _mm256_srli_epi32::<16>(w));
            // The logarithm of the activity above the exponent.
            let high = ordered(_mm256_packus_epi32(high[0], high[1]));
            // By exponent, 2^exponent in the lower bytes and 0x7F >> exponent
            // in the upper ones; indices with the top bit give zeros.
            let powers =
                _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0));
            let halves =
                _mm256_broadcastsi128_si256(_mm_setr_epi8(127, 63, 31, 15, 7, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0));
            let none = _mm256_set1_epi16(0xFF00_u16 as i16);
            let low_byte = _mm256_set1_epi16(0x00FF);
            let upper = _mm256_shuffle_epi8(halves, _mm256_or_si256(_mm256_slli_epi16::<8>(high), low_byte));
            let log = _mm256_srli_epi16::<8>(high);
            let log = _mm_packus_epi16(_mm256_castsi256_si128(log), _mm256_extracti128_si256::<1>(log));
            let mut activity = [0; STRIP];
            // SAFETY: `activity` has 16 bytes.
            unsafe { _mm_storeu_si128(activity.as_mut_ptr().cast(), _mm_sub_epi8(log, _mm_set1_epi8(16))) };
            Self {
                mantissa: ordered(_mm256_packus_epi32(low[0], low[1])),
                power: _mm256_shuffle_epi8(powers, _mm256_or_si256(high, none)),
                most: _mm256_or_si256(upper, low_byte),
                activity,
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        fn quantize(&self, d: __m256i, out: &mut [i8; STRIP]) {
            let least = _mm256_sub_epi16(_mm256_setzero_si256(), self.most);
            let d = _mm256_max_epi16(_mm256_min_epi16(d, self.most), least);
            let m = _mm256_mulhrs_epi16(_mm256_mullo_epi16(d, self.power), self.mantissa);
            // Averages are of unsigned bytes. The fine parts go to the first
            // half and the coarse ones to the second.
            let sign = _mm256_set1_epi8(-128);
            let both = _mm256_xor_si256(_mm256_packs_epi16(m, _mm256_srai_epi16::<4>(m)), sign);
            let both = _mm256_permute4x64_epi64::<0xD8>(both);
            let average = _mm_avg_epu8(_mm256_castsi256_si128(both), _mm256_extracti128_si256::<1>(both));
            // SAFETY: `out` has 16 bytes.
            unsafe {
                _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_xor_si128(average, _mm256_castsi256_si128(sign)));
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load<T: Copy>(row: &[T], x: usize) -> __m256i {
        const { assert!(size_of::<T>() == 2) };
        let strip: &[T; STRIP] = row[x..].first_chunk().expect("whole strip");
        // SAFETY: `strip` has 32 bytes.
        unsafe { _mm256_loadu_si256(strip.as_ptr().cast()) }
    }

    /// See [`super::inputs_into`]; `columns` must be at least a strip.
    #[target_feature(enable = "avx2")]
    pub(super) fn inputs_into(rows: &InputRows<'_>, columns: Range<usize>, out: &mut [i8]) {
        let first = columns.start;
        let top = _mm256_set1_epi16(i16::MIN);
        for x in strips(columns) {
            let scales = Scales::new(rows.scales[x..].first_chunk().expect("whole strip"));
            // Flipping the top bit makes the samples signed.
            let reference = _mm256_xor_si256(load(rows.reference, x), top);
            let mut inputs = [[0i8; STRIP]; INPUTS];
            let (values, rest) = inputs.split_at_mut(rows.values.len());
            for (dst, row) in values.iter_mut().zip(rows.values) {
                scales.quantize(_mm256_subs_epi16(_mm256_xor_si256(load(row, x), top), reference), dst);
            }
            rest[0] = scales.activity;
            for (dst, row) in rest[1..].iter_mut().zip(rows.differences) {
                scales.quantize(load(row, x), dst);
            }
            let out = &mut out[(x - first) * INPUTS..][..STRIP * INPUTS];
            let (low, high) = inputs.split_first_chunk::<16>().expect("32 inputs");
            crate::transpose_16x16_into(low, out, INPUTS);
            crate::transpose_16x16_into(high.first_chunk().expect("32 inputs"), &mut out[16..], INPUTS);
        }
    }
}

#[inline(always)]
fn portable(rows: &InputRows<'_>, columns: Range<usize>, out: &mut [i8]) {
    let first = columns.start;
    for x in strips(columns) {
        let scales: &[Scale; STRIP] = rows.scales[x..].first_chunk().expect("whole strip");
        let mut mantissa = [0i16; STRIP];
        let mut power = [0i16; STRIP];
        let mut limit = [0i16; STRIP];
        let mut activity = [0i8; STRIP];
        for i in 0..STRIP {
            mantissa[i] = scales[i].mantissa();
            power[i] = 1 << scales[i].exponent();
            limit[i] = i16::MAX >> scales[i].exponent();
            activity[i] = (scales[i].log2_8() - 16) as i8;
        }
        let quantize = |d: &[i16; STRIP], dst: &mut [i8; STRIP]| {
            for i in 0..STRIP {
                // Where the limit applies the input saturates anyway.
                let d = d[i].clamp(-limit[i], limit[i]).wrapping_mul(power[i]);
                let m = ((i32::from(d) * i32::from(mantissa[i]) + (1 << 14)) >> 15) as i16;
                dst[i] = ((m.clamp(-128, 127) + (m >> 4).clamp(-128, 127) + 1) >> 1) as i8;
            }
        };
        // Flipping the top bit makes the samples signed.
        let signed = |v: &u16| (v ^ 0x8000) as i16;
        let reference: &[u16; STRIP] = rows.reference[x..].first_chunk().expect("whole strip");
        let reference = reference.each_ref().map(signed);
        let mut inputs = [[0i8; STRIP]; INPUTS];
        let (values, rest) = inputs.split_at_mut(rows.values.len());
        for (dst, row) in values.iter_mut().zip(rows.values) {
            let v: &[u16; STRIP] = row[x..].first_chunk().expect("whole strip");
            let mut d = [0i16; STRIP];
            for i in 0..STRIP {
                d[i] = signed(&v[i]).saturating_sub(reference[i]);
            }
            quantize(&d, dst);
        }
        rest[0] = activity;
        for (dst, row) in rest[1..].iter_mut().zip(rows.differences) {
            quantize(row[x..].first_chunk().expect("whole strip"), dst);
        }
        let out = &mut out[(x - first) * INPUTS..][..STRIP * INPUTS];
        let (low, high) = inputs.split_first_chunk::<16>().expect("32 inputs");
        crate::transpose_16x16_into(low, out, INPUTS);
        crate::transpose_16x16_into(high.first_chunk().expect("32 inputs"), &mut out[16..], INPUTS);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use core::ops::Range;

    use super::{INPUTS, InputRows, STRIP, strips};
    use crate::transpose::transpose_neon;

    /// A strip of 16-bit values.
    type Wide = [int16x8_t; 2];

    /// # Safety
    ///
    /// `src` must be valid for 16 values.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load(src: *const i16) -> Wide {
        // SAFETY: guaranteed by the caller.
        unsafe { [vld1q_s16(src), vld1q_s16(src.add(8))] }
    }

    /// Scales of a strip.
    struct Scales {
        mantissa: Wide,
        exponent: Wide,
        activity: int8x16_t,
    }

    impl Scales {
        /// # Safety
        ///
        /// `src` must be valid for 16 scales.
        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn load(src: *const super::Scale) -> Self {
            // SAFETY: guaranteed by the caller; a scale is a `u32`.
            let words: [uint16x8_t; 4] =
                core::array::from_fn(|i| unsafe { vreinterpretq_u16_u32(vld1q_u32(src.cast::<u32>().add(4 * i))) });
            let low = [vuzp1q_u16(words[0], words[1]), vuzp1q_u16(words[2], words[3])];
            let high = [vuzp2q_u16(words[0], words[1]), vuzp2q_u16(words[2], words[3])];
            let byte = vdupq_n_u16(0xFF);
            let log = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(high[0]), high[1]);
            Self {
                mantissa: low.map(|v| vreinterpretq_s16_u16(v)),
                exponent: high.map(|v| vreinterpretq_s16_u16(vandq_u16(v, byte))),
                activity: vsubq_s8(vreinterpretq_s8_u8(log), vdupq_n_s8(16)),
            }
        }

        #[inline]
        #[target_feature(enable = "neon")]
        fn quantize(&self, d: Wide) -> int8x16_t {
            let m: Wide = core::array::from_fn(|i| vqrdmulhq_s16(vqshlq_s16(d[i], self.exponent[i]), self.mantissa[i]));
            let fine = vqmovn_high_s16(vqmovn_s16(m[0]), m[1]);
            let coarse = vqshrn_high_n_s16::<4>(vqshrn_n_s16::<4>(m[0]), m[1]);
            vrhaddq_s8(fine, coarse)
        }
    }

    /// # Safety
    ///
    /// `rows` must give 32 inputs and reach `columns.end`, `columns` must be
    /// at least a strip and `out` have 32 bytes for each.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn inputs_into(rows: &InputRows<'_>, columns: Range<usize>, out: &mut [i8]) {
        assert!(rows.reach(columns.end) && columns.len() >= STRIP && out.len() >= columns.len() * INPUTS);
        let first = columns.start;
        let (sign, zero) = (vdupq_n_u16(0x8000), vdupq_n_s8(0));
        for x in strips(columns) {
            // SAFETY: every row holds the strip that starts at `x`, and `out`
            // the 16 rows of 32 bytes from `x - first` on.
            unsafe {
                let signed = |row: &[u16]| {
                    load(row.as_ptr().add(x).cast())
                        .map(|v| vreinterpretq_s16_u16(veorq_u16(vreinterpretq_u16_s16(v), sign)))
                };
                let scales = Scales::load(rows.scales.as_ptr().add(x));
                let reference = signed(rows.reference);
                let mut inputs = [zero; INPUTS];
                let (values, rest) = inputs.split_at_mut(rows.values.len());
                for (dst, row) in values.iter_mut().zip(rows.values) {
                    let v = signed(row);
                    *dst = scales.quantize([vqsubq_s16(v[0], reference[0]), vqsubq_s16(v[1], reference[1])]);
                }
                rest[0] = scales.activity;
                for (dst, row) in rest[1..].iter_mut().zip(rows.differences) {
                    *dst = scales.quantize(load(row.as_ptr().add(x)));
                }
                let dst = out.as_mut_ptr().add((x - first) * INPUTS);
                let (low, high) = inputs.split_first_chunk::<16>().expect("32 inputs");
                transpose_neon(low, dst, INPUTS);
                transpose_neon(high.first_chunk().expect("32 inputs"), dst.add(16), INPUTS);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use core::arch::wasm32::*;
    use core::ops::Range;

    use super::{INPUTS, InputRows, STRIP, strips};
    use crate::transpose::transpose_wasm;

    /// A strip of 16-bit values.
    type Wide = [v128; 2];

    /// # Safety
    ///
    /// `src` must be valid for 16 values.
    #[inline(always)]
    unsafe fn load(src: *const i16) -> Wide {
        // SAFETY: guaranteed by the caller.
        unsafe { [v128_load(src.cast()), v128_load(src.add(8).cast())] }
    }

    /// Scales of a strip.
    struct Scales {
        mantissa: Wide,
        /// `2^exponent`.
        power: Wide,
        /// Largest differences that the power does not take out of 16 bits,
        /// and their opposites. Beyond them inputs saturate anyway.
        most: Wide,
        least: Wide,
        activity: v128,
    }

    impl Scales {
        /// # Safety
        ///
        /// `src` must be valid for 16 scales.
        #[inline(always)]
        unsafe fn load(src: *const super::Scale) -> Self {
            // SAFETY: guaranteed by the caller; a scale is a `u32`.
            let w: [v128; 4] = core::array::from_fn(|i| unsafe { v128_load(src.add(4 * i).cast()) });
            let low = |a, b| i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(a, b);
            let high = |a, b| i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(a, b);
            // The logarithm of the activity above the exponent.
            let high = [high(w[0], w[1]), high(w[2], w[3])];
            // By exponent, 2^exponent in the lower bytes and 0x7F >> exponent
            // in the upper ones; other indices give zeros.
            let powers = u8x16(1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0);
            let halves = u8x16(127, 63, 31, 15, 7, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0);
            let power = high.map(|v| u8x16_swizzle(powers, v128_or(v, u16x8_splat(0xFF00))));
            let most = high.map(|v| {
                let upper = u8x16_swizzle(halves, v128_or(u16x8_shl(v, 8), u16x8_splat(0x00FF)));
                v128_or(upper, u16x8_splat(0x00FF))
            });
            let log = u8x16_narrow_i16x8(u16x8_shr(high[0], 8), u16x8_shr(high[1], 8));
            Self {
                mantissa: [low(w[0], w[1]), low(w[2], w[3])],
                power,
                most,
                least: most.map(|v| i16x8_neg(v)),
                activity: i8x16_sub(log, i8x16_splat(16)),
            }
        }

        #[inline(always)]
        fn quantize(&self, d: Wide) -> v128 {
            let m: Wide = core::array::from_fn(|i| {
                let d = i16x8_max(i16x8_min(d[i], self.most[i]), self.least[i]);
                i16x8_q15mulr_sat(i16x8_mul(d, self.power[i]), self.mantissa[i])
            });
            // Averages are of unsigned bytes.
            let sign = u8x16_splat(0x80);
            let fine = v128_xor(i8x16_narrow_i16x8(m[0], m[1]), sign);
            let coarse = v128_xor(i8x16_narrow_i16x8(i16x8_shr(m[0], 4), i16x8_shr(m[1], 4)), sign);
            v128_xor(u8x16_avgr(fine, coarse), sign)
        }
    }

    /// # Safety
    ///
    /// `rows` must give 32 inputs and reach `columns.end`, `columns` must be
    /// at least a strip and `out` have 32 bytes for each.
    pub(super) unsafe fn inputs_into(rows: &InputRows<'_>, columns: Range<usize>, out: &mut [i8]) {
        assert!(rows.reach(columns.end) && columns.len() >= STRIP && out.len() >= columns.len() * INPUTS);
        let first = columns.start;
        for x in strips(columns) {
            // SAFETY: every row holds the strip that starts at `x`, and `out`
            // the 16 rows of 32 bytes from `x - first` on.
            unsafe {
                let signed = |row: &[u16]| load(row.as_ptr().add(x).cast()).map(|v| v128_xor(v, u16x8_splat(0x8000)));
                let scales = Scales::load(rows.scales.as_ptr().add(x));
                let reference = signed(rows.reference);
                let mut inputs = [i8x16_splat(0); INPUTS];
                let (values, rest) = inputs.split_at_mut(rows.values.len());
                for (dst, row) in values.iter_mut().zip(rows.values) {
                    let v = signed(row);
                    *dst = scales.quantize([i16x8_sub_sat(v[0], reference[0]), i16x8_sub_sat(v[1], reference[1])]);
                }
                rest[0] = scales.activity;
                for (dst, row) in rest[1..].iter_mut().zip(rows.differences) {
                    *dst = scales.quantize(load(row.as_ptr().add(x)));
                }
                let dst = out.as_mut_ptr().add((x - first) * INPUTS);
                let (low, high) = inputs.split_first_chunk::<16>().expect("32 inputs");
                transpose_wasm(low, dst, INPUTS);
                transpose_wasm(high.first_chunk().expect("32 inputs"), dst.add(16), INPUTS);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, one input at a time.
    fn reference_input(d: i32, activity4: i32) -> i8 {
        let inverse = (1 << 22) / activity4;
        let exponent = (32 - (inverse as u32).leading_zeros()).saturating_sub(14);
        let shifted = (i64::from(d) << exponent).clamp(-32768, 32767);
        let m = (shifted * i64::from(inverse >> exponent) + (1 << 14)) >> 15;
        ((m.clamp(-128, 127) + (m >> 4).clamp(-128, 127) + 1) >> 1) as i8
    }

    #[test]
    fn scales_hold_their_parts() {
        for a in (4..5000).chain((5000..1 << 22).step_by(997)) {
            let scale = Scale::new(a);
            let inverse = (1 << 22) / a;
            assert!((0..1 << 14).contains(&scale.mantissa()) && scale.exponent() <= 7);
            assert_eq!(i32::from(scale.mantissa()), inverse >> scale.exponent());
            assert!(scale.exponent() == 0 || scale.mantissa() >= 1 << 13);
            assert_eq!(scale.log2_8(), log2_8(a as u32));
        }
        for (x, want) in [(1, 0), (2, 8), (3, 12), (4, 16), (7, 22), (8, 24), (9, 25), (15, 31), (65535, 127)] {
            assert_eq!(log2_8(x), want, "x = {x}");
        }
    }

    #[test]
    fn kernels_follow_the_definition() {
        let mut state = 7u64;
        let mut random = move |bits: u32| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as u32 >> (24 - bits)
        };
        for width in [1, 5, 15, 16, 17, 40, 64] {
            for round in 0..60 {
                let depth = [16, 12, 8, 3][round % 4];
                let n_values = [21, 23][round % 2];
                let values: Vec<Vec<u16>> =
                    (0..n_values).map(|_| (0..width).map(|_| random(depth) as u16).collect()).collect();
                let reference: Vec<u16> = (0..width).map(|_| random(depth) as u16).collect();
                let differences: Vec<Vec<i16>> = (0..INPUTS - 1 - n_values)
                    .map(|_| (0..width).map(|_| (random(16) as u16 as i16) >> (16 - depth)).collect())
                    .collect();
                let activity: Vec<i32> = (0..width).map(|i| 4 + random(1 + (i as u32 * 7) % 18) as i32).collect();
                let scales: Vec<Scale> = activity.iter().map(|&a| Scale::new(a)).collect();
                let values: Vec<&[u16]> = values.iter().map(|v| &v[..]).collect();
                let differences: Vec<&[i16]> = differences.iter().map(|v| &v[..]).collect();
                let rows =
                    InputRows { values: &values, differences: &differences, reference: &reference, scales: &scales };
                let start = round % width.min(9);
                let mut want = Vec::new();
                for x in start..width {
                    let a = activity[x];
                    want.extend(values.iter().map(|v| {
                        let d = i32::from(v[x]) - i32::from(reference[x]);
                        reference_input(d.clamp(-32768, 32767), a)
                    }));
                    want.push((log2_8(a as u32) - 16) as i8);
                    want.extend(differences.iter().map(|e| reference_input(i32::from(e[x]), a)));
                }
                for kernel in Kernel::available() {
                    let mut got = vec![0; want.len()];
                    inputs_into(kernel, &rows, start..width, &mut got);
                    assert_eq!(got, want, "{kernel:?} width {width} start {start}");
                }
            }
        }
    }
}
