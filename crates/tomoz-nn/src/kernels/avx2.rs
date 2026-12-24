//! x86-64 AVX2 kernel.
//!
//! Inputs are widened to 16 bits with `vpmovsxbw` (packed directly as input
//! pairs in `i32` slots on the stack); `vpmaddwd` multiplies a broadcast pair
//! of inputs with the weights of eight outputs and adds each pair of products
//! into a 32-bit lane. Products are at most 2^14 in magnitude, so the pair
//! sums are exact. Four samples are evaluated together so each weight vector
//! is loaded once and eight independent accumulator chains hide latency.
#![allow(unsafe_code)]

use core::arch::x86_64::*;

use super::Packed;
use crate::{MAX_WIDTH, OUTPUTS, Shifts};

const MAX_PAIRS: usize = MAX_WIDTH / 2;

/// Widens `x` (`in_pad` bytes, multiple of 16) into `in_pad / 2` packed
/// little-endian `(i16, i16)` pairs stored as `i32`.
#[inline]
#[target_feature(enable = "avx2")]
fn widen_pairs(x: &[i8], out: &mut [i32; MAX_PAIRS]) {
    debug_assert!(x.len() <= MAX_WIDTH && x.len().is_multiple_of(16));
    // Bounding by `MAX_WIDTH` keeps this safe function sound for any input
    // (callers always pass `in_pad <= MAX_WIDTH`, checked when a model loads).
    let chunks = x.len().min(MAX_WIDTH) / 16;
    // SAFETY: `chunks * 16 <= x.len()` and `chunks * 16 <= MAX_WIDTH`, so
    // `chunks * 8 <= MAX_PAIRS`.
    unsafe {
        for g in 0..chunks {
            let xv = _mm_loadu_si128(x.as_ptr().add(g * 16).cast());
            let w16 = _mm256_cvtepi8_epi16(xv);
            _mm256_storeu_si256(out.as_mut_ptr().add(g * 8).cast(), w16);
        }
    }
}

/// Biases of the 8 outputs starting at `o8`.
#[inline]
#[target_feature(enable = "avx2")]
fn bias8(p: &Packed, o8: usize) -> __m256i {
    let bias = &p.bias[o8..o8 + 8];
    // SAFETY: `bias` has 8 elements.
    unsafe { _mm256_loadu_si256(bias.as_ptr().cast()) }
}

/// Adds to `acc` what a sample gives to the 8 outputs starting at `o8`.
#[inline]
#[target_feature(enable = "avx2")]
fn block8(p: &Packed, o8: usize, x: &[i32], mut acc: __m256i) -> __m256i {
    let pairs = p.in_pad / 2;
    let w = &p.w16[o8 * p.in_pad..(o8 + 8) * p.in_pad];
    // SAFETY: `w` has `pairs * 16` elements; `x` has at least `pairs`.
    unsafe {
        let wp = w.as_ptr();
        for (k, &pair) in x[..pairs].iter().enumerate() {
            let wv = _mm256_loadu_si256(wp.add(k * 16).cast());
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wv, _mm256_set1_epi32(pair)));
        }
        acc
    }
}

/// Adds to `acc` what 4 samples give to the 8 outputs starting at `o8`.
#[inline]
#[target_feature(enable = "avx2")]
fn block8_4(p: &Packed, o8: usize, x: [&[i32]; 4], acc: [__m256i; 4]) -> [__m256i; 4] {
    let pairs = p.in_pad / 2;
    let w = &p.w16[o8 * p.in_pad..(o8 + 8) * p.in_pad];
    // SAFETY: `w` has `pairs * 16` elements; each `x[s]` has at least `pairs`
    // elements.
    unsafe {
        let [mut a0, mut a1, mut a2, mut a3] = acc;
        let wp = w.as_ptr();
        let [x0, x1, x2, x3] = x;
        for (k, (((&p0, &p1), &p2), &p3)) in x0[..pairs].iter().zip(x1).zip(x2).zip(x3).enumerate() {
            let wv = _mm256_loadu_si256(wp.add(k * 16).cast());
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wv, _mm256_set1_epi32(p0)));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wv, _mm256_set1_epi32(p1)));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wv, _mm256_set1_epi32(p2)));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wv, _mm256_set1_epi32(p3)));
        }
        [a0, a1, a2, a3]
    }
}

/// Accumulators of the 16 outputs starting at `o16` for 4 samples:
/// `[sample][half of 8 outputs]`.
#[inline]
#[target_feature(enable = "avx2")]
fn block16_4(p: &Packed, o16: usize, x: [&[i32]; 4]) -> [[__m256i; 2]; 4] {
    let pairs = p.in_pad / 2;
    let w0 = &p.w16[o16 * p.in_pad..(o16 + 8) * p.in_pad];
    let w1 = &p.w16[(o16 + 8) * p.in_pad..(o16 + 16) * p.in_pad];
    let b0 = &p.bias[o16..o16 + 8];
    let b1 = &p.bias[o16 + 8..o16 + 16];
    // SAFETY: `b0` and `b1` hold 8 elements each; `w0` and `w1` hold
    // `pairs * 16` elements each; each `x[s]` has at least `pairs` elements.
    unsafe {
        let bv0 = _mm256_loadu_si256(b0.as_ptr().cast());
        let bv1 = _mm256_loadu_si256(b1.as_ptr().cast());
        let (mut a00, mut a10, mut a20, mut a30) = (bv0, bv0, bv0, bv0);
        let (mut a01, mut a11, mut a21, mut a31) = (bv1, bv1, bv1, bv1);
        let (wp0, wp1) = (w0.as_ptr(), w1.as_ptr());
        let [x0, x1, x2, x3] = x;
        for (k, (((&v0, &v1), &v2), &v3)) in x0[..pairs].iter().zip(x1).zip(x2).zip(x3).enumerate() {
            let wv0 = _mm256_loadu_si256(wp0.add(k * 16).cast());
            let wv1 = _mm256_loadu_si256(wp1.add(k * 16).cast());
            let p0 = _mm256_set1_epi32(v0);
            let p1 = _mm256_set1_epi32(v1);
            let p2 = _mm256_set1_epi32(v2);
            let p3 = _mm256_set1_epi32(v3);
            a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(wv0, p0));
            a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(wv0, p1));
            a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(wv0, p2));
            a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(wv0, p3));
            a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(wv1, p0));
            a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(wv1, p1));
            a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(wv1, p2));
            a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(wv1, p3));
        }
        [[a00, a01], [a10, a11], [a20, a21], [a30, a31]]
    }
}

/// Requantises 16 accumulators of one sample into 16 bytes in `[0, 127]`.
#[inline]
#[target_feature(enable = "avx2")]
fn requantize16(a0: __m256i, a1: __m256i, shift: u8, out: &mut [i8]) {
    let round = if shift == 0 { 0 } else { 1 << (shift - 1) };
    let out: &mut [i8; 16] = (&mut out[..16]).try_into().expect("16 outputs");
    // SAFETY: `out` is 16 bytes.
    unsafe {
        let r = _mm256_set1_epi32(round);
        let sh = _mm_cvtsi32_si128(i32::from(shift));
        let zero = _mm256_setzero_si256();
        let max127 = _mm256_set1_epi32(127);
        let v0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_sra_epi32(_mm256_add_epi32(a0, r), sh), zero), max127);
        let v1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_sra_epi32(_mm256_add_epi32(a1, r), sh), zero), max127);
        // `vpackssdw` packs inside each 128-bit lane; permuting qwords [0, 2, 1, 3]
        // restores linear order `[0..8 | 8..16]` before packing to bytes.
        let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(v0, v1));
        let bytes = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
        _mm_storeu_si128(out.as_mut_ptr().cast(), bytes);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_linear(acc: __m256i, out: &mut [i32]) {
    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` holds 8 values.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc) };
    let n = out.len().min(8);
    out[..n].copy_from_slice(&lanes[..n]);
}

/// # Safety
///
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hidden(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    assert!(src.len() >= batch * p.in_pad && dst.len() >= batch * p.out_pad);
    let mut xbuf = [[0i32; MAX_PAIRS]; 4];
    let full = batch / 4 * 4;
    for s in (0..full).step_by(4) {
        for (i, buf) in xbuf.iter_mut().enumerate() {
            widen_pairs(&src[(s + i) * p.in_pad..(s + i + 1) * p.in_pad], buf);
        }
        let x = [&xbuf[0][..], &xbuf[1][..], &xbuf[2][..], &xbuf[3][..]];
        for o16 in (0..p.out_pad).step_by(16) {
            let acc = block16_4(p, o16, x);
            for (i, [a0, a1]) in acc.into_iter().enumerate() {
                let row = (s + i) * p.out_pad + o16;
                requantize16(a0, a1, shift, &mut dst[row..row + 16]);
            }
        }
    }
    for s in full..batch {
        widen_pairs(&src[s * p.in_pad..(s + 1) * p.in_pad], &mut xbuf[0]);
        let y = &mut dst[s * p.out_pad..(s + 1) * p.out_pad];
        for o16 in (0..p.out_pad).step_by(16) {
            let a0 = block8(p, o16, &xbuf[0], bias8(p, o16));
            let a1 = block8(p, o16 + 8, &xbuf[0], bias8(p, o16 + 8));
            requantize16(a0, a1, shift, &mut y[o16..o16 + 16]);
        }
    }
}

/// # Safety
///
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn linear(p: &Packed, outputs: usize, src: &[i8], batch: usize, out: &mut [i32]) {
    assert!(src.len() >= batch * p.in_pad && out.len() >= batch * outputs);
    let mut xbuf = [[0i32; MAX_PAIRS]; 4];
    let full = batch / 4 * 4;
    for s in (0..full).step_by(4) {
        for (i, buf) in xbuf.iter_mut().enumerate() {
            widen_pairs(&src[(s + i) * p.in_pad..(s + i + 1) * p.in_pad], buf);
        }
        let x = [&xbuf[0][..], &xbuf[1][..], &xbuf[2][..], &xbuf[3][..]];
        for o8 in (0..outputs).step_by(8) {
            let acc = block8_4(p, o8, x, [bias8(p, o8); 4]);
            for (i, a) in acc.into_iter().enumerate() {
                let row = (s + i) * outputs;
                store_linear(a, &mut out[row + o8..row + outputs]);
            }
        }
    }
    for s in full..batch {
        widen_pairs(&src[s * p.in_pad..(s + 1) * p.in_pad], &mut xbuf[0]);
        let y = &mut out[s * outputs..(s + 1) * outputs];
        for o8 in (0..outputs).step_by(8) {
            store_linear(block8(p, o8, &xbuf[0], bias8(p, o8)), &mut y[o8..]);
        }
    }
}

/// [`Shifts`] in vectors.
struct Scales {
    limit: __m256i,
    left: __m256i,
    rounding: __m256i,
    right: __m256i,
}

impl Scales {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(shifts: &Shifts) -> Self {
        // SAFETY: every array has 8 values.
        let load = |v: &[i32; OUTPUTS]| unsafe { _mm256_loadu_si256(v.as_ptr().cast()) };
        let [limit, left, rounding, right] = shifts.parts().map(load);
        Self { limit, left, rounding, right }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn apply(&self, acc: __m256i, out: &mut [i16; OUTPUTS]) {
        let least = _mm256_sub_epi32(_mm256_setzero_si256(), self.limit);
        let v = _mm256_sllv_epi32(_mm256_min_epi32(_mm256_max_epi32(acc, least), self.limit), self.left);
        let v = _mm256_srav_epi32(_mm256_add_epi32(v, self.rounding), self.right);
        let packed = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        // SAFETY: `out` is 16 writable bytes.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), packed) };
    }
}

/// See [`super::scaled`].
///
/// # Safety
///
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scaled(parts: [(&Packed, &[i8]); 2], shifts: &Shifts, out: &mut [[i16; OUTPUTS]]) {
    let scales = Scales::new(shifts);
    let bias = bias8(parts[0].0, 0);
    let mut xbuf = [[0i32; MAX_PAIRS]; 4];
    let (fours, rest) = out.as_chunks_mut::<4>();
    let full = 4 * fours.len();
    for (s, out) in fours.iter_mut().enumerate() {
        let mut acc = [bias; 4];
        for (p, src) in parts {
            for (i, buf) in xbuf.iter_mut().enumerate() {
                widen_pairs(&src[(4 * s + i) * p.in_pad..(4 * s + i + 1) * p.in_pad], buf);
            }
            acc = block8_4(p, 0, [&xbuf[0][..], &xbuf[1][..], &xbuf[2][..], &xbuf[3][..]], acc);
        }
        for (acc, out) in acc.into_iter().zip(out) {
            scales.apply(acc, out);
        }
    }
    for (s, out) in rest.iter_mut().enumerate() {
        let mut acc = bias;
        for (p, src) in parts {
            widen_pairs(&src[(full + s) * p.in_pad..(full + s + 1) * p.in_pad], &mut xbuf[0]);
            acc = block8(p, 0, &xbuf[0], acc);
        }
        scales.apply(acc, out);
    }
}
