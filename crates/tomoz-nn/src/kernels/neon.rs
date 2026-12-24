//! AArch64 Advanced SIMD kernels.
//!
//! `*_dot` use the 8-bit dot-product extension (SDOT): eight samples × eight
//! outputs are accumulated together in 16 independent `int32x4_t` chains so
//! each weight vector serves eight samples and both ASIMD pipes stay saturated
//! with zero SDOT latency stalls. The baseline NEON kernels use 8×8→16
//! widening multiplies (`vmull_s8`, `vmlal_high_s8`) with pairwise accumulation
//! into 32-bit lanes (`vpadalq_s16`), batched across four samples at once.
#![allow(unsafe_code)]

use core::arch::aarch64::*;

use super::Packed;
use crate::{OUTPUTS, Shifts};

/// Accumulators of 8 outputs of a sample, in halves.
type Outputs8 = [int32x4_t; 2];

/// Biases of the 8 outputs starting at `o8`.
#[inline]
#[target_feature(enable = "neon")]
fn bias8(p: &Packed, o8: usize) -> Outputs8 {
    let bias: &[i32; 8] = p.bias[o8..].first_chunk().expect("whole block of outputs");
    // SAFETY: `bias` has 8 values.
    unsafe { [vld1q_s32(bias.as_ptr()), vld1q_s32(bias.as_ptr().add(4))] }
}

/// Adds to `start` what the inputs `x` of a sample give to the 8 outputs
/// starting at `o8`.
///
/// # Safety
///
/// `x` must point to `p.in_pad` readable bytes, `o8 + 8 <= p.out_pad`, and
/// the CPU must support the dot-product extension.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn block8_dot1(p: &Packed, o8: usize, x: *const i8, start: Outputs8) -> Outputs8 {
    // SAFETY: `o8 + 8 <= out_pad` and this block spans `8 * in_pad` bytes in
    // `w8`; `x` is valid for `in_pad` bytes, read 16 at a time.
    unsafe {
        let [mut a0, mut a1] = start;
        let mut c0 = vdupq_n_s32(0);
        let mut c1 = vdupq_n_s32(0);
        let mut w = p.w8.as_ptr().add(o8 * p.in_pad);
        for g16 in 0..p.in_pad / 16 {
            let xv = vld1q_s8(x.add(g16 * 16));
            a0 = vdotq_laneq_s32::<0>(a0, vld1q_s8(w), xv);
            a1 = vdotq_laneq_s32::<0>(a1, vld1q_s8(w.add(16)), xv);
            c0 = vdotq_laneq_s32::<1>(c0, vld1q_s8(w.add(32)), xv);
            c1 = vdotq_laneq_s32::<1>(c1, vld1q_s8(w.add(48)), xv);
            a0 = vdotq_laneq_s32::<2>(a0, vld1q_s8(w.add(64)), xv);
            a1 = vdotq_laneq_s32::<2>(a1, vld1q_s8(w.add(80)), xv);
            c0 = vdotq_laneq_s32::<3>(c0, vld1q_s8(w.add(96)), xv);
            c1 = vdotq_laneq_s32::<3>(c1, vld1q_s8(w.add(112)), xv);
            w = w.add(128);
        }
        [vaddq_s32(a0, c0), vaddq_s32(a1, c1)]
    }
}

/// [`block8_dot1`] for 4 samples.
///
/// # Safety
///
/// Each `x[i]` must point to `p.in_pad` readable bytes, `o8 + 8 <= p.out_pad`,
/// and the CPU must support the dot-product extension.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn block8_dot4(p: &Packed, o8: usize, x: [*const i8; 4], start: [Outputs8; 4]) -> [Outputs8; 4] {
    // SAFETY: `o8 + 8 <= out_pad` and this block spans `8 * in_pad` bytes in
    // `w8`; each `x[s]` is valid for `in_pad` bytes.
    unsafe {
        let [[mut a00, mut a01], [mut a10, mut a11], [mut a20, mut a21], [mut a30, mut a31]] = start;
        let mut w = p.w8.as_ptr().add(o8 * p.in_pad);
        for g16 in 0..p.in_pad / 16 {
            let x0 = vld1q_s8(x[0].add(g16 * 16));
            let x1 = vld1q_s8(x[1].add(g16 * 16));
            let x2 = vld1q_s8(x[2].add(g16 * 16));
            let x3 = vld1q_s8(x[3].add(g16 * 16));
            macro_rules! step {
                ($lane:literal) => {
                    let w0 = vld1q_s8(w);
                    let w1 = vld1q_s8(w.add(16));
                    w = w.add(32);
                    a00 = vdotq_laneq_s32::<$lane>(a00, w0, x0);
                    a10 = vdotq_laneq_s32::<$lane>(a10, w0, x1);
                    a20 = vdotq_laneq_s32::<$lane>(a20, w0, x2);
                    a30 = vdotq_laneq_s32::<$lane>(a30, w0, x3);
                    a01 = vdotq_laneq_s32::<$lane>(a01, w1, x0);
                    a11 = vdotq_laneq_s32::<$lane>(a11, w1, x1);
                    a21 = vdotq_laneq_s32::<$lane>(a21, w1, x2);
                    a31 = vdotq_laneq_s32::<$lane>(a31, w1, x3);
                };
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
        }
        [[a00, a01], [a10, a11], [a20, a21], [a30, a31]]
    }
}

/// [`block8_dot1`] for 8 samples.
///
/// Sixteen independent accumulators (8 samples × 2 halves) and linear weight
/// loads give 4 SDOTs per load with zero dependency stalls and no spills.
///
/// # Safety
///
/// Each `x[i]` must point to `p.in_pad` readable bytes, `o8 + 8 <= p.out_pad`,
/// and the CPU must support the dot-product extension.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn block8_dot8(p: &Packed, o8: usize, x: [*const i8; 8], start: [Outputs8; 8]) -> [Outputs8; 8] {
    // SAFETY: `o8 + 8 <= out_pad` and this block spans `8 * in_pad` bytes in
    // `w8`; each `x[s]` is valid for `in_pad` bytes.
    unsafe {
        let mut a0 = start.map(|[a, _]| a);
        let mut a1 = start.map(|[_, a]| a);
        let mut w = p.w8.as_ptr().add(o8 * p.in_pad);
        for g16 in 0..p.in_pad / 16 {
            let off = g16 * 16;
            let xv = [
                vld1q_s8(x[0].add(off)),
                vld1q_s8(x[1].add(off)),
                vld1q_s8(x[2].add(off)),
                vld1q_s8(x[3].add(off)),
                vld1q_s8(x[4].add(off)),
                vld1q_s8(x[5].add(off)),
                vld1q_s8(x[6].add(off)),
                vld1q_s8(x[7].add(off)),
            ];
            macro_rules! step {
                ($lane:literal) => {
                    let w0 = vld1q_s8(w);
                    let w1 = vld1q_s8(w.add(16));
                    w = w.add(32);
                    for s in 0..8 {
                        a0[s] = vdotq_laneq_s32::<$lane>(a0[s], w0, xv[s]);
                    }
                    for s in 0..8 {
                        a1[s] = vdotq_laneq_s32::<$lane>(a1[s], w1, xv[s]);
                    }
                };
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
        }
        core::array::from_fn(|s| [a0[s], a1[s]])
    }
}

/// How the dot-product kernel rounds, shifts and narrows accumulators.
trait Narrow {
    /// `clamp((a + 2^(s - 1)) >> s, 0, 65535)` of eight accumulators, where
    /// `sh` holds `-s`.
    ///
    /// # Safety
    ///
    /// None beyond Advanced SIMD, which is part of the AArch64 baseline.
    unsafe fn narrow(a0: int32x4_t, a1: int32x4_t, sh: int32x4_t) -> uint16x8_t;
}

/// Any shift, chosen at run time: a negative count makes `vrshlq_s32` a
/// rounding right shift.
struct AnyShift;

impl Narrow for AnyShift {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn narrow(a0: int32x4_t, a1: int32x4_t, sh: int32x4_t) -> uint16x8_t {
        vqmovun_high_s32(vqmovun_s32(vrshlq_s32(a0, sh)), vrshlq_s32(a1, sh))
    }
}

/// A shift known at compile time: rounding, shift, narrowing and the clamp at
/// zero are then a single instruction per four accumulators.
struct Shift<const S: i32>;

macro_rules! impl_narrow {
    ($($shift:literal)*) => {$(
        impl Narrow for Shift<$shift> {
            #[inline]
            #[target_feature(enable = "neon")]
            unsafe fn narrow(a0: int32x4_t, a1: int32x4_t, _: int32x4_t) -> uint16x8_t {
                vqrshrun_high_n_s32::<$shift>(vqrshrun_n_s32::<$shift>(a0), a1)
            }
        }
    )*};
}

impl_narrow!(4 5 6 7 8);

/// Requantises 8 accumulators each for two samples and stores 8 bytes in
/// `[0, 127]` for each. Accumulators are bounded by 2^30, so no rounding
/// overflows and the result equals the scalar definition.
///
/// # Safety
///
/// `out0` and `out1` must each be valid for 8 writable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn requantize8x2_ptr<N: Narrow>(
    a: [int32x4_t; 2],
    b: [int32x4_t; 2],
    sh: int32x4_t,
    top: uint16x8_t,
    out0: *mut i8,
    out1: *mut i8,
) {
    // SAFETY: Advanced SIMD is available; the caller guarantees `out0` and
    // `out1` each have 8 writable bytes.
    unsafe {
        let q0 = vreinterpretq_u8_u16(vminq_u16(N::narrow(a[0], a[1], sh), top));
        let q1 = vreinterpretq_u8_u16(vminq_u16(N::narrow(b[0], b[1], sh), top));
        // Every 16-bit lane is below 128: its low byte is the result.
        let v = vuzp1q_u8(q0, q1);
        vst1_u8(out0.cast(), vget_low_u8(v));
        vst1_u8(out1.cast(), vget_high_u8(v));
    }
}

/// Requantises 8 accumulators of one sample into 8 bytes in `[0, 127]`.
///
/// # Safety
///
/// `out` must be valid for 8 writable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn requantize8_ptr<N: Narrow>(a: [int32x4_t; 2], sh: int32x4_t, top: uint16x8_t, out: *mut i8) {
    // SAFETY: Advanced SIMD is available; the caller guarantees `out` has 8
    // writable bytes.
    unsafe { vst1_u8(out.cast(), vmovn_u16(vminq_u16(N::narrow(a[0], a[1], sh), top))) };
}

/// Requantises 4 accumulators of one sample into 4 bytes in `[0, 127]`.
///
/// # Safety
///
/// `out` must be valid for 4 writable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn requantize4_ptr(acc: int32x4_t, sh: int32x4_t, zero: int8x8_t, out: *mut i8) {
    let v = vrshlq_s32(acc, sh);
    let n16 = vqmovn_s32(v);
    let n8 = vmax_s8(vqmovn_s16(vcombine_s16(n16, n16)), zero);
    let word = vget_lane_u32::<0>(vreinterpret_u32_s8(n8));
    // SAFETY: caller guarantees `out` has 4 writable bytes.
    unsafe { core::ptr::write_unaligned(out.cast::<u32>(), word) };
}

/// Stores `n` accumulators (at most 8) into `out`.
///
/// # Safety
///
/// `out` must be valid for `n` writable `i32`s (`n <= 8`).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_linear8_ptr(a0: int32x4_t, a1: int32x4_t, out: *mut i32, n: usize) {
    // SAFETY: caller guarantees `out` has `n` writable `i32`s.
    unsafe {
        if n >= 8 {
            vst1q_s32(out, a0);
            vst1q_s32(out.add(4), a1);
        } else if n == 6 {
            // Fast path for TZ1's 6-output head.
            vst1q_s32(out, a0);
            vst1_s32(out.add(4), vget_low_s32(a1));
        } else {
            let mut buf = [0i32; 8];
            vst1q_s32(buf.as_mut_ptr(), a0);
            vst1q_s32(buf.as_mut_ptr().add(4), a1);
            core::ptr::copy_nonoverlapping(buf.as_ptr(), out, n);
        }
    }
}

/// Stores `n` accumulators (at most 4) into `out`.
///
/// # Safety
///
/// `out` must be valid for `n` writable `i32`s (`n <= 4`).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_linear4_ptr(acc: int32x4_t, out: *mut i32, n: usize) {
    // SAFETY: caller guarantees `out` has `n` writable `i32`s.
    unsafe {
        if n >= 4 {
            vst1q_s32(out, acc);
        } else {
            let mut buf = [0i32; 4];
            vst1q_s32(buf.as_mut_ptr(), acc);
            core::ptr::copy_nonoverlapping(buf.as_ptr(), out, n);
        }
    }
}

/// Adds to `acc` the products of 16 inputs and 16 weights, in any order.
/// Without `EXTREMES` no weight is −128, so that two products fit in 16 bits.
#[inline]
#[target_feature(enable = "neon")]
fn add16<const EXTREMES: bool>(acc: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
    let low = vmull_s8(vget_low_s8(x), vget_low_s8(w));
    if EXTREMES {
        vpadalq_s16(vpadalq_s16(acc, low), vmull_high_s8(x, w))
    } else {
        vpadalq_s16(acc, vmlal_high_s8(low, x, w))
    }
}

/// Sums of the products for 4 outputs, by output, of `N` samples.
type Sums<const N: usize> = [[int32x4_t; N]; 4];

/// Adds to `acc` what `N` samples give to the 4 outputs starting at `o4`.
///
/// # Safety
///
/// Each `x[s]` must point to `p.in_pad` readable bytes, `o4 + 4 <= p.out_pad`
/// and, without `EXTREMES`, no weight may be −128.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn add4<const EXTREMES: bool, const N: usize>(
    p: &Packed,
    o4: usize,
    x: [*const i8; N],
    mut acc: Sums<N>,
) -> Sums<N> {
    // SAFETY: `o4 + 4 <= out_pad` and `w8` holds `4 * in_pad` bytes for this
    // block; each `x[s]` is valid for `in_pad` bytes.
    unsafe {
        let mut w = p.w8.as_ptr().add(o4 * p.in_pad);
        for g16 in 0..p.in_pad / 16 {
            let xv = x.map(|x| vld1q_s8(x.add(g16 * 16)));
            for sums in &mut acc {
                let wv = vld1q_s8(w);
                w = w.add(16);
                for (sum, &xv) in sums.iter_mut().zip(&xv) {
                    *sum = add16::<EXTREMES>(*sum, xv, wv);
                }
            }
        }
        acc
    }
}

/// Accumulators of the 4 outputs starting at `o4` for `N` samples, from the
/// layers whose weights are split in `parts`. The first one has the biases.
///
/// # Safety
///
/// As [`add4`], for every part.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn block4<const EXTREMES: bool, const N: usize, const P: usize>(
    parts: [(&Packed, [*const i8; N]); P],
    o4: usize,
) -> [int32x4_t; N] {
    let bias: &[i32; 4] = parts[0].0.bias[o4..].first_chunk().expect("whole block of outputs");
    // SAFETY: as required; `bias` has 4 values.
    unsafe {
        let mut a = [[vdupq_n_s32(0); N]; 4];
        for (p, x) in parts {
            a = add4::<EXTREMES, N>(p, o4, x, a);
        }
        let bias = vld1q_s32(bias.as_ptr());
        core::array::from_fn(|s| {
            let sums = vpaddq_s32(vpaddq_s32(a[0][s], a[1][s]), vpaddq_s32(a[2][s], a[3][s]));
            vaddq_s32(bias, sums)
        })
    }
}

/// # Safety
///
/// The CPU must support the dot-product extension; buffers must hold
/// `batch` rows.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn hidden_dot(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    // SAFETY: same contract; every variant computes the same function.
    unsafe {
        match shift {
            4 => hidden_dot_with::<Shift<4>>(p, shift, src, batch, dst),
            5 => hidden_dot_with::<Shift<5>>(p, shift, src, batch, dst),
            6 => hidden_dot_with::<Shift<6>>(p, shift, src, batch, dst),
            7 => hidden_dot_with::<Shift<7>>(p, shift, src, batch, dst),
            8 => hidden_dot_with::<Shift<8>>(p, shift, src, batch, dst),
            _ => hidden_dot_with::<AnyShift>(p, shift, src, batch, dst),
        }
    }
}

/// # Safety
///
/// As [`hidden_dot`]; `N` must implement `shift`.
#[target_feature(enable = "neon,dotprod")]
unsafe fn hidden_dot_with<N: Narrow>(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    assert!(src.len() >= batch * p.in_pad && dst.len() >= batch * p.out_pad);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let sh = vdupq_n_s32(-i32::from(shift));
    let top = vdupq_n_u16(127);
    let full8 = batch / 8 * 8;
    // SAFETY: `src` has `batch * in_pad` readable bytes, `dst` has
    // `batch * out_pad` writable bytes, and `out_pad` is a multiple of 16.
    unsafe {
        for s in (0..full8).step_by(8) {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i8, 8, _>(|i| dst_ptr.add((s + i) * p.out_pad));
            for o8 in (0..p.out_pad).step_by(8) {
                let acc = block8_dot8(p, o8, x, [bias8(p, o8); 8]);
                requantize8x2_ptr::<N>(acc[0], acc[1], sh, top, y[0].add(o8), y[1].add(o8));
                requantize8x2_ptr::<N>(acc[2], acc[3], sh, top, y[2].add(o8), y[3].add(o8));
                requantize8x2_ptr::<N>(acc[4], acc[5], sh, top, y[4].add(o8), y[5].add(o8));
                requantize8x2_ptr::<N>(acc[6], acc[7], sh, top, y[6].add(o8), y[7].add(o8));
            }
        }
        let mut s = full8;
        if batch - s >= 4 {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i8, 4, _>(|i| dst_ptr.add((s + i) * p.out_pad));
            for o8 in (0..p.out_pad).step_by(8) {
                let acc = block8_dot4(p, o8, x, [bias8(p, o8); 4]);
                requantize8x2_ptr::<N>(acc[0], acc[1], sh, top, y[0].add(o8), y[1].add(o8));
                requantize8x2_ptr::<N>(acc[2], acc[3], sh, top, y[2].add(o8), y[3].add(o8));
            }
            s += 4;
        }
        for s in s..batch {
            let x = src_ptr.add(s * p.in_pad);
            let y = dst_ptr.add(s * p.out_pad);
            for o8 in (0..p.out_pad).step_by(8) {
                requantize8_ptr::<N>(block8_dot1(p, o8, x, bias8(p, o8)), sh, top, y.add(o8));
            }
        }
    }
}

/// # Safety
///
/// The CPU must support the dot-product extension; buffers must hold
/// `batch` rows.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn linear_dot(p: &Packed, outputs: usize, src: &[i8], batch: usize, out: &mut [i32]) {
    assert!(src.len() >= batch * p.in_pad && out.len() >= batch * outputs);
    let src_ptr = src.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let full8 = batch / 8 * 8;
    // SAFETY: `src` has `batch * in_pad` readable bytes and `out` has
    // `batch * outputs` writable `i32`s.
    unsafe {
        for s in (0..full8).step_by(8) {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i32, 8, _>(|i| out_ptr.add((s + i) * outputs));
            for o8 in (0..outputs).step_by(8) {
                let n = (outputs - o8).min(8);
                let acc = block8_dot8(p, o8, x, [bias8(p, o8); 8]);
                for (i, [a0, a1]) in acc.into_iter().enumerate() {
                    store_linear8_ptr(a0, a1, y[i].add(o8), n);
                }
            }
        }
        let mut s = full8;
        if batch - s >= 4 {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i32, 4, _>(|i| out_ptr.add((s + i) * outputs));
            for o8 in (0..outputs).step_by(8) {
                let n = (outputs - o8).min(8);
                let acc = block8_dot4(p, o8, x, [bias8(p, o8); 4]);
                for (i, [a0, a1]) in acc.into_iter().enumerate() {
                    store_linear8_ptr(a0, a1, y[i].add(o8), n);
                }
            }
            s += 4;
        }
        for s in s..batch {
            let x = src_ptr.add(s * p.in_pad);
            let y = out_ptr.add(s * outputs);
            for o8 in (0..outputs).step_by(8) {
                let n = (outputs - o8).min(8);
                let [a0, a1] = block8_dot1(p, o8, x, bias8(p, o8));
                store_linear8_ptr(a0, a1, y.add(o8), n);
            }
        }
    }
}

/// # Safety
///
/// The CPU must support the dot-product extension; every part must hold
/// `batch` rows of inputs and have 8 outputs, and `out` hold `batch` rows.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn scaled_dot(parts: [(&Packed, &[i8]); 2], shifts: &Shifts, out: &mut [[i16; OUTPUTS]]) {
    let batch = out.len();
    assert!(parts.iter().all(|(p, src)| src.len() >= batch * p.in_pad && p.out_pad >= OUTPUTS));
    let bias = bias8(parts[0].0, 0);
    let shifts = shifts.values().map(|s| -i32::from(s));
    // SAFETY: `parts` have `batch * in_pad` readable bytes and `out` has
    // `batch` rows of 8 writable `i16`s; `shifts` has 8 values.
    unsafe {
        let sh = [vld1q_s32(shifts.as_ptr()), vld1q_s32(shifts.as_ptr().add(4))];
        let mut store = |[a0, a1]: Outputs8, s: usize| {
            let v = vqmovn_high_s32(vqmovn_s32(vqrshlq_s32(a0, sh[0])), vqrshlq_s32(a1, sh[1]));
            vst1q_s16(out.as_mut_ptr().add(s).cast(), v);
        };
        let full8 = batch / 8 * 8;
        for s in (0..full8).step_by(8) {
            let mut acc = [bias; 8];
            for (p, src) in parts {
                acc = block8_dot8(p, 0, core::array::from_fn(|i| src.as_ptr().add((s + i) * p.in_pad)), acc);
            }
            for (i, acc) in acc.into_iter().enumerate() {
                store(acc, s + i);
            }
        }
        for s in full8..batch {
            let mut acc = bias;
            for (p, src) in parts {
                acc = block8_dot1(p, 0, src.as_ptr().add(s * p.in_pad), acc);
            }
            store(acc, s);
        }
    }
}

/// See [`super::scaled`].
///
/// # Safety
///
/// Every part must hold `batch` rows of inputs, with `batch` rows in `out`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn scaled(parts: [(&Packed, &[i8]); 2], shifts: &Shifts, out: &mut [[i16; OUTPUTS]]) {
    // SAFETY: as required.
    unsafe {
        if parts.iter().any(|(p, _)| p.extremes) {
            scaled_with::<true>(parts, shifts, out);
        } else {
            scaled_with::<false>(parts, shifts, out);
        }
    }
}

/// # Safety
///
/// As [`scaled`]; without `EXTREMES` no weight may be −128.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn scaled_with<const EXTREMES: bool>(parts: [(&Packed, &[i8]); 2], shifts: &Shifts, out: &mut [[i16; OUTPUTS]]) {
    let batch = out.len();
    assert!(parts.iter().all(|(p, src)| src.len() >= batch * p.in_pad && p.out_pad >= OUTPUTS));
    let shifts = shifts.values().map(|s| -i32::from(s));
    // SAFETY: `parts` have `batch * in_pad` readable bytes and `out` has
    // `batch` rows of 8 writable `i16`s; `shifts` has 8 values.
    unsafe {
        let sh = [vld1q_s32(shifts.as_ptr()), vld1q_s32(shifts.as_ptr().add(4))];
        let mut store = |a0: int32x4_t, a1: int32x4_t, s: usize| {
            let v = vqmovn_high_s32(vqmovn_s32(vqrshlq_s32(a0, sh[0])), vqrshlq_s32(a1, sh[1]));
            vst1q_s16(out.as_mut_ptr().add(s).cast(), v);
        };
        let full = batch / 4 * 4;
        for s in (0..full).step_by(4) {
            let x = parts.map(|(p, src)| (p, core::array::from_fn(|i| src.as_ptr().add((s + i) * p.in_pad))));
            let low = block4::<EXTREMES, 4, 2>(x, 0);
            let high = block4::<EXTREMES, 4, 2>(x, 4);
            for i in 0..4 {
                store(low[i], high[i], s + i);
            }
        }
        for s in full..batch {
            let x = parts.map(|(p, src)| (p, [src.as_ptr().add(s * p.in_pad)]));
            let ([low], [high]) = (block4::<EXTREMES, 1, 2>(x, 0), block4::<EXTREMES, 1, 2>(x, 4));
            store(low, high, s);
        }
    }
}

/// # Safety
///
/// Buffers must hold `batch` rows.
#[target_feature(enable = "neon")]
pub(super) unsafe fn hidden(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    // SAFETY: as required.
    unsafe {
        if p.extremes {
            hidden_with::<true>(p, shift, src, batch, dst);
        } else {
            hidden_with::<false>(p, shift, src, batch, dst);
        }
    }
}

/// # Safety
///
/// As [`hidden`]; without `EXTREMES` no weight may be −128.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn hidden_with<const EXTREMES: bool>(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    assert!(src.len() >= batch * p.in_pad && dst.len() >= batch * p.out_pad);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let sh = vdupq_n_s32(-i32::from(shift));
    let zero8 = vdup_n_s8(0);
    let full = batch / 4 * 4;
    // SAFETY: `src` has `batch * in_pad` readable bytes and `dst` has
    // `batch * out_pad` writable bytes.
    unsafe {
        for s in (0..full).step_by(4) {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i8, 4, _>(|i| dst_ptr.add((s + i) * p.out_pad));
            for o4 in (0..p.out_pad).step_by(4) {
                let acc = block4::<EXTREMES, 4, 1>([(p, x)], o4);
                for (i, a) in acc.into_iter().enumerate() {
                    requantize4_ptr(a, sh, zero8, y[i].add(o4));
                }
            }
        }
        for s in full..batch {
            let x = src_ptr.add(s * p.in_pad);
            let y = dst_ptr.add(s * p.out_pad);
            for o4 in (0..p.out_pad).step_by(4) {
                let [acc] = block4::<EXTREMES, 1, 1>([(p, [x])], o4);
                requantize4_ptr(acc, sh, zero8, y.add(o4));
            }
        }
    }
}

/// # Safety
///
/// Buffers must hold `batch` rows.
#[target_feature(enable = "neon")]
pub(super) unsafe fn linear(p: &Packed, outputs: usize, src: &[i8], batch: usize, out: &mut [i32]) {
    // SAFETY: as required.
    unsafe {
        if p.extremes {
            linear_with::<true>(p, outputs, src, batch, out);
        } else {
            linear_with::<false>(p, outputs, src, batch, out);
        }
    }
}

/// # Safety
///
/// As [`linear`]; without `EXTREMES` no weight may be −128.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn linear_with<const EXTREMES: bool>(p: &Packed, outputs: usize, src: &[i8], batch: usize, out: &mut [i32]) {
    assert!(src.len() >= batch * p.in_pad && out.len() >= batch * outputs);
    let src_ptr = src.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let full = batch / 4 * 4;
    // SAFETY: `src` has `batch * in_pad` readable bytes and `out` has
    // `batch * outputs` writable `i32`s.
    unsafe {
        for s in (0..full).step_by(4) {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i32, 4, _>(|i| out_ptr.add((s + i) * outputs));
            for o4 in (0..outputs).step_by(4) {
                let n = (outputs - o4).min(4);
                let acc = block4::<EXTREMES, 4, 1>([(p, x)], o4);
                for (i, a) in acc.into_iter().enumerate() {
                    store_linear4_ptr(a, y[i].add(o4), n);
                }
            }
        }
        for s in full..batch {
            let x = src_ptr.add(s * p.in_pad);
            let y = out_ptr.add(s * outputs);
            for o4 in (0..outputs).step_by(4) {
                let n = (outputs - o4).min(4);
                let [acc] = block4::<EXTREMES, 1, 1>([(p, [x])], o4);
                store_linear4_ptr(acc, y.add(o4), n);
            }
        }
    }
}
