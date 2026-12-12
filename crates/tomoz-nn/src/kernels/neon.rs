//! AArch64 Advanced SIMD kernels.
//!
//! `*_dot` use the 8-bit dot-product extension (SDOT): eight samples × eight
//! outputs are accumulated together in 16 independent `int32x4_t` chains so
//! each weight vector serves eight samples and both ASIMD pipes stay saturated
//! with zero SDOT latency stalls. The baseline NEON kernels use 8×8→16
//! widening multiplies (`vmull_s8`) with pairwise accumulation into 32-bit
//! lanes (`vpadalq_s16`), batched across four samples at once.
#![allow(unsafe_code)]

use core::arch::aarch64::*;

use super::Packed;

/// Accumulators of the 8 outputs starting at `o8` for one sample.
///
/// # Safety
///
/// `x` must point to `p.in_pad` readable bytes, `o8 + 8 <= p.out_pad`, and
/// the CPU must support the dot-product extension.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn block8_dot1(p: &Packed, o8: usize, x: *const i8) -> [int32x4_t; 2] {
    // SAFETY: `o8 + 8 <= out_pad` and this block spans `8 * in_pad` bytes in
    // `w8`; `x` is valid for `in_pad` bytes, read 16 at a time.
    unsafe {
        let mut a0 = vld1q_s32(p.bias.as_ptr().add(o8));
        let mut a1 = vld1q_s32(p.bias.as_ptr().add(o8 + 4));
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

/// Accumulators of the 8 outputs starting at `o8` for 4 samples:
/// `[sample][half of 4 outputs]`.
///
/// # Safety
///
/// Each `x[i]` must point to `p.in_pad` readable bytes, `o8 + 8 <= p.out_pad`,
/// and the CPU must support the dot-product extension.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn block8_dot4(p: &Packed, o8: usize, x: [*const i8; 4]) -> [[int32x4_t; 2]; 4] {
    // SAFETY: `o8 + 8 <= out_pad` and this block spans `8 * in_pad` bytes in
    // `w8`; each `x[s]` is valid for `in_pad` bytes.
    unsafe {
        let b0 = vld1q_s32(p.bias.as_ptr().add(o8));
        let b1 = vld1q_s32(p.bias.as_ptr().add(o8 + 4));
        let (mut a00, mut a10, mut a20, mut a30) = (b0, b0, b0, b0);
        let (mut a01, mut a11, mut a21, mut a31) = (b1, b1, b1, b1);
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

/// Accumulators of the 8 outputs starting at `o8` for 8 samples:
/// `[sample][half of 4 outputs]`.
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
unsafe fn block8_dot8(p: &Packed, o8: usize, x: [*const i8; 8]) -> [[int32x4_t; 2]; 8] {
    // SAFETY: `o8 + 8 <= out_pad` and this block spans `8 * in_pad` bytes in
    // `w8`; each `x[s]` is valid for `in_pad` bytes.
    unsafe {
        let b0 = vld1q_s32(p.bias.as_ptr().add(o8));
        let b1 = vld1q_s32(p.bias.as_ptr().add(o8 + 4));
        let mut a0 = [b0; 8];
        let mut a1 = [b1; 8];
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

/// Requantises 8 accumulators of one sample into 8 bytes in `[0, 127]`.
///
/// A negative count makes `vrshlq_s32` a rounding right shift; the saturating
/// narrowings clamp to `i16` and then `i8`, and the final maximum with zero
/// completes the clamp to `[0, 127]`. Accumulators are bounded by 2^30, so no
/// step saturates prematurely and the result equals the scalar definition.
///
/// # Safety
///
/// `out` must be valid for 8 writable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn requantize8_ptr(a0: int32x4_t, a1: int32x4_t, sh: int32x4_t, zero: int8x8_t, out: *mut i8) {
    let q16 = vcombine_s16(vqmovn_s32(vrshlq_s32(a0, sh)), vqmovn_s32(vrshlq_s32(a1, sh)));
    let v = vmax_s8(vqmovn_s16(q16), zero);
    // SAFETY: caller guarantees `out` has 8 writable bytes.
    unsafe { vst1_s8(out, v) };
}

/// Requantises 8 accumulators each for two samples, sharing the 128-bit
/// narrow-to-i8 and clamp-to-zero instructions.
///
/// # Safety
///
/// `out0` and `out1` must each be valid for 8 writable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn requantize8x2_ptr(
    a0: [int32x4_t; 2],
    a1: [int32x4_t; 2],
    sh: int32x4_t,
    zero: int8x16_t,
    out0: *mut i8,
    out1: *mut i8,
) {
    let q0 = vcombine_s16(vqmovn_s32(vrshlq_s32(a0[0], sh)), vqmovn_s32(vrshlq_s32(a0[1], sh)));
    let q1 = vcombine_s16(vqmovn_s32(vrshlq_s32(a1[0], sh)), vqmovn_s32(vrshlq_s32(a1[1], sh)));
    let v = vmaxq_s8(vcombine_s8(vqmovn_s16(q0), vqmovn_s16(q1)), zero);
    // SAFETY: caller guarantees `out0` and `out1` each have 8 writable bytes.
    unsafe {
        vst1_s8(out0, vget_low_s8(v));
        vst1_s8(out1, vget_high_s8(v));
    }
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

/// Accumulators of the 4 outputs starting at `o4` for one sample, using
/// baseline NEON 8×8→16 widening multiplies + pairwise 16→32 accumulation.
///
/// # Safety
///
/// `x` must point to `p.in_pad` readable bytes and `o4 + 4 <= p.out_pad`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn block4_neon1(p: &Packed, o4: usize, x: *const i8) -> int32x4_t {
    // SAFETY: `o4 + 4 <= out_pad` and `w8` holds `4 * in_pad` bytes for this
    // block; `x` is valid for `in_pad` bytes.
    unsafe {
        let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
        let mut w = p.w8.as_ptr().add(o4 * p.in_pad);
        for g16 in 0..p.in_pad / 16 {
            let xv = vld1q_s8(x.add(g16 * 16));
            let (xlo, xhi) = (vget_low_s8(xv), vget_high_s8(xv));
            let w0 = vld1q_s8(w);
            let w1 = vld1q_s8(w.add(16));
            let w2 = vld1q_s8(w.add(32));
            let w3 = vld1q_s8(w.add(48));
            w = w.add(64);
            a0 = vpadalq_s16(a0, vmull_s8(xlo, vget_low_s8(w0)));
            a0 = vpadalq_s16(a0, vmull_s8(xhi, vget_high_s8(w0)));
            a1 = vpadalq_s16(a1, vmull_s8(xlo, vget_low_s8(w1)));
            a1 = vpadalq_s16(a1, vmull_s8(xhi, vget_high_s8(w1)));
            a2 = vpadalq_s16(a2, vmull_s8(xlo, vget_low_s8(w2)));
            a2 = vpadalq_s16(a2, vmull_s8(xhi, vget_high_s8(w2)));
            a3 = vpadalq_s16(a3, vmull_s8(xlo, vget_low_s8(w3)));
            a3 = vpadalq_s16(a3, vmull_s8(xhi, vget_high_s8(w3)));
        }
        let sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        vaddq_s32(vld1q_s32(p.bias.as_ptr().add(o4)), sums)
    }
}

/// Accumulators of the 4 outputs starting at `o4` for 4 samples using baseline
/// NEON widening multiplies.
///
/// # Safety
///
/// Each `x[s]` must point to `p.in_pad` readable bytes and `o4 + 4 <= p.out_pad`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn block4_neon4(p: &Packed, o4: usize, x: [*const i8; 4]) -> [int32x4_t; 4] {
    // SAFETY: `o4 + 4 <= out_pad` and `w8` holds `4 * in_pad` bytes for this
    // block; each `x[s]` is valid for `in_pad` bytes.
    unsafe {
        let mut a = [[vdupq_n_s32(0); 4]; 4];
        let mut w = p.w8.as_ptr().add(o4 * p.in_pad);
        for g16 in 0..p.in_pad / 16 {
            let off = g16 * 16;
            let xv =
                [vld1q_s8(x[0].add(off)), vld1q_s8(x[1].add(off)), vld1q_s8(x[2].add(off)), vld1q_s8(x[3].add(off))];
            for ao in &mut a {
                let wv = vld1q_s8(w);
                w = w.add(16);
                let (wlo, whi) = (vget_low_s8(wv), vget_high_s8(wv));
                for (acc, &x_s) in ao.iter_mut().zip(&xv) {
                    *acc = vpadalq_s16(*acc, vmull_s8(vget_low_s8(x_s), wlo));
                    *acc = vpadalq_s16(*acc, vmull_s8(vget_high_s8(x_s), whi));
                }
            }
        }
        let bias = vld1q_s32(p.bias.as_ptr().add(o4));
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
    assert!(src.len() >= batch * p.in_pad && dst.len() >= batch * p.out_pad);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let sh = vdupq_n_s32(-i32::from(shift));
    let zero16 = vdupq_n_s8(0);
    let zero8 = vdup_n_s8(0);
    let full8 = batch / 8 * 8;
    // SAFETY: `src` has `batch * in_pad` readable bytes, `dst` has
    // `batch * out_pad` writable bytes, and `out_pad` is a multiple of 16.
    unsafe {
        for s in (0..full8).step_by(8) {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i8, 8, _>(|i| dst_ptr.add((s + i) * p.out_pad));
            for o8 in (0..p.out_pad).step_by(8) {
                let acc = block8_dot8(p, o8, x);
                requantize8x2_ptr(acc[0], acc[1], sh, zero16, y[0].add(o8), y[1].add(o8));
                requantize8x2_ptr(acc[2], acc[3], sh, zero16, y[2].add(o8), y[3].add(o8));
                requantize8x2_ptr(acc[4], acc[5], sh, zero16, y[4].add(o8), y[5].add(o8));
                requantize8x2_ptr(acc[6], acc[7], sh, zero16, y[6].add(o8), y[7].add(o8));
            }
        }
        let mut s = full8;
        if batch - s >= 4 {
            let x = core::array::from_fn(|i| src_ptr.add((s + i) * p.in_pad));
            let y = core::array::from_fn::<*mut i8, 4, _>(|i| dst_ptr.add((s + i) * p.out_pad));
            for o8 in (0..p.out_pad).step_by(8) {
                let acc = block8_dot4(p, o8, x);
                requantize8x2_ptr(acc[0], acc[1], sh, zero16, y[0].add(o8), y[1].add(o8));
                requantize8x2_ptr(acc[2], acc[3], sh, zero16, y[2].add(o8), y[3].add(o8));
            }
            s += 4;
        }
        for s in s..batch {
            let x = src_ptr.add(s * p.in_pad);
            let y = dst_ptr.add(s * p.out_pad);
            for o8 in (0..p.out_pad).step_by(8) {
                let [a0, a1] = block8_dot1(p, o8, x);
                requantize8_ptr(a0, a1, sh, zero8, y.add(o8));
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
                let acc = block8_dot8(p, o8, x);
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
                let acc = block8_dot4(p, o8, x);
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
                let [a0, a1] = block8_dot1(p, o8, x);
                store_linear8_ptr(a0, a1, y.add(o8), n);
            }
        }
    }
}

/// # Safety
///
/// Buffers must hold `batch` rows.
#[target_feature(enable = "neon")]
pub(super) unsafe fn hidden(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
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
                let acc = block4_neon4(p, o4, x);
                for (i, a) in acc.into_iter().enumerate() {
                    requantize4_ptr(a, sh, zero8, y[i].add(o4));
                }
            }
        }
        for s in full..batch {
            let x = src_ptr.add(s * p.in_pad);
            let y = dst_ptr.add(s * p.out_pad);
            for o4 in (0..p.out_pad).step_by(4) {
                let acc = block4_neon1(p, o4, x);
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
                let acc = block4_neon4(p, o4, x);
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
                let acc = block4_neon1(p, o4, x);
                store_linear4_ptr(acc, y.add(o4), n);
            }
        }
    }
}
