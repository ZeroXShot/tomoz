//! WebAssembly SIMD128 kernel.
//!
//! Inputs are widened to 16-bit pairs via `i16x8.extend_{low,high}_i8x16_s`,
//! then `i32x4.dot_i16x8_s` multiplies a broadcast pair of 16-bit inputs with
//! the weights of four outputs and sums each pair into a 32-bit lane. Four
//! samples × eight outputs are accumulated together so each weight vector is
//! loaded once via `v128.load` and eight independent accumulator chains hide
//! instruction latency.
#![allow(unsafe_code)]

use core::arch::wasm32::*;

use super::Packed;
use crate::MAX_WIDTH;

const MAX_PAIRS: usize = MAX_WIDTH / 2;

/// Widens `x` (`in_pad` bytes, multiple of 16) into `in_pad / 2` packed
/// little-endian `(i16, i16)` pairs stored as `i32`.
#[inline]
fn widen_pairs(x: &[i8], out: &mut [i32; MAX_PAIRS]) {
    debug_assert!(x.len() <= MAX_WIDTH && x.len().is_multiple_of(16));
    let chunks = x.len().min(MAX_WIDTH) / 16;
    // SAFETY: `chunks * 16 <= x.len()` and `chunks * 16 <= MAX_WIDTH`, so
    // `chunks * 8 <= MAX_PAIRS` (`v128` holds 4 `i32`s = 8 `i16`s).
    unsafe {
        let src = x.as_ptr();
        let dst = out.as_mut_ptr();
        for g in 0..chunks {
            let xv = v128_load(src.add(g * 16).cast());
            v128_store(dst.add(g * 8).cast(), i16x8_extend_low_i8x16(xv));
            v128_store(dst.add(g * 8 + 4).cast(), i16x8_extend_high_i8x16(xv));
        }
    }
}

/// Accumulators of the 4 outputs starting at `o4` for one sample.
#[inline]
fn block4(p: &Packed, o4: usize, x: &[i32]) -> v128 {
    let pairs = p.in_pad / 2;
    let w = &p.w16[o4 * p.in_pad..(o4 + 4) * p.in_pad];
    let bias = &p.bias[o4..o4 + 4];
    // SAFETY: `bias` has 4 `i32`s, `w` has `pairs * 8` `i16`s (`pairs` `v128`s).
    unsafe {
        let mut acc = v128_load(bias.as_ptr().cast());
        let wp = w.as_ptr();
        for (k, &pair) in x[..pairs].iter().enumerate() {
            let wv = v128_load(wp.add(k * 8).cast());
            acc = i32x4_add(acc, i32x4_dot_i16x8(wv, i32x4_splat(pair)));
        }
        acc
    }
}

/// Accumulators of the 4 outputs starting at `o4` for 4 samples at once.
#[inline]
fn block4_4(p: &Packed, o4: usize, x: [&[i32]; 4]) -> [v128; 4] {
    let pairs = p.in_pad / 2;
    let w = &p.w16[o4 * p.in_pad..(o4 + 4) * p.in_pad];
    let bias = &p.bias[o4..o4 + 4];
    // SAFETY: `bias` has 4 `i32`s, `w` has `pairs * 8` `i16`s.
    unsafe {
        let b = v128_load(bias.as_ptr().cast());
        let (mut a0, mut a1, mut a2, mut a3) = (b, b, b, b);
        let wp = w.as_ptr();
        let [x0, x1, x2, x3] = x;
        for (k, (((&v0, &v1), &v2), &v3)) in x0[..pairs].iter().zip(x1).zip(x2).zip(x3).enumerate() {
            let wv = v128_load(wp.add(k * 8).cast());
            a0 = i32x4_add(a0, i32x4_dot_i16x8(wv, i32x4_splat(v0)));
            a1 = i32x4_add(a1, i32x4_dot_i16x8(wv, i32x4_splat(v1)));
            a2 = i32x4_add(a2, i32x4_dot_i16x8(wv, i32x4_splat(v2)));
            a3 = i32x4_add(a3, i32x4_dot_i16x8(wv, i32x4_splat(v3)));
        }
        [a0, a1, a2, a3]
    }
}

/// Accumulators of the 8 outputs starting at `o8` for 4 samples at once:
/// `[sample][half of 4 outputs]`.
#[inline]
fn block8_4(p: &Packed, o8: usize, x: [&[i32]; 4]) -> [[v128; 2]; 4] {
    let pairs = p.in_pad / 2;
    let w0 = &p.w16[o8 * p.in_pad..(o8 + 4) * p.in_pad];
    let w1 = &p.w16[(o8 + 4) * p.in_pad..(o8 + 8) * p.in_pad];
    let b0 = &p.bias[o8..o8 + 4];
    let b1 = &p.bias[o8 + 4..o8 + 8];
    // SAFETY: `b0`/`b1` hold 4 `i32`s each; `w0`/`w1` hold `pairs * 8` `i16`s each.
    unsafe {
        let bv0 = v128_load(b0.as_ptr().cast());
        let bv1 = v128_load(b1.as_ptr().cast());
        let (mut a00, mut a10, mut a20, mut a30) = (bv0, bv0, bv0, bv0);
        let (mut a01, mut a11, mut a21, mut a31) = (bv1, bv1, bv1, bv1);
        let (wp0, wp1) = (w0.as_ptr(), w1.as_ptr());
        let [x0, x1, x2, x3] = x;
        for (k, (((&v0, &v1), &v2), &v3)) in x0[..pairs].iter().zip(x1).zip(x2).zip(x3).enumerate() {
            let wv0 = v128_load(wp0.add(k * 8).cast());
            let wv1 = v128_load(wp1.add(k * 8).cast());
            let p0 = i32x4_splat(v0);
            let p1 = i32x4_splat(v1);
            let p2 = i32x4_splat(v2);
            let p3 = i32x4_splat(v3);
            a00 = i32x4_add(a00, i32x4_dot_i16x8(wv0, p0));
            a10 = i32x4_add(a10, i32x4_dot_i16x8(wv0, p1));
            a20 = i32x4_add(a20, i32x4_dot_i16x8(wv0, p2));
            a30 = i32x4_add(a30, i32x4_dot_i16x8(wv0, p3));
            a01 = i32x4_add(a01, i32x4_dot_i16x8(wv1, p0));
            a11 = i32x4_add(a11, i32x4_dot_i16x8(wv1, p1));
            a21 = i32x4_add(a21, i32x4_dot_i16x8(wv1, p2));
            a31 = i32x4_add(a31, i32x4_dot_i16x8(wv1, p3));
        }
        [[a00, a01], [a10, a11], [a20, a21], [a30, a31]]
    }
}

/// Requantises 16 accumulators of one sample into 16 bytes in `[0, 127]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn requantize16(a0: v128, a1: v128, a2: v128, a3: v128, round: v128, shift: u32, zero: v128, out: &mut [i8]) {
    let out: &mut [i8; 16] = (&mut out[..16]).try_into().expect("16 outputs");
    let v0 = i32x4_shr(i32x4_add(a0, round), shift);
    let v1 = i32x4_shr(i32x4_add(a1, round), shift);
    let v2 = i32x4_shr(i32x4_add(a2, round), shift);
    let v3 = i32x4_shr(i32x4_add(a3, round), shift);
    let q0 = i16x8_narrow_i32x4(v0, v1);
    let q1 = i16x8_narrow_i32x4(v2, v3);
    let bytes = i8x16_max(i8x16_narrow_i16x8(q0, q1), zero);
    // SAFETY: `out` is 16 writable bytes.
    unsafe { v128_store(out.as_mut_ptr().cast(), bytes) };
}

#[inline]
fn store_linear4(acc: v128, out: &mut [i32]) {
    if out.len() >= 4 {
        // SAFETY: `out` holds at least 4 writable `i32`s.
        unsafe { v128_store(out.as_mut_ptr().cast(), acc) };
    } else {
        let mut buf = [0i32; 4];
        // SAFETY: `buf` holds 4 writable `i32`s.
        unsafe { v128_store(buf.as_mut_ptr().cast(), acc) };
        out.copy_from_slice(&buf[..out.len()]);
    }
}

#[inline]
fn store_linear8(a0: v128, a1: v128, out: &mut [i32]) {
    if out.len() >= 8 {
        // SAFETY: `out` holds at least 8 writable `i32`s.
        unsafe {
            v128_store(out.as_mut_ptr().cast(), a0);
            v128_store(out.as_mut_ptr().add(4).cast(), a1);
        }
    } else if out.len() >= 4 {
        // SAFETY: `out` holds at least 4 writable `i32`s; tail is copied safely.
        unsafe { v128_store(out.as_mut_ptr().cast(), a0) };
        store_linear4(a1, &mut out[4..]);
    } else {
        store_linear4(a0, out);
    }
}

pub(super) fn hidden(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    assert!(src.len() >= batch * p.in_pad && dst.len() >= batch * p.out_pad);
    let round = i32x4_splat(if shift == 0 { 0 } else { 1 << (shift - 1) });
    let sh = u32::from(shift);
    let zero = i8x16_splat(0);
    let mut xbuf = [[0i32; MAX_PAIRS]; 4];
    let full = batch / 4 * 4;
    for s in (0..full).step_by(4) {
        for (i, buf) in xbuf.iter_mut().enumerate() {
            widen_pairs(&src[(s + i) * p.in_pad..(s + i + 1) * p.in_pad], buf);
        }
        let x = [&xbuf[0][..], &xbuf[1][..], &xbuf[2][..], &xbuf[3][..]];
        for o16 in (0..p.out_pad).step_by(16) {
            let lo = block8_4(p, o16, x);
            let hi = block8_4(p, o16 + 8, x);
            for i in 0..4 {
                let row = (s + i) * p.out_pad + o16;
                requantize16(lo[i][0], lo[i][1], hi[i][0], hi[i][1], round, sh, zero, &mut dst[row..row + 16]);
            }
        }
    }
    for s in full..batch {
        widen_pairs(&src[s * p.in_pad..(s + 1) * p.in_pad], &mut xbuf[0]);
        let y = &mut dst[s * p.out_pad..(s + 1) * p.out_pad];
        for o16 in (0..p.out_pad).step_by(16) {
            let a0 = block4(p, o16, &xbuf[0]);
            let a1 = block4(p, o16 + 4, &xbuf[0]);
            let a2 = block4(p, o16 + 8, &xbuf[0]);
            let a3 = block4(p, o16 + 12, &xbuf[0]);
            requantize16(a0, a1, a2, a3, round, sh, zero, &mut y[o16..o16 + 16]);
        }
    }
}

pub(super) fn linear(p: &Packed, outputs: usize, src: &[i8], batch: usize, out: &mut [i32]) {
    assert!(src.len() >= batch * p.in_pad && out.len() >= batch * outputs);
    let mut xbuf = [[0i32; MAX_PAIRS]; 4];
    let full = batch / 4 * 4;
    for s in (0..full).step_by(4) {
        for (i, buf) in xbuf.iter_mut().enumerate() {
            widen_pairs(&src[(s + i) * p.in_pad..(s + i + 1) * p.in_pad], buf);
        }
        let x = [&xbuf[0][..], &xbuf[1][..], &xbuf[2][..], &xbuf[3][..]];
        let mut o = 0;
        while o + 8 <= p.out_pad && o < outputs {
            if outputs - o <= 4 {
                let acc = block4_4(p, o, x);
                for (i, a) in acc.into_iter().enumerate() {
                    let row = (s + i) * outputs;
                    store_linear4(a, &mut out[row + o..row + outputs]);
                }
                break;
            }
            let acc = block8_4(p, o, x);
            for (i, [a0, a1]) in acc.into_iter().enumerate() {
                let row = (s + i) * outputs;
                store_linear8(a0, a1, &mut out[row + o..row + outputs]);
            }
            o += 8;
        }
    }
    for s in full..batch {
        widen_pairs(&src[s * p.in_pad..(s + 1) * p.in_pad], &mut xbuf[0]);
        let y = &mut out[s * outputs..(s + 1) * outputs];
        for o4 in (0..outputs).step_by(4) {
            store_linear4(block4(p, o4, &xbuf[0]), &mut y[o4..]);
        }
    }
}
