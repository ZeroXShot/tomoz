//! WebAssembly SIMD128 kernels.
//!
//! Four samples × eight outputs are accumulated together, so that each vector
//! of weights is loaded once and eight independent accumulators hide the
//! latency of the additions. There are two ways to multiply:
//!
//! * [`Pairs`] widens weights and inputs to 16 bits and multiplies with
//!   `i32x4.dot_i16x8_s`, a single instruction of x86 processors that takes
//!   three elsewhere;
//! * [`Quads`] multiplies 8-bit values into 16 bits, where two products fit,
//!   and adds pairs of sums to 32 bits. Arm processors have instructions for
//!   all three steps, and x86 ones for none.
//!
//! Both give the same results; [`x86_host`] tells which one to use.
#![allow(unsafe_code)]

use core::arch::wasm32::*;

use super::Packed;
use crate::{MAX_WIDTH, OUTPUTS, Shifts};

const MAX_PAIRS: usize = MAX_WIDTH / 2;

/// Samples evaluated together.
const SAMPLES: usize = 4;

/// Accumulators of 8 outputs of a sample, in halves.
type Outputs8 = [v128; 2];

/// Whether the module runs on an x86 processor: only those set the sign of the
/// NaNs that they make.
pub(super) fn x86_host() -> bool {
    let infinity = core::hint::black_box(f32::INFINITY);
    (infinity + core::hint::black_box(f32::NEG_INFINITY)).is_sign_negative()
}

/// A way to multiply a layer by samples.
trait Multiply {
    /// Inputs of a sample as the products read them.
    type Row;

    const EMPTY: Self::Row;

    /// Prepares the `x.len()` inputs (a multiple of 16) of a sample.
    fn prepare(x: &[i8], row: &mut Self::Row);
}

/// Adds what the inputs of `N` samples give to 8 outputs. Implemented for one
/// and [`SAMPLES`] samples, without loops over them: compilers would move
/// parts of the multiplications out of such loops, and the instructions that
/// multiply 8-bit values would be lost.
trait Add<const N: usize>: Multiply {
    /// Adds to `acc` what `rows` give to the outputs starting at `o8`.
    fn add(p: &Packed, o8: usize, rows: &[Self::Row; N], acc: [Outputs8; N]) -> [Outputs8; N];
}

#[inline(always)]
fn load(src: &[i8; 16]) -> v128 {
    // SAFETY: there are 16 bytes to read.
    unsafe { v128_load(src.as_ptr().cast()) }
}

/// 16-bit products of pairs of inputs. The weights are blocks of 4 outputs × 2
/// inputs.
struct Pairs;

impl Multiply for Pairs {
    /// Two 16-bit inputs in every value.
    type Row = [i32; MAX_PAIRS];

    const EMPTY: Self::Row = [0; MAX_PAIRS];

    #[inline]
    fn prepare(x: &[i8], row: &mut Self::Row) {
        for (src, dst) in x.as_chunks::<16>().0.iter().zip(row.as_chunks_mut::<8>().0) {
            let v = load(src);
            // SAFETY: `dst` has room for the 32 bytes that are written.
            unsafe {
                v128_store(dst.as_mut_ptr().cast(), i16x8_extend_low_i8x16(v));
                v128_store(dst.as_mut_ptr().add(4).cast(), i16x8_extend_high_i8x16(v));
            }
        }
    }
}

macro_rules! add_pairs {
    ($n:tt: $($i:tt $acc:ident)*) => {
        impl Add<$n> for Pairs {
            #[inline(always)]
            fn add(p: &Packed, o8: usize, rows: &[Self::Row; $n], acc: [Outputs8; $n]) -> [Outputs8; $n] {
                let (low, high) = p.w16[o8 * p.in_pad..(o8 + 8) * p.in_pad].split_at(4 * p.in_pad);
                let weights = low.as_chunks::<8>().0.iter().zip(high.as_chunks::<8>().0);
                let [$(mut $acc),*] = acc;
                for (k, (low, high)) in weights.enumerate().take(MAX_PAIRS) {
                    // SAFETY: both have the 16 bytes that are read.
                    let (low, high) = unsafe { (v128_load(low.as_ptr().cast()), v128_load(high.as_ptr().cast())) };
                    $(
                        let x = i32x4_splat(rows[$i][k]);
                        $acc[0] = i32x4_add($acc[0], i32x4_dot_i16x8(low, x));
                        $acc[1] = i32x4_add($acc[1], i32x4_dot_i16x8(high, x));
                    )*
                }
                [$($acc),*]
            }
        }
    };
}

add_pairs!(1: 0 a);
add_pairs!(4: 0 a 1 b 2 c 3 d);

/// 8-bit products of groups of four inputs. The weights are blocks of 8
/// outputs × 2 inputs.
struct Quads;

impl Multiply for Quads {
    /// The inputs as they are.
    type Row = [v128; MAX_WIDTH / 16];

    const EMPTY: Self::Row = [i8x16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0); MAX_WIDTH / 16];

    #[inline]
    fn prepare(x: &[i8], row: &mut Self::Row) {
        row.iter_mut().zip(x.as_chunks().0).for_each(|(dst, src)| *dst = load(src));
    }
}

impl Quads {
    /// Adds the products of the pairs `A` and `B` of the inputs `x` with their
    /// weights.
    #[inline(always)]
    fn group<const A: usize, const B: usize>([low, high]: Outputs8, a: v128, b: v128, x: v128) -> Outputs8 {
        let xa = i16x8_shuffle::<A, A, A, A, A, A, A, A>(x, x);
        let xb = i16x8_shuffle::<B, B, B, B, B, B, B, B>(x, x);
        let l = i16x8_add(i16x8_extmul_low_i8x16(a, xa), i16x8_extmul_low_i8x16(b, xb));
        let h = i16x8_add(i16x8_extmul_high_i8x16(a, xa), i16x8_extmul_high_i8x16(b, xb));
        [i32x4_add(low, i32x4_extadd_pairwise_i16x8(l)), i32x4_add(high, i32x4_extadd_pairwise_i16x8(h))]
    }
}

macro_rules! add_quads {
    ($n:tt: $($i:tt $acc:ident)*) => {
        impl Add<$n> for Quads {
            #[inline(always)]
            fn add(p: &Packed, o8: usize, rows: &[Self::Row; $n], acc: [Outputs8; $n]) -> [Outputs8; $n] {
                let weights = p.w8[o8 * p.in_pad..(o8 + 8) * p.in_pad].as_chunks::<16>().0;
                let [$(mut $acc),*] = acc;
                for (g, w) in weights.as_chunks::<8>().0.iter().enumerate().take(MAX_WIDTH / 16) {
                    let (u, v) = (load(&w[0]), load(&w[1]));
                    $($acc = Self::group::<0, 1>($acc, u, v, rows[$i][g]);)*
                    let (u, v) = (load(&w[2]), load(&w[3]));
                    $($acc = Self::group::<2, 3>($acc, u, v, rows[$i][g]);)*
                    let (u, v) = (load(&w[4]), load(&w[5]));
                    $($acc = Self::group::<4, 5>($acc, u, v, rows[$i][g]);)*
                    let (u, v) = (load(&w[6]), load(&w[7]));
                    $($acc = Self::group::<6, 7>($acc, u, v, rows[$i][g]);)*
                }
                [$($acc),*]
            }
        }
    };
}

add_quads!(1: 0 a);
add_quads!(4: 0 a 1 b 2 c 3 d);

/// Biases of the 8 outputs starting at `o8`.
#[inline]
fn bias(p: &Packed, o8: usize) -> Outputs8 {
    let bias: &[i32; 8] = p.bias[o8..].first_chunk().expect("whole block of outputs");
    // SAFETY: `bias` has 8 values.
    unsafe { [v128_load(bias.as_ptr().cast()), v128_load(bias.as_ptr().add(4).cast())] }
}

/// Requantises 16 accumulators of one sample into 16 bytes in `[0, 127]`.
#[inline]
fn requantize16([a0, a1]: Outputs8, [a2, a3]: Outputs8, round: v128, shift: u32, out: &mut [i8; 16]) {
    let scaled = |a| i32x4_shr(i32x4_add(a, round), shift);
    let q0 = i16x8_narrow_i32x4(scaled(a0), scaled(a1));
    let q1 = i16x8_narrow_i32x4(scaled(a2), scaled(a3));
    let bytes = i8x16_max(i8x16_narrow_i16x8(q0, q1), i8x16_splat(0));
    // SAFETY: `out` is 16 writable bytes.
    unsafe { v128_store(out.as_mut_ptr().cast(), bytes) };
}

#[inline]
fn store8([a0, a1]: Outputs8, out: &mut [i32; 8]) {
    // SAFETY: `out` has room for 8 values.
    unsafe {
        v128_store(out.as_mut_ptr().cast(), a0);
        v128_store(out.as_mut_ptr().add(4).cast(), a1);
    }
}

/// Hidden layer of `N` samples.
#[inline]
fn hidden_rows<M: Add<N>, const N: usize>(p: &Packed, shift: u8, src: &[i8], dst: &mut [i8], rows: &mut [M::Row; N]) {
    let round = i32x4_splat(if shift == 0 { 0 } else { 1 << (shift - 1) });
    rows.iter_mut().zip(src.chunks_exact(p.in_pad)).for_each(|(row, x)| M::prepare(x, row));
    for o16 in (0..p.out_pad).step_by(16) {
        let low = M::add(p, o16, rows, [bias(p, o16); N]);
        let high = M::add(p, o16 + 8, rows, [bias(p, o16 + 8); N]);
        for (i, dst) in dst.chunks_exact_mut(p.out_pad).enumerate().take(N) {
            let dst = dst[o16..].first_chunk_mut().expect("whole block of outputs");
            requantize16(low[i], high[i], round, shift.into(), dst);
        }
    }
}

fn hidden_with<M: Add<1> + Add<SAMPLES>>(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    let mut rows = [M::EMPTY; SAMPLES];
    let mut src = src[..batch * p.in_pad].chunks_exact(SAMPLES * p.in_pad);
    let mut dst = dst[..batch * p.out_pad].chunks_exact_mut(SAMPLES * p.out_pad);
    for (src, dst) in (&mut src).zip(&mut dst) {
        hidden_rows::<M, SAMPLES>(p, shift, src, dst, &mut rows);
    }
    let rest = src.remainder().chunks_exact(p.in_pad).zip(dst.into_remainder().chunks_exact_mut(p.out_pad));
    let mut rows = [M::EMPTY];
    rest.for_each(|(src, dst)| hidden_rows::<M, 1>(p, shift, src, dst, &mut rows));
}

pub(super) fn hidden(p: &Packed, shift: u8, src: &[i8], batch: usize, dst: &mut [i8]) {
    if p.w8.is_empty() {
        hidden_with::<Pairs>(p, shift, src, batch, dst);
    } else {
        hidden_with::<Quads>(p, shift, src, batch, dst);
    }
}

/// Output layer of `N` samples.
#[inline]
fn linear_rows<M: Add<N>, const N: usize>(
    p: &Packed,
    outputs: usize,
    src: &[i8],
    out: &mut [i32],
    rows: &mut [M::Row; N],
) {
    rows.iter_mut().zip(src.chunks_exact(p.in_pad)).for_each(|(row, x)| M::prepare(x, row));
    for o8 in (0..outputs).step_by(8) {
        let acc = M::add(p, o8, rows, [bias(p, o8); N]);
        for (acc, out) in acc.into_iter().zip(out.chunks_exact_mut(outputs)) {
            if let Some(out) = out[o8..].first_chunk_mut() {
                store8(acc, out);
            } else {
                let mut all = [0; 8];
                store8(acc, &mut all);
                out[o8..].iter_mut().zip(all).for_each(|(out, v)| *out = v);
            }
        }
    }
}

fn linear_with<M: Add<1> + Add<SAMPLES>>(p: &Packed, outputs: usize, src: &[i8], batch: usize, out: &mut [i32]) {
    let mut rows = [M::EMPTY; SAMPLES];
    let mut src = src[..batch * p.in_pad].chunks_exact(SAMPLES * p.in_pad);
    let mut out = out[..batch * outputs].chunks_exact_mut(SAMPLES * outputs);
    for (src, out) in (&mut src).zip(&mut out) {
        linear_rows::<M, SAMPLES>(p, outputs, src, out, &mut rows);
    }
    let rest = src.remainder().chunks_exact(p.in_pad).zip(out.into_remainder().chunks_exact_mut(outputs));
    let mut rows = [M::EMPTY];
    rest.for_each(|(src, out)| linear_rows::<M, 1>(p, outputs, src, out, &mut rows));
}

pub(super) fn linear(p: &Packed, outputs: usize, src: &[i8], batch: usize, out: &mut [i32]) {
    if p.w8.is_empty() {
        linear_with::<Pairs>(p, outputs, src, batch, out);
    } else {
        linear_with::<Quads>(p, outputs, src, batch, out);
    }
}

/// [`Shifts`] as the upper halves of 64-bit products.
struct Scales {
    rounding: Outputs8,
    power: Outputs8,
}

impl Scales {
    /// `None` if a shift is not between 2 and 24 bits to the right.
    #[inline]
    fn new(shifts: &Shifts) -> Option<Self> {
        let values = shifts.values();
        if !values.iter().all(|s| (2..=24).contains(s)) {
            return None;
        }
        let vectors = |v: [i32; 8]| [i32x4(v[0], v[1], v[2], v[3]), i32x4(v[4], v[5], v[6], v[7])];
        Some(Self { rounding: vectors(values.map(|s| 1 << (s - 1))), power: vectors(values.map(|s| 1 << (32 - s))) })
    }

    #[inline]
    fn apply(&self, acc: Outputs8, out: &mut [i16; OUTPUTS]) {
        let scaled = |i: usize| {
            let v = i32x4_add(acc[i], self.rounding[i]);
            let (low, high) = (i64x2_extmul_low_i32x4(v, self.power[i]), i64x2_extmul_high_i32x4(v, self.power[i]));
            i32x4_shuffle::<1, 3, 5, 7>(low, high)
        };
        // SAFETY: `out` is 16 writable bytes.
        unsafe { v128_store(out.as_mut_ptr().cast(), i16x8_narrow_i32x4(scaled(0), scaled(1))) };
    }
}

/// Output layer of `N` samples from `parts` of its inputs, scaled.
#[inline]
fn scaled_rows<M: Add<N>, const N: usize>(
    parts: [(&Packed, &[i8]); 2],
    shifts: &Shifts,
    scales: Option<&Scales>,
    out: &mut [[i16; OUTPUTS]],
    rows: &mut [M::Row; N],
) {
    let mut acc = [bias(parts[0].0, 0); N];
    for (p, src) in parts {
        rows.iter_mut().zip(src.chunks_exact(p.in_pad)).for_each(|(row, x)| M::prepare(x, row));
        acc = M::add(p, 0, rows, acc);
    }
    for (acc, out) in acc.into_iter().zip(out) {
        if let Some(scales) = scales {
            scales.apply(acc, out);
        } else {
            let mut all = [0; 8];
            store8(acc, &mut all);
            *out = shifts.apply(&all);
        }
    }
}

fn scaled_with<M: Add<1> + Add<SAMPLES>>(parts: [(&Packed, &[i8]); 2], shifts: &Shifts, out: &mut [[i16; OUTPUTS]]) {
    let scales = Scales::new(shifts);
    let from = |s: usize| parts.map(|(p, src)| (p, &src[s * p.in_pad..]));
    let (fours, rest) = out.as_chunks_mut::<SAMPLES>();
    let whole = fours.len() * SAMPLES;
    let mut rows = [M::EMPTY; SAMPLES];
    for (i, out) in fours.iter_mut().enumerate() {
        scaled_rows::<M, SAMPLES>(from(i * SAMPLES), shifts, scales.as_ref(), out, &mut rows);
    }
    let mut rows = [M::EMPTY];
    for (i, out) in rest.iter_mut().enumerate() {
        scaled_rows::<M, 1>(from(whole + i), shifts, scales.as_ref(), core::slice::from_mut(out), &mut rows);
    }
}

/// See [`super::scaled`]. Both parts of a layer are packed alike.
pub(super) fn scaled(parts: [(&Packed, &[i8]); 2], shifts: &Shifts, out: &mut [[i16; OUTPUTS]]) {
    if parts[0].0.w8.is_empty() {
        scaled_with::<Pairs>(parts, shifts, out);
    } else {
        scaled_with::<Quads>(parts, shifts, out);
    }
}
