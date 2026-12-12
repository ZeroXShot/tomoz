//! Causal neighbourhoods and network inputs (model family TZ1).
//!
//! This is the Rust twin of `lab/src/tomoz_lab/features.py`; both define the
//! same integers and golden vectors check that they agree.

use crate::Error;
#[cfg(test)]
use crate::math::pwl;
use crate::math::{ilog2_8_u32, median3};
use crate::model::ModelKind;

/// Padding around every slice buffer.
pub(crate) const PAD: usize = 3;

/// Neighbours in the rows above, (dy, dx).
const FAR_2D: [(isize, isize); 11] =
    [(-1, 0), (-2, 0), (-1, -1), (-1, 1), (-2, -1), (-2, 1), (-1, -2), (-1, 2), (-3, 0), (-2, -2), (-2, 2)];
/// Neighbours in the previous slice.
const FAR_P1: [(isize, isize); 13] =
    [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1), (0, -2), (0, 2), (-2, 0), (2, 0)];
/// Neighbours two slices back.
const FAR_P2: [(isize, isize); 5] = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)];

/// Precomputed `(1 << 22) / a4` for common activities (`a4 < 2048`), replacing
/// per-pixel 32-bit integer division with an L1 lookup for >98 % of voxels.
const INV_LUT_LEN: usize = 2048;
const INV_LUT: [u32; INV_LUT_LEN] = {
    let mut table = [0u32; INV_LUT_LEN];
    let mut i = 1;
    while i < INV_LUT_LEN {
        table[i] = (1 << 22) / i as u32;
        i += 1;
    }
    table
};

#[inline]
fn inv_of(a4: i32) -> i32 {
    let a = a4 as usize;
    if a < INV_LUT_LEN { INV_LUT[a] as i32 } else { (1 << 22) / a4 }
}

/// A slice of a tile with `PAD` samples of padding on every side.
///
/// Mapped samples fit in `0..=65535`, so storing them as `u16` halves the
/// per-thread working set (a 512×512 slice fits inside L2 cache) and halves
/// neighbour load bandwidth in [`row_context`].
///
/// While a slice is being coded the padding is causal: rows above hold the
/// tile constant `t0`, the columns left of row `y` hold the first sample of
/// row `y - 1` and the columns right of row `y` its last sample. Once the
/// slice is complete it is re-padded by replication and serves as context
/// for the next slices.
#[derive(Clone, Debug)]
pub(crate) struct Plane {
    width: usize,
    height: usize,
    stride: usize,
    data: Vec<u16>,
}

impl Plane {
    pub(crate) fn try_new(width: usize, height: usize) -> Result<Self, Error> {
        let stride = width.checked_add(2 * PAD).ok_or(Error::TooLarge(usize::MAX))?;
        let rows = height.checked_add(2 * PAD).ok_or(Error::TooLarge(usize::MAX))?;
        let len = stride.checked_mul(rows).ok_or(Error::TooLarge(usize::MAX))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
        data.resize(len, 0);
        Ok(Self { width, height, stride, data })
    }

    #[inline]
    fn index(&self, y: isize, x: isize) -> usize {
        (y + PAD as isize) as usize * self.stride + (x + PAD as isize) as usize
    }

    /// Sample at tile coordinates (padding included).
    #[inline]
    pub(crate) fn at(&self, y: isize, x: isize) -> i32 {
        i32::from(self.data[self.index(y, x)])
    }

    /// Mutable interior slice of row `y` (`width` samples).
    #[inline]
    pub(crate) fn row_slice_mut(&mut self, y: usize) -> &mut [u16] {
        let i = self.index(y as isize, 0);
        &mut self.data[i..i + self.width]
    }

    /// Prepares causal padding for coding a new slice.
    pub(crate) fn begin(&mut self, t0: i32) {
        let top = PAD * self.stride;
        self.data[..top].fill(t0 as u16);
    }

    /// Row `y` (padding rows included) starting at column `dx`, `width` long.
    #[inline]
    pub(crate) fn row_slice(&self, y: isize, dx: isize) -> &[u16] {
        let i = self.index(y, dx);
        &self.data[i..i + self.width]
    }

    /// Sets the left padding of row `y` before coding it and returns that pad value.
    pub(crate) fn begin_row(&mut self, y: usize, t0: i32) -> i32 {
        let v = if y == 0 { t0 as u16 } else { self.data[self.index(y as isize - 1, 0)] };
        let i = self.index(y as isize, -(PAD as isize));
        self.data[i..i + PAD].fill(v);
        i32::from(v)
    }

    /// Sets the right padding of row `y` once it is complete.
    pub(crate) fn end_row(&mut self, y: usize) {
        let v = self.data[self.index(y as isize, self.width as isize - 1)];
        let i = self.index(y as isize, self.width as isize);
        self.data[i..i + PAD].fill(v);
    }

    /// Re-pads a complete slice by replication.
    pub(crate) fn replicate(&mut self) {
        let (w, h, stride) = (self.width, self.height, self.stride);
        for y in 0..h {
            let row = (y + PAD) * stride;
            let first = self.data[row + PAD];
            let last = self.data[row + PAD + w - 1];
            self.data[row..row + PAD].fill(first);
            self.data[row + PAD + w..row + stride].fill(last);
        }
        let first_row = PAD * stride;
        let last_row = (PAD + h - 1) * stride;
        for p in 0..PAD {
            self.data.copy_within(first_row..first_row + stride, p * stride);
            self.data.copy_within(last_row..last_row + stride, (PAD + h + p) * stride);
        }
    }
}

/// Far context of every sample of a row.
#[derive(Clone, Debug, Default)]
pub(crate) struct RowContext {
    /// Network inputs, `stride` per sample (zero padded).
    pub inputs: Vec<i8>,
    /// Reference prediction.
    pub r: Vec<i32>,
    /// Activity in units of 1/4.
    pub a4: Vec<i32>,
    /// `2^22 / a4`.
    pub inv: Vec<i32>,
    /// `v >= 0` when the rows above (and the previous slice) agree on `v`
    /// around the sample: the sample is in a flat region if its left
    /// neighbour (and, in 2-D, the one before) also equals `v`. `-1`
    /// otherwise (samples are never negative).
    pub flat: Vec<i32>,
    /// Columns whose `flat[x] < 0` in sparse rows.
    pub non_flat: Vec<u32>,
    stride: usize,
}

impl RowContext {
    fn try_prepare(&mut self, width: usize, stride: usize) -> Result<(), Error> {
        if self.stride != stride || self.r.len() != width {
            let in_len = width.checked_mul(stride).ok_or(Error::TooLarge(usize::MAX))?;
            // Padding lanes of the inputs are never written: start from zero.
            self.inputs.clear();
            self.inputs.try_reserve_exact(in_len).map_err(|_| Error::TooLarge(in_len))?;
            self.inputs.resize(in_len, 0);
            for buf in [&mut self.r, &mut self.a4, &mut self.inv, &mut self.flat] {
                buf.clear();
                buf.try_reserve_exact(width).map_err(|_| Error::TooLarge(width))?;
                buf.resize(width, 0);
            }
            self.non_flat.clear();
            self.non_flat.try_reserve_exact(width).map_err(|_| Error::TooLarge(width))?;
            self.stride = stride;
        }
        Ok(())
    }
}

/// Which columns of a row have precomputed network inputs in `RowContext::inputs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowBatch {
    /// Every column of the row is candidate-flat (`flat[x] >= 0`).
    Empty,
    /// Contiguous columns `lo..hi` are packed in `inputs[0..(hi - lo) * stride]`.
    Range(usize, usize),
    /// Sparse non-flat columns listed in `non_flat` are packed in
    /// `inputs[0..non_flat.len() * stride]`.
    Sparse,
}

/// Quantises one neighbour difference `(v - r) * inv >> 16`, companded to 8 bits.
///
/// The product is formed from the 16-bit halves of `inv` so that every
/// intermediate fits in 32 bits (`|d| < 2^16`), which lets the loop run on
/// 32-bit SIMD lanes; the companding is the minimum of its three affine
/// segments, which equals [`pwl`] because the curve is concave.
#[inline]
fn quantize_one(v: i32, r: i32, hi: u32, lo: u32) -> i8 {
    let d = v - r;
    let a = d.unsigned_abs();
    let m = (a * hi + ((a * lo) >> 16)) as i32;
    let m = m.min(32 + ((m - 32) >> 2)).min(64 + ((m - 160) >> 5)).min(127);
    (if d < 0 { -m } else { m }) as i8
}

/// Quantises 16 contiguous samples of one neighbour feature into `dst`.
#[inline]
fn quantize_strip16(values: &[u16], r: &[i32; 16], inv_hi: &[u32; 16], inv_lo: &[u32; 16], dst: &mut [i8; 16]) {
    let vals: &[u16; 16] = values[..16].try_into().expect("16 values");
    for i in 0..16 {
        dst[i] = quantize_one(i32::from(vals[i]), r[i], inv_hi[i], inv_lo[i]);
    }
}

/// Packs a contiguous range `lo..hi` of network inputs in 16-pixel strips so
/// `r` and `inv` stay in registers across all 12/30 features and `out.inputs`
/// is written directly via SIMD 16×16 transposes.
fn pack_range(
    cur: &Plane,
    prev: Option<(&Plane, &Plane)>,
    y: isize,
    lo: usize,
    hi: usize,
    stride: usize,
    out: &mut RowContext,
) {
    let c = |dy: isize, dx: isize| cur.row_slice(y + dy, dx);
    let mut x = lo;
    let mut dst_row = 0usize;
    let mut cols0 = [[0i8; 16]; 16];
    let mut cols1 = [[0i8; 16]; 16];
    debug_assert!(stride == 16 || stride == 32);

    while x + 16 <= hi {
        let mut r = [0i32; 16];
        let mut inv_hi = [0u32; 16];
        let mut inv_lo = [0u32; 16];
        for i in 0..16 {
            let xi = x + i;
            r[i] = out.r[xi];
            let inv = inv_of(out.a4[xi]);
            out.inv[xi] = inv;
            inv_hi[i] = (inv as u32) >> 16;
            inv_lo[i] = (inv as u32) & 0xFFFF;
        }
        for (k, &(dy, dx)) in FAR_2D.iter().enumerate() {
            quantize_strip16(&c(dy, dx)[x..], &r, &inv_hi, &inv_lo, &mut cols0[k]);
        }
        if let Some((p1, p2)) = prev {
            for (j, &(dy, dx)) in FAR_P1[..5].iter().enumerate() {
                quantize_strip16(&p1.row_slice(y + dy, dx)[x..], &r, &inv_hi, &inv_lo, &mut cols0[11 + j]);
            }
            for (j, &(dy, dx)) in FAR_P1[5..].iter().enumerate() {
                quantize_strip16(&p1.row_slice(y + dy, dx)[x..], &r, &inv_hi, &inv_lo, &mut cols1[j]);
            }
            for (j, &(dy, dx)) in FAR_P2.iter().enumerate() {
                quantize_strip16(&p2.row_slice(y + dy, dx)[x..], &r, &inv_hi, &inv_lo, &mut cols1[8 + j]);
            }
            for (dst_b, &a4) in cols1[13].iter_mut().zip(&out.a4[x..x + 16]) {
                *dst_b = (ilog2_8_u32(a4 as u32) - 16).clamp(-127, 127) as i8;
            }
            let dst = &mut out.inputs[dst_row * stride..(dst_row + 16) * stride];
            tomoz_nn::transpose_16x16_into(&cols0, dst, stride);
            tomoz_nn::transpose_16x16_into(&cols1, &mut dst[16..], stride);
        } else {
            for (dst_b, &a4) in cols0[11].iter_mut().zip(&out.a4[x..x + 16]) {
                *dst_b = (ilog2_8_u32(a4 as u32) - 16).clamp(-127, 127) as i8;
            }
            let dst = &mut out.inputs[dst_row * stride..(dst_row + 16) * stride];
            tomoz_nn::transpose_16x16_into(&cols0, dst, stride);
        }
        x += 16;
        dst_row += 16;
    }

    // Tail (< 16 samples): pack sample-by-sample with sequential writes.
    while x < hi {
        let r = out.r[x];
        let a4 = out.a4[x];
        let inv = inv_of(a4);
        out.inv[x] = inv;
        let hi_w = (inv as u32) >> 16;
        let lo_w = (inv as u32) & 0xFFFF;
        let row = &mut out.inputs[dst_row * stride..(dst_row + 1) * stride];
        let mut k = 0;
        for &(dy, dx) in &FAR_2D {
            row[k] = quantize_one(cur.at(y + dy, x as isize + dx), r, hi_w, lo_w);
            k += 1;
        }
        if let Some((p1, p2)) = prev {
            for &(dy, dx) in &FAR_P1 {
                row[k] = quantize_one(p1.at(y + dy, x as isize + dx), r, hi_w, lo_w);
                k += 1;
            }
            for &(dy, dx) in &FAR_P2 {
                row[k] = quantize_one(p2.at(y + dy, x as isize + dx), r, hi_w, lo_w);
                k += 1;
            }
        }
        row[k] = (ilog2_8_u32(a4 as u32) - 16).clamp(-127, 127) as i8;
        x += 1;
        dst_row += 1;
    }
}

/// Computes the far context of row `y` of `cur`, skipping candidate-flat rows
/// and margins while keeping dense interiors contiguous for SIMD quantisation
/// and batched network evaluation.
pub(crate) fn row_context(
    kind: ModelKind,
    cur: &Plane,
    prev: Option<(&Plane, &Plane)>,
    y: usize,
    stride: usize,
    out: &mut RowContext,
) -> Result<(RowBatch, usize), Error> {
    let w = cur.width;
    out.try_prepare(w, stride)?;
    let y = y as isize;
    let c = |dy: isize, dx: isize| cur.row_slice(y + dy, dx);
    let (n, nn, nw, ne) = (c(-1, 0), c(-2, 0), c(-1, -1), c(-1, 1));
    let prev = if kind == ModelKind::ThreeD { prev } else { None };
    if let Some((p1, _)) = prev {
        let (p, pn) = (p1.row_slice(y, 0), p1.row_slice(y - 1, 0));
        for x in 0..w {
            let (n, nn, nw, ne, p, pn) = (
                i32::from(n[x]),
                i32::from(nn[x]),
                i32::from(nw[x]),
                i32::from(ne[x]),
                i32::from(p[x]),
                i32::from(pn[x]),
            );
            out.r[x] = median3(n, p, n + p - pn);
            let act = ((n - nw).abs() + (n - ne).abs() + (nn - n).abs() + (p - pn).abs() + (n - pn).abs()) as u32;
            out.a4[x] = ((4 * act) / 5).max(2) as i32 + 2;
            out.flat[x] = if n == nw && n == ne && n == p { n } else { -1 };
        }
    } else {
        for x in 0..w {
            let (n, nn, nw, ne) = (i32::from(n[x]), i32::from(nn[x]), i32::from(nw[x]), i32::from(ne[x]));
            out.r[x] = n;
            let act = ((n - nw).abs() + (n - ne).abs() + (nn - n).abs()) as u32;
            out.a4[x] = ((4 * act) / 3).max(2) as i32 + 2;
            out.flat[x] = if n == nw && n == ne { n } else { -1 };
        }
    }
    let Some(lo) = out.flat.iter().position(|&f| f < 0) else {
        return Ok((RowBatch::Empty, 0));
    };
    let hi = out.flat.iter().rposition(|&f| f < 0).map_or(lo, |i| i + 1);
    let span = hi - lo;
    let nf = out.flat[lo..hi].iter().filter(|&&f| f < 0).count();
    if nf * 4 >= span * 3 {
        pack_range(cur, prev, y, lo, hi, stride, out);
        Ok((RowBatch::Range(lo, hi), span))
    } else {
        out.non_flat.clear();
        for (offset, &f) in out.flat[lo..hi].iter().enumerate() {
            if f < 0 {
                out.non_flat.push((lo + offset) as u32);
            }
        }
        // Pack each sparse sample sequentially into its row of `out.inputs`.
        for (slot, &xu) in out.non_flat.iter().enumerate() {
            let x = xu as usize;
            let r = out.r[x];
            let a4 = out.a4[x];
            let inv = inv_of(a4);
            out.inv[x] = inv;
            let hi_w = (inv as u32) >> 16;
            let lo_w = (inv as u32) & 0xFFFF;
            let row = &mut out.inputs[slot * stride..(slot + 1) * stride];
            let xi = x as isize;
            let mut k = 0;
            for &(dy, dx) in &FAR_2D {
                row[k] = quantize_one(cur.at(y + dy, xi + dx), r, hi_w, lo_w);
                k += 1;
            }
            if let Some((p1, p2)) = prev {
                for &(dy, dx) in &FAR_P1 {
                    row[k] = quantize_one(p1.at(y + dy, xi + dx), r, hi_w, lo_w);
                    k += 1;
                }
                for &(dy, dx) in &FAR_P2 {
                    row[k] = quantize_one(p2.at(y + dy, xi + dx), r, hi_w, lo_w);
                    k += 1;
                }
            }
            row[k] = (ilog2_8_u32(a4 as u32) - 16).clamp(-127, 127) as i8;
        }
        Ok((RowBatch::Sparse, nf))
    }
}

/// Computes the network inputs for a single candidate-flat pixel `(y, x)` that
/// ended up needing a prediction (flat-region boundary or escape). Returns
/// `inv = 2^22 / a4`.
#[inline]
pub(crate) fn pixel_context(
    kind: ModelKind,
    cur: &Plane,
    prev: Option<(&Plane, &Plane)>,
    (y, x): (usize, usize),
    r: i32,
    a4: i32,
    out: &mut [i8],
) -> i32 {
    let inv = inv_of(a4);
    let hi = (inv as u32) >> 16;
    let lo = (inv as u32) & 0xFFFF;
    let (yi, xi) = (y as isize, x as isize);
    let mut k = 0;
    for &(dy, dx) in &FAR_2D {
        out[k] = quantize_one(cur.at(yi + dy, xi + dx), r, hi, lo);
        k += 1;
    }
    if kind == ModelKind::ThreeD
        && let Some((p1, p2)) = prev
    {
        for &(dy, dx) in &FAR_P1 {
            out[k] = quantize_one(p1.at(yi + dy, xi + dx), r, hi, lo);
            k += 1;
        }
        for &(dy, dx) in &FAR_P2 {
            out[k] = quantize_one(p2.at(yi + dy, xi + dx), r, hi, lo);
            k += 1;
        }
    }
    out[k] = (ilog2_8_u32(a4 as u32) - 16).clamp(-127, 127) as i8;
    inv
}

/// Left neighbours relative to `r` in units of A/256, within ±4096.
#[inline]
pub(crate) fn near(values: [i32; 3], r: i32, inv: i32) -> [i64; 3] {
    values.map(|v| ((i64::from(v - r) * i64::from(inv)) >> 12).clamp(-4096, 4096))
}

/// Predicted mean (1/16 units, clamped to `[0, 16 max]`) and log2 of the
/// scale in 1/8 octaves.
#[inline(always)]
pub(crate) fn head(out: &[i32], r: i32, a4: i32, near: [i64; 3], out_shift: u8, max_value: i64) -> (i64, i64) {
    let (r, a4_i64) = (i64::from(r), i64::from(a4));
    let o = |i: usize| i64::from(out[i]);
    let s = u32::from(out_shift);
    let m = ((o(0) << 8) + o(1) * near[0] + o(2) * near[1] + o(3) * near[2]).clamp(-(1 << 40), 1 << 40);
    let mu16 = (16 * r + ((a4_i64 * m + (1 << (s + 3))) >> (s + 4))).clamp(0, 16 * max_value);
    let lg_w8 = ilog2_8_u32(256 + near[0].unsigned_abs() as u32) - 64;
    let ls8 = (8 * o(4) + o(5) * lg_w8 + (1 << (s - 1))) >> s;
    (mu16, ilog2_8_u32(a4 as u32) - 16 + ls8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_minimum_equals_pwl() {
        for m in 0..(1 << 21) {
            let q = m.min(32 + ((m - 32) >> 2)).min(64 + ((m - 160) >> 5)).min(127);
            assert_eq!(i64::from(q), pwl(i64::from(m)), "m = {m}");
        }
    }

    #[test]
    fn inv_lut_is_exact() {
        for a4 in 1..4096i32 {
            assert_eq!(inv_of(a4), (1 << 22) / a4, "a4 = {a4}");
        }
    }
}
