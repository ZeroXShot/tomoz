//! Causal neighbourhoods and network inputs (model family TZ1).
//!
//! This is the Rust twin of `lab/src/tomoz_lab/features.py`; both define the
//! same integers and golden vectors check that they agree.

use crate::Error;
use crate::math::ilog2_8_u32;
#[cfg(test)]
use crate::math::pwl;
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

/// Per-activity constants for the common activities (`a4 < 2048`, > 98 % of
/// voxels): `2^22 / a4` in the low 24 bits and `ilog2_8_u32(a4) - 16` in the
/// high 8, so one L1 load replaces a division and a logarithm. The entry of
/// `a4` is only meaningful for `a4 >= 4`, which every activity satisfies.
const SCALE_LUT_LEN: usize = 2048;
const SCALE_LUT: [u32; SCALE_LUT_LEN] = {
    let mut table = [0u32; SCALE_LUT_LEN];
    let mut i = 4;
    while i < SCALE_LUT_LEN {
        table[i] = ((1 << 22) / i as u32) | (((ilog2_8_u32(i as u32) - 16) as u32) << 24);
        i += 1;
    }
    table
};

/// `(2^22 / a4, ilog2_8_u32(a4) - 16)` for an activity `a4 >= 4`.
#[inline(always)]
pub(crate) fn scale_of(a4: i32) -> (i32, i8) {
    debug_assert!(a4 >= 4);
    match SCALE_LUT.get(a4 as usize) {
        Some(&e) => ((e & 0x00FF_FFFF) as i32, (e >> 24) as i8),
        None => ((1 << 22) / a4, (ilog2_8_u32(a4 as u32) - 16) as i8),
    }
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

    /// Mutable interior slice of row `y` (`width` samples).
    #[inline]
    pub(crate) fn row_slice_mut(&mut self, y: usize) -> &mut [u16] {
        let i = self.index(y as isize, 0);
        &mut self.data[i..i + self.width]
    }

    /// Borrows the north row `y - 1` (at `dx = 0` and `dx = -1`) immutably and
    /// row `y` mutably at the same time, with zero copies.
    #[inline]
    pub(crate) fn split_north_and_row_mut(&mut self, y: usize) -> (&[u16], &[u16], &mut [u16]) {
        let cur_row_start = (y + PAD) * self.stride;
        let (above, rest) = self.data.split_at_mut(cur_row_start);
        let prev_row_start = (y + PAD - 1) * self.stride;
        let n = &above[prev_row_start + PAD..prev_row_start + PAD + self.width];
        let nw = &above[prev_row_start + PAD - 1..prev_row_start + PAD - 1 + self.width];
        let cur = &mut rest[PAD..PAD + self.width];
        (n, nw, cur)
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
    /// Reference prediction (a median that is always one of, or between, two
    /// samples, so it fits in 16 bits like them).
    pub r: Vec<u16>,
    /// Activity in units of 1/4.
    pub a4: Vec<i32>,
    /// `2^22 / a4`.
    pub inv: Vec<i32>,
    /// `ilog2_8_u32(a4) - 16`, shared between network input packing and `head`.
    pub log_a4: Vec<i8>,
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
            self.r.clear();
            self.r.try_reserve_exact(width).map_err(|_| Error::TooLarge(width))?;
            self.r.resize(width, 0);
            for buf in [&mut self.a4, &mut self.inv, &mut self.flat] {
                buf.clear();
                buf.try_reserve_exact(width).map_err(|_| Error::TooLarge(width))?;
                buf.resize(width, 0);
            }
            self.log_a4.clear();
            self.log_a4.try_reserve_exact(width).map_err(|_| Error::TooLarge(width))?;
            self.log_a4.resize(width, 0);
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

/// Magnitudes from here on compand to 127.
pub(crate) const SATURATED: u16 = 2176;

/// Quantises `L` neighbour differences: `sign(d) * pwl(|d| * inv >> 16)` with
/// `d = v - r` and `inv = hi * 2^16 + lo`.
///
/// Everything runs on 16-bit lanes, twice as many per vector as the samples'
/// differences would need in 32 bits, and is exact:
///
/// * `|d| * inv >> 16 == |d| * hi + (|d| * lo >> 16)`, and the second term is
///   a 16-bit high multiplication;
/// * `hi <= 16` because `a4 >= 4`. `|d|` is capped at [`SATURATED`] in the
///   first term, which therefore never exceeds 34,816, and the sum saturates:
///   both only alter magnitudes of at least [`SATURATED`], which compand to
///   127 anyway. `WIDE` is false when every `hi` is zero (`a4 > 64`);
/// * the companding is the minimum of its three affine segments
///   (`32 + ((m - 32) >> 2) == (m >> 2) + 24`,
///   `64 + ((m - 160) >> 5) == (m >> 5) + 59`) because the curve is concave.
#[inline(always)]
pub(crate) fn quantize<const L: usize, const WIDE: bool>(
    v: &[u16; L],
    r: &[u16; L],
    hi: &[u16; L],
    lo: &[u16; L],
    dst: &mut [i8; L],
) {
    for i in 0..L {
        let a = v[i].abs_diff(r[i]);
        let mut m = ((u32::from(a) * u32::from(lo[i])) >> 16) as u16;
        if WIDE {
            m = m.saturating_add(a.min(SATURATED).wrapping_mul(hi[i]));
        }
        let q = m.min((m >> 2) + 24).min((m >> 5) + 59).min(127) as i8;
        let sign = if v[i] < r[i] { -1i8 } else { 0 };
        dst[i] = (q ^ sign).wrapping_sub(sign);
    }
}

/// Number of neighbours in the rows above, in the previous slice and two
/// slices back.
const N_2D: usize = FAR_2D.len();
const N_P1: usize = FAR_P1.len();
const N_P2: usize = FAR_P2.len();

/// Samples quantised together.
const STRIP: usize = 16;

/// Packs the network inputs of columns `lo..hi` in strips of 16 samples:
/// each neighbour feature is quantised for the whole strip, then SIMD 16×16
/// transposes write the rows of `out.inputs`.
fn pack_range(
    cur: &Plane,
    prev: Option<(&Plane, &Plane)>,
    y: isize,
    lo: usize,
    hi: usize,
    stride: usize,
    out: &mut RowContext,
) {
    debug_assert!(stride == 16 || stride == 32);
    // Neighbour row slices, resolved once per row. The feature columns of a
    // strip are the 16 lanes of one or two 16×16 blocks.
    let far_2d: [&[u16]; N_2D] = core::array::from_fn(|i| cur.row_slice(y + FAR_2D[i].0, FAR_2D[i].1));
    let far_3d = prev.map(|(p1, p2)| -> [&[u16]; N_P1 + N_P2] {
        core::array::from_fn(|i| {
            if i < N_P1 {
                p1.row_slice(y + FAR_P1[i].0, FAR_P1[i].1)
            } else {
                p2.row_slice(y + FAR_P2[i - N_P1].0, FAR_P2[i - N_P1].1)
            }
        })
    });
    if hi - lo < STRIP {
        for x in lo..hi {
            let mut values = [0u16; 32];
            for (dst, row) in values.iter_mut().zip(far_2d.iter().chain(far_3d.iter().flatten())) {
                *dst = row[x];
            }
            pack_sample(&values, x, x - lo, far_3d.is_some(), stride, out);
        }
        return;
    }
    let RowContext { inputs, r, a4, inv, log_a4, .. } = out;
    let mut cols = [[[0i8; STRIP]; 16]; 2];
    let mut x = lo;
    loop {
        // The last strip overlaps the one before it instead of leaving a tail.
        x = x.min(hi - STRIP);
        let r: &[u16; STRIP] = r[x..x + STRIP].first_chunk().expect("strip of 16");
        let a4: &[i32; STRIP] = a4[x..x + STRIP].first_chunk().expect("strip of 16");
        let inv: &mut [i32; STRIP] = inv[x..x + STRIP].first_chunk_mut().expect("strip of 16");
        let log: &mut [i8; STRIP] = log_a4[x..x + STRIP].first_chunk_mut().expect("strip of 16");
        let (mut inv_hi, mut inv_lo) = ([0u16; STRIP], [0u16; STRIP]);
        let mut any_hi = 0u16;
        for i in 0..STRIP {
            let (v, l) = scale_of(a4[i]);
            (inv[i], log[i]) = (v, l);
            (inv_hi[i], inv_lo[i]) = ((v >> 16) as u16, v as u16);
            any_hi |= inv_hi[i];
        }
        let mut feature = |k: usize, row: &[u16]| {
            let v: &[u16; STRIP] = row[x..x + STRIP].first_chunk().expect("strip of 16");
            let dst = &mut cols[k / 16][k % 16];
            if any_hi == 0 {
                quantize::<STRIP, false>(v, r, &inv_hi, &inv_lo, dst);
            } else {
                quantize::<STRIP, true>(v, r, &inv_hi, &inv_lo, dst);
            }
        };
        for (k, row) in far_2d.iter().enumerate() {
            feature(k, row);
        }
        let mut n = N_2D;
        if let Some(rows) = &far_3d {
            for (k, row) in rows.iter().enumerate() {
                feature(N_2D + k, row);
            }
            n += N_P1 + N_P2;
        }
        cols[n / 16][n % 16] = *log;
        let dst = &mut inputs[(x - lo) * stride..(x - lo + STRIP) * stride];
        tomoz_nn::transpose_16x16_into(&cols[0], dst, stride);
        if stride == 32 {
            tomoz_nn::transpose_16x16_into(&cols[1], &mut dst[16..], stride);
        }
        x += STRIP;
        if x >= hi {
            break;
        }
    }
}

/// Quantises the neighbours of one sample (`values`, in feature order).
#[inline(always)]
fn quantize_sample(values: &[u16; 32], r: u16, inv: i32) -> [i8; 32] {
    let mut q = [0i8; 32];
    quantize::<32, true>(values, &[r; 32], &[(inv >> 16) as u16; 32], &[inv as u16; 32], &mut q);
    q
}

/// Packs the inputs of the sample at column `x`, whose neighbours are
/// `values`, into row `slot` of `out.inputs`.
#[inline(always)]
fn pack_sample(values: &[u16; 32], x: usize, slot: usize, three_d: bool, stride: usize, out: &mut RowContext) {
    let (inv, log) = scale_of(out.a4[x]);
    (out.inv[x], out.log_a4[x]) = (inv, log);
    let q = quantize_sample(values, out.r[x], inv);
    let n = if three_d { N_2D + N_P1 + N_P2 } else { N_2D };
    let row = &mut out.inputs[slot * stride..(slot + 1) * stride];
    row[..n].copy_from_slice(&q[..n]);
    row[n] = log;
}

/// Neighbours of sample `(y, x)` in feature order (zero beyond the last).
#[inline(always)]
fn gather(cur: &Plane, prev: Option<(&Plane, &Plane)>, y: isize, x: isize) -> [u16; 32] {
    let mut values = [0u16; 32];
    let (above, before) = values.split_at_mut(N_2D);
    for (dst, &(dy, dx)) in above.iter_mut().zip(&FAR_2D) {
        *dst = cur.data[cur.index(y + dy, x + dx)];
    }
    if let Some((p1, p2)) = prev {
        let (d1, d2) = before.split_at_mut(N_P1);
        for (dst, &(dy, dx)) in d1.iter_mut().zip(&FAR_P1) {
            *dst = p1.data[p1.index(y + dy, x + dx)];
        }
        for (dst, &(dy, dx)) in d2.iter_mut().zip(&FAR_P2) {
            *dst = p2.data[p2.index(y + dy, x + dx)];
        }
    }
    values
}

/// Reference prediction, activity and flat candidates of `L` samples of a
/// row. `rows` holds N, NN, NW, NE and, in 3-D, P and PN.
#[inline(always)]
fn reference<const L: usize, const THREE_D: bool>(
    rows: &[&[u16; L]; 6],
    r: &mut [u16; L],
    a4: &mut [i32; L],
    flat: &mut [i32; L],
) {
    let [n, nn, nw, ne, p, pn] = *rows;
    if THREE_D {
        // median(N, P, N + P - PN) without leaving 16 bits: clamping PN to
        // the range of N and P gives the three cases of the median.
        for i in 0..L {
            let (lo, hi) = (n[i].min(p[i]), n[i].max(p[i]));
            r[i] = lo.wrapping_add(hi.wrapping_sub(pn[i].clamp(lo, hi)));
        }
        for i in 0..L {
            let act = u32::from(n[i].abs_diff(nw[i]))
                + u32::from(n[i].abs_diff(ne[i]))
                + u32::from(nn[i].abs_diff(n[i]))
                + u32::from(p[i].abs_diff(pn[i]))
                + u32::from(n[i].abs_diff(pn[i]));
            a4[i] = ((4 * act) / 5).max(2) as i32 + 2;
        }
    } else {
        *r = *n;
        for i in 0..L {
            let act =
                u32::from(n[i].abs_diff(nw[i])) + u32::from(n[i].abs_diff(ne[i])) + u32::from(nn[i].abs_diff(n[i]));
            a4[i] = ((4 * act) / 3).max(2) as i32 + 2;
        }
    }
    for i in 0..L {
        let differs = (n[i] ^ nw[i]) | (n[i] ^ ne[i]) | if THREE_D { n[i] ^ p[i] } else { 0 };
        flat[i] = if differs == 0 { i32::from(n[i]) } else { -1 };
    }
}

/// [`reference`] for a whole row. Every slice is as long as `r`.
pub(crate) fn reference_row<const THREE_D: bool>(rows: [&[u16]; 6], r: &mut [u16], a4: &mut [i32], flat: &mut [i32]) {
    let w = r.len();
    let mut x = 0;
    macro_rules! step {
        ($len:expr) => {{
            let at: [&[u16; $len]; 6] = rows.map(|row| row[x..].first_chunk().expect("row as long as the tile"));
            reference::<$len, THREE_D>(
                &at,
                r[x..].first_chunk_mut().expect("row as long as the tile"),
                a4[x..].first_chunk_mut().expect("row as long as the tile"),
                flat[x..].first_chunk_mut().expect("row as long as the tile"),
            );
            x += $len;
        }};
    }
    while x + 16 <= w {
        step!(16);
    }
    while x < w {
        step!(1);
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
    out.try_prepare(cur.width, stride)?;
    let y = y as isize;
    let c = |dy: isize, dx: isize| cur.row_slice(y + dy, dx);
    let (n, nn, nw, ne) = (c(-1, 0), c(-2, 0), c(-1, -1), c(-1, 1));
    let prev = if kind == ModelKind::ThreeD { prev } else { None };
    let RowContext { r, a4, flat, .. } = out;
    if let Some((p1, _)) = prev {
        reference_row::<true>([n, nn, nw, ne, p1.row_slice(y, 0), p1.row_slice(y - 1, 0)], r, a4, flat);
    } else {
        reference_row::<false>([n, nn, nw, ne, n, n], r, a4, flat);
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
        for slot in 0..out.non_flat.len() {
            let x = out.non_flat[slot] as usize;
            let values = gather(cur, prev, y, x as isize);
            pack_sample(&values, x, slot, prev.is_some(), stride, out);
        }
        Ok((RowBatch::Sparse, nf))
    }
}

/// Computes the network inputs for a single candidate-flat pixel `(y, x)` that
/// ended up needing a prediction (flat-region boundary or escape). Returns
/// `(inv = 2^22 / a4, log_a4 = ilog2_8_u32(a4) - 16)`.
#[inline]
pub(crate) fn pixel_context(
    kind: ModelKind,
    cur: &Plane,
    prev: Option<(&Plane, &Plane)>,
    (y, x): (usize, usize),
    r: u16,
    a4: i32,
    out: &mut [i8],
) -> (i32, i64) {
    let prev = if kind == ModelKind::ThreeD { prev } else { None };
    let (inv, log) = scale_of(a4);
    let q = quantize_sample(&gather(cur, prev, y as isize, x as isize), r, inv);
    let n = if prev.is_some() { N_2D + N_P1 + N_P2 } else { N_2D };
    out[..n].copy_from_slice(&q[..n]);
    out[n] = log;
    (inv, i64::from(log))
}

/// Left neighbours relative to `r` in units of A/256, within ±4096.
#[inline]
pub(crate) fn near(values: [i32; 3], r: u16, inv: i32) -> [i64; 3] {
    values.map(|v| ((i64::from(v - i32::from(r)) * i64::from(inv)) >> 12).clamp(-4096, 4096))
}

/// Predicted mean (1/16 units, clamped to `[0, 16 max]`) and log2 of the
/// scale in 1/8 octaves.
#[inline(always)]
pub(crate) fn head(
    out: &[i32; crate::model::OUTPUTS],
    r: u16,
    a4: i32,
    log_a4: i64,
    near: [i64; 3],
    out_shift: u8,
    max_value: i64,
) -> (i64, i64) {
    let (r, a4_i64) = (i64::from(r), i64::from(a4));
    let [o0, o1, o2, o3, o4, o5] = out.map(i64::from);
    let s = u32::from(out_shift);
    // Compute the terms independent of `west` (`near[0]`) first so the decode
    // loop's serial critical path on `west` only adds `o1 * near[0]`.
    let base = (o0 << 8) + o2 * near[1] + o3 * near[2];
    let m = (base + o1 * near[0]).clamp(-(1 << 40), 1 << 40);
    let mu16 = (16 * r + ((a4_i64 * m + (1 << (s + 3))) >> (s + 4))).clamp(0, 16 * max_value);
    let lg_w8 = ilog2_8_u32(256 + near[0].unsigned_abs() as u32) - 64;
    let ls8 = (8 * o4 + o5 * lg_w8 + (1 << (s - 1))) >> s;
    (mu16, log_a4 + ls8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition of a network input, in 64-bit arithmetic.
    fn quantize_reference(v: u16, r: u16, inv: i32) -> i8 {
        let d = i64::from(v) - i64::from(r);
        (d.signum() * pwl((d.abs() * i64::from(inv)) >> 16)) as i8
    }

    #[test]
    fn segment_minimum_equals_pwl() {
        for m in 0u32..(1 << 21) {
            let q = m.min((m >> 2) + 24).min((m >> 5) + 59).min(127);
            assert_eq!(i64::from(q), pwl(i64::from(m)), "m = {m}");
        }
    }

    /// Every difference for every activity below 4096 and a sweep above.
    #[test]
    fn sixteen_bit_quantisation_is_exact() {
        let activities = (4..4096).chain((4096..262_145).step_by(if cfg!(debug_assertions) { 9973 } else { 499 }));
        for a4 in activities {
            let inv = (1 << 22) / a4;
            let (hi, lo) = ([(inv >> 16) as u16; 16], [inv as u16; 16]);
            // Beyond this difference every magnitude saturates; sample the rest.
            let dense = (i64::from(a4) * 40 + 32).min(65535) as u32;
            let mut d = 0u32;
            while d <= 65535 {
                let v: [u16; 16] = core::array::from_fn(|i| (d + i as u32).min(65535) as u16);
                for (r, v) in [([0u16; 16], v), ([65535u16; 16], v.map(|x| 65535 - x))] {
                    let mut q = [0i8; 16];
                    quantize::<16, true>(&v, &r, &hi, &lo, &mut q);
                    assert_eq!(q, core::array::from_fn(|i| quantize_reference(v[i], r[i], inv)), "a4 {a4} d {d}");
                    if inv < 1 << 16 {
                        let mut narrow = [0i8; 16];
                        quantize::<16, false>(&v, &r, &hi, &lo, &mut narrow);
                        assert_eq!(narrow, q, "a4 {a4} d {d}");
                    }
                }
                let step = if cfg!(debug_assertions) { 16 * 37 } else { 16 };
                d += if d < dense { step } else { 16 * 251 };
            }
        }
    }

    #[test]
    fn sixteen_bit_reference_is_the_median() {
        let values = [0u16, 1, 2, 7, 100, 101, 32767, 32768, 65534, 65535];
        for n in values {
            for p in values {
                for pn in values {
                    let (mut r, mut a4, mut flat) = ([0u16], [0i32], [0i32]);
                    reference::<1, true>(&[&[n], &[9], &[3], &[n], &[p], &[pn]], &mut r, &mut a4, &mut flat);
                    let (n, p, pn) = (i32::from(n), i32::from(p), i32::from(pn));
                    assert_eq!(i32::from(r[0]), crate::math::median3(n, p, n + p - pn), "{n} {p} {pn}");
                    let act = (n - 3).abs() + (9 - n).abs() + (p - pn).abs() + (n - pn).abs();
                    assert_eq!(a4[0], (4 * act / 5).max(2) + 2);
                }
            }
        }
    }

    #[test]
    fn scale_lut_is_exact() {
        for a4 in 4..8192i32 {
            assert_eq!(scale_of(a4), ((1 << 22) / a4, (ilog2_8_u32(a4 as u32) - 16) as i8), "a4 = {a4}");
        }
    }
}
