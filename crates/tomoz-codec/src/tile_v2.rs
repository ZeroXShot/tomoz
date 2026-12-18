//! High-speed `TMZ2` tile coding: 4-strip column-parallel prediction paired
//! with 4-way interleaved static-histogram rANS and 64-bit raw bypass buffers.
//!
//! Two deterministic integer predictors share this entropy layer:
//!
//! * [`Predictor::Turbo`]: a division-free 3-D gradient-blended MED/planar
//!   predictor built for 150–400 MB/s decode and encode while beating 2-D
//!   medical standards on volumes.
//! * [`Predictor::Neural`]: the shipped TZ1 integer neural models (`fast`,
//!   `balanced`, `max`), running row-batched GEMM followed by 4-strip column
//!   parallelism and 4-way rANS for ~25–40 % faster neural decode/encode.

use tomoz_entropy::{BitReader, BitWriter, RANS_PROB_SCALE, RansDecoder, RansEncoder, RansTable};
use tomoz_nn::Scratch;

use crate::Error;
use crate::context::{Plane, RowBatch, RowContext, head, near, pixel_context, row_context};
use crate::math::{ilog2_8_u32, median3};
use crate::model::{FLAT_CONTEXTS, Model, ModelKind, ModelSet, OUTPUTS, TOKEN_CONTEXTS, TOKENS};
use crate::tile::TileGeom;
use crate::volume::Sample;

/// Number of parallel column strips when `width >= MIN_PARALLEL_WIDTH`.
const LANES: usize = 4;
/// Minimum tile width that splits into 4 column strips.
const MIN_PARALLEL_WIDTH: usize = 16;
/// Maximum number of token contexts in a `TMZ2` block (`u32` active mask).
/// Legacy v0.4 `TMZ2` uses `0..20`; enhanced v0.5 `TMZ2` uses up to `32`.
const MAX_V2_CONTEXTS: usize = 32;
/// Target maximum samples per rANS histogram block in `TMZ2` (4 slices of 512×512).
const BLOCK_SAMPLES: usize = 1_048_576;

/// Direct ZigZag quotients `< DIRECT` are coded directly as tokens `0..14`.
const DIRECT: u32 = 14;
/// Token 14 covers `14..30` with 4 extra bypass bits; token 15 escapes.
const ESCAPE: u32 = DIRECT + 16;
/// Largest Rice-like low-order bypass bit count.
const MAX_K: i64 = 14;

/// Reciprocal table `floor(2^22 / s)` for computing the 3-D blend weight
/// `alpha = clamp((d_spat * INV_ALPHA[sum] + 2^17) >> 18, 0, 16)` without division.
const INV_ALPHA_LEN: usize = 1024;
const INV_ALPHA: [u32; INV_ALPHA_LEN] = {
    let mut t = [0u32; INV_ALPHA_LEN];
    let mut i = 1;
    while i < INV_ALPHA_LEN {
        t[i] = (1 << 22) / i as u32;
        i += 1;
    }
    t
};

/// Predictor family used inside a `TMZ2` container.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Predictor {
    /// TZ1 integer neural networks (`fast`, `balanced` or `max`).
    #[default]
    Neural,
    /// Analytical 3-D gradient-blended integer predictor (no neural network).
    Turbo,
}

impl Predictor {
    /// Wire code stored in `TMZ2` header byte 23 (bit 0).
    #[must_use]
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::Neural => 0,
            Self::Turbo => 1,
        }
    }

    /// Parses the wire code from `TMZ2` header byte 23.
    pub(crate) const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Neural),
            1 => Some(Self::Turbo),
            _ => None,
        }
    }

    /// Canonical lowercase name (`"neural"`, `"turbo"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neural => "neural",
            Self::Turbo => "turbo",
        }
    }
}

/// Tag stored in the encoder's per-lane op buffer for backward rANS coding.
/// - Bit 15 = 1: flat flag (`bits 1..3` = flat context `0..4`, `bit 0` = flag bool `1 => not equal`)
/// - Bit 15 = 0: residual token (`bits 4..9` = token context `0..32`, `bits 0..4` = token `0..16`)
#[inline(always)]
fn op_flat(ctx: usize, not_equal: bool) -> u16 {
    0x8000 | ((ctx as u16) << 1) | u16::from(not_equal)
}

#[inline(always)]
fn op_token(ctx: usize, token: usize) -> u16 {
    ((ctx as u16) << 4) | (token as u16)
}

#[inline(always)]
fn zigzag_encode(e: i32) -> u32 {
    ((e << 1) ^ (e >> 31)) as u32
}

#[inline(always)]
fn zigzag_decode(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

#[inline(always)]
fn flat_context(three_d: bool, previous_was_flat: bool) -> usize {
    usize::from(three_d) * 2 + usize::from(previous_was_flat)
}

/// Computes `(k, token_ctx)` from local activity `a4 >= 1` for [`Predictor::Turbo`].
#[inline(always)]
fn turbo_plan(a4: u32) -> (u32, usize) {
    let l = ilog2_8_u32(a4);
    if l < 24 {
        (0, (l >> 1) as usize)
    } else {
        let k = ((l >> 3) - 2).clamp(1, MAX_K) as u32;
        let ctx = 12 + (l & 7) as usize;
        (k, ctx)
    }
}

/// Computes `(predicted, k, token_ctx)` from neural `(mu16, log_scale8)` for legacy v0.4 `TMZ2`.
#[inline(always)]
fn neural_plan_legacy(mu16: i64, log_scale8: i64) -> (i32, u32, usize) {
    let predicted = ((mu16 + 8) >> 4) as i32;
    let l = log_scale8;
    let k = (l >> 3).clamp(0, MAX_K);
    let token_ctx = if k == 0 { ((l + 16) >> 1).clamp(0, 15) as usize } else { 16 + ((l & 7) >> 1) as usize };
    (predicted, k as u32, token_ctx)
}

/// Computes `(predicted, k, token_ctx, flip)` from neural `(mu16, log_scale8)`
/// for enhanced v0.5 `TMZ2`:
/// - `k = clamp(l >> 3, 0, 14)` aligns ZigZag (`u ≈ 2|e|`) with the 14 direct tokens;
/// - `flip = frac > 0` folds the sub-pixel mean skew so the higher-probability side
///   always maps to odd ZigZag tokens (`1, 3, 5, ...`);
/// - 24 contexts (`0..24`) partition `k = 0` (`l ∈ -16..=7`) by 12 scale buckets ×
///   2 fractional skew buckets (`|frac| >= 4`), and 8 contexts (`24..32`) give full
///   sub-octave scale resolution for `k >= 1`.
#[inline(always)]
fn neural_plan_enhanced(mu16: i64, log_scale8: i64) -> (i32, u32, usize, bool) {
    let predicted = ((mu16 + 8) >> 4) as i32;
    let frac = mu16 - 16 * i64::from(predicted);
    let flip = frac > 0;
    let l = log_scale8;
    let k = (l >> 3).clamp(0, MAX_K);
    let ctx = if k == 0 {
        let scale_b = ((l + 16) >> 1).clamp(0, 11) as usize;
        let skew = usize::from(frac.unsigned_abs() >= 4);
        scale_b * 2 + skew
    } else {
        24 + (l & 7) as usize
    };
    (predicted, k as u32, ctx, flip)
}

#[cold]
#[inline(never)]
fn encode_escape(bw: &mut BitWriter, q: u32) {
    let v = q - ESCAPE + 1;
    let n = 31 - v.leading_zeros();
    bw.write(n, 5);
    bw.write(v - (1u32 << n), n);
}

#[cold]
#[inline(never)]
fn decode_escape(br: &mut BitReader<'_>) -> Result<u32, Error> {
    let n = br.read(5);
    if n > 20 {
        return Err(Error::Corrupt("TMZ2 residual escape out of range"));
    }
    Ok((1u32 << n) + br.read(n) - 1 + ESCAPE)
}

#[inline(always)]
fn encode_residual<const C: usize>(
    ops: &mut Vec<u16>,
    bw: &mut BitWriter,
    counts: &mut [[u32; TOKENS]; C],
    ctx: usize,
    k: u32,
    e: i32,
) {
    let u = zigzag_encode(e);
    let q = u >> k;
    let tok = if q < DIRECT {
        q as usize
    } else if q < ESCAPE {
        14
    } else {
        15
    };
    ops.push(op_token(ctx, tok));
    counts[ctx][tok] += 1;
    if tok >= 14 {
        if tok == 15 {
            encode_escape(bw, q);
        } else {
            bw.write(q - DIRECT, 4);
        }
    }
    if k > 0 {
        bw.write(u, k);
    }
}

#[inline(always)]
fn decode_residual(
    rans: &mut RansDecoder<'_>,
    br: &mut BitReader<'_>,
    table: &RansTable<TOKENS>,
    k: u32,
) -> Result<i32, Error> {
    let tok = rans.get_symbol(table) as u32;
    let q = if tok < DIRECT {
        tok
    } else if tok == 14 {
        DIRECT + br.read(4)
    } else {
        decode_escape(br)?
    };
    let u = if k > 0 { (q << k) | br.read(k) } else { q };
    Ok(zigzag_decode(u))
}

/// Computes block slice count for a `TMZ2` tile (targeting ≈ 1 M samples per block
/// so static table headers stay below 0.008 bps even on narrow `128×128` PET slices).
fn choose_block_slices(geom: TileGeom) -> usize {
    let plane = geom.height.saturating_mul(geom.width).max(1);
    (BLOCK_SAMPLES / plane).clamp(1, geom.depth.min(u16::MAX as usize))
}

/// Per-column far-context for [`Predictor::Turbo`] (8 bytes, cache-line compact).
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct TurboFar {
    /// Vertical inter-slice prediction `p + n - pn` in 3-D, or precomputed
    /// NE-stabilized 2-D far term `2*n - nw + ne + 2` in enhanced 2-D mode.
    p_vert: i32,
    /// Clamped far gradient activity (`d_far`, up to `u16::MAX`).
    d_far: u16,
    /// 3-D blend weight `0..=16` (`0` = pure 2-D, `16` = pure 3-D).
    alpha: u8,
    /// `1` when far neighbours agree with `N` (`flat` candidate), `0` otherwise.
    flat_ok: u8,
}

/// Far-context row buffer for [`Predictor::Turbo`].
#[derive(Default)]
struct TurboRow {
    far: Vec<TurboFar>,
}

impl TurboRow {
    fn prepare(&mut self, w: usize) -> Result<(), Error> {
        if self.far.len() != w {
            self.far.clear();
            self.far.try_reserve_exact(w).map_err(|_| Error::TooLarge(w))?;
            self.far.resize(w, TurboFar::default());
        }
        Ok(())
    }

    fn compute_2d<const ENHANCED: bool>(&mut self, cur: &Plane, y: usize) {
        let yi = y as isize;
        let n = cur.row_slice(yi - 1, 0);
        let nw = cur.row_slice(yi - 1, -1);
        let ne = cur.row_slice(yi - 1, 1);
        let nn = cur.row_slice(yi - 2, 0);
        for ((((dst, &nv), &nwv), &nev), &nnv) in self.far.iter_mut().zip(n).zip(nw).zip(ne).zip(nn) {
            let (nv, nwv, nev, nnv) = (i32::from(nv), i32::from(nwv), i32::from(nev), i32::from(nnv));
            let d = (nv - nwv).unsigned_abs() + (nv - nev).unsigned_abs() + (nnv - nv).unsigned_abs();
            *dst = TurboFar {
                p_vert: if ENHANCED { 2 * nv - nwv + nev + 2 } else { 0 },
                d_far: d.min(u32::from(u16::MAX)) as u16,
                alpha: 0,
                flat_ok: u8::from(((nv ^ nwv) | (nv ^ nev)) == 0),
            };
        }
    }

    fn compute_3d(&mut self, cur: &Plane, p1: &Plane, y: usize) {
        let yi = y as isize;
        let n = cur.row_slice(yi - 1, 0);
        let nw = cur.row_slice(yi - 1, -1);
        let ne = cur.row_slice(yi - 1, 1);
        let nn = cur.row_slice(yi - 2, 0);
        let p = p1.row_slice(yi, 0);
        let pn = p1.row_slice(yi - 1, 0);
        let pnw = p1.row_slice(yi - 1, -1);
        let pne = p1.row_slice(yi - 1, 1);
        for ((((((((dst, &nv), &nwv), &nev), &nnv), &p0), &pn0), &pnw0), &pne0) in
            self.far.iter_mut().zip(n).zip(nw).zip(ne).zip(nn).zip(p).zip(pn).zip(pnw).zip(pne)
        {
            let (nv, nwv, nev, nnv) = (i32::from(nv), i32::from(nwv), i32::from(nev), i32::from(nnv));
            let (p0, pn0, pnw0, pne0) = (i32::from(p0), i32::from(pn0), i32::from(pnw0), i32::from(pne0));
            let d_spat = (nv - nwv).unsigned_abs() + (nv - nev).unsigned_abs() + (nnv - nv).unsigned_abs();
            let d_temp = (nv - pn0).unsigned_abs() + (nwv - pnw0).unsigned_abs() + (nev - pne0).unsigned_abs();
            let sum = d_spat + d_temp;
            let alpha = if sum == 0 {
                8
            } else if (sum as usize) < INV_ALPHA_LEN {
                ((d_spat * INV_ALPHA[sum as usize] + (1 << 17)) >> 18).min(16) as u8
            } else {
                ((d_spat * 16 + (sum >> 1)) / sum).min(16) as u8
            };
            *dst = TurboFar {
                p_vert: p0 + nv - pn0,
                d_far: d_spat.min(d_temp).min(u32::from(u16::MAX)) as u16,
                alpha,
                flat_ok: u8::from(((nv ^ nwv) | (nv ^ nev) | (nv ^ p0)) == 0),
            };
        }
    }
}

/// Reusable heap-allocated rANS table bank shared across all blocks of a tile
/// (`C = 20` -> 80 KiB for `Turbo`; `C = 32` -> 128 KiB for enhanced `Neural`)
/// so parsing a block never zeroes or copies tables on the stack.
struct TableBank<const C: usize> {
    tables: Box<[RansTable<TOKENS>; C]>,
    active_mask: u32,
}

impl<const C: usize> TableBank<C> {
    fn new() -> Self {
        Self { tables: Box::new(core::array::from_fn(|_| RansTable::empty())), active_mask: 0 }
    }
}

/// Per-block encoder accumulator across up to 4 lanes, reusing all buffers across blocks.
struct BlockAccum<const C: usize> {
    num_lanes: usize,
    ops: [Vec<u16>; LANES],
    bits: [BitWriter; LANES],
    encoders: [RansEncoder; LANES],
    token_counts: [[u32; TOKENS]; C],
    flat_counts: [[u32; 2]; FLAT_CONTEXTS],
    bank: TableBank<C>,
}

impl<const C: usize> BlockAccum<C> {
    fn new(num_lanes: usize, approx_per_lane: usize) -> Self {
        Self {
            num_lanes,
            ops: core::array::from_fn(|l| if l < num_lanes { Vec::with_capacity(approx_per_lane) } else { Vec::new() }),
            bits: core::array::from_fn(|l| {
                if l < num_lanes { BitWriter::with_capacity(approx_per_lane / 2) } else { BitWriter::new() }
            }),
            encoders: core::array::from_fn(|l| {
                if l < num_lanes { RansEncoder::with_capacity(approx_per_lane / 4) } else { RansEncoder::new() }
            }),
            token_counts: [[0; TOKENS]; C],
            flat_counts: [[0; 2]; FLAT_CONTEXTS],
            bank: TableBank::new(),
        }
    }

    fn reset(&mut self) {
        for l in 0..self.num_lanes {
            self.ops[l].clear();
            self.bits[l].reset();
            self.encoders[l].reset();
        }
        self.token_counts = [[0; TOKENS]; C];
        self.flat_counts = [[0; 2]; FLAT_CONTEXTS];
    }

    /// Finalizes the block's static histograms and emits header + rANS/bit streams directly into `out`.
    fn flush_into(&mut self, out: &mut Vec<u8>) {
        let mut flat_p0 = [512u16; FLAT_CONTEXTS];
        let mut has_flat = false;
        for (p0, &[c0, c1]) in flat_p0.iter_mut().zip(&self.flat_counts) {
            let tot = u64::from(c0) + u64::from(c1);
            if let Some(q) = (u64::from(c0) * u64::from(RANS_PROB_SCALE) + tot / 2).checked_div(tot) {
                has_flat = true;
                *p0 = q.clamp(1, u64::from(RANS_PROB_SCALE - 1)) as u16;
            }
        }
        let mut active_mask = 0u32;
        for ctx in 0..C {
            if let Some(freqs) = RansTable::normalize_counts(&self.token_counts[ctx])
                && self.bank.tables[ctx].fill_encode_freqs(freqs)
            {
                active_mask |= 1u32 << ctx;
            }
        }
        self.bank.active_mask = active_mask;
        let flags = u8::from(has_flat) | (u8::from(self.num_lanes == LANES) << 1);
        out.push(flags);
        if has_flat {
            for &p in &flat_p0 {
                out.extend_from_slice(&p.to_le_bytes());
            }
        }
        out.extend_from_slice(&active_mask.to_le_bytes());
        for ctx in 0..C {
            if (active_mask & (1u32 << ctx)) != 0 {
                self.bank.tables[ctx].write(out);
            }
        }

        let tables = &*self.bank.tables;
        for l in 0..self.num_lanes {
            let enc = &mut self.encoders[l];
            for &op in self.ops[l].iter().rev() {
                if op & 0x8000 != 0 {
                    let ctx = ((op >> 1) & 3) as usize;
                    let bit = (op & 1) != 0;
                    enc.put_bit(flat_p0[ctx], bit);
                } else {
                    let ctx = (op >> 4) as usize;
                    let sym = (op & 0xF) as usize;
                    enc.put_symbol(&tables[ctx], sym);
                }
            }
        }

        let mut bit_lens = [0usize; LANES];
        let mut total_payload = 0usize;
        for (l, bl_slot) in bit_lens.iter_mut().enumerate().take(self.num_lanes) {
            let bl = self.bits[l].finish_slice().len();
            *bl_slot = bl;
            total_payload += self.encoders[l].encoded_len() + bl;
        }
        out.reserve(self.num_lanes * 8 + total_payload);
        for (l, &bl) in bit_lens.iter().enumerate().take(self.num_lanes) {
            out.extend_from_slice(&(self.encoders[l].encoded_len() as u32).to_le_bytes());
            out.extend_from_slice(&(bl as u32).to_le_bytes());
        }
        for l in 0..self.num_lanes {
            self.encoders[l].append_to(out);
            out.extend_from_slice(self.bits[l].finish_slice());
        }
    }
}

/// Per-block stream handles borrowing directly from the tile byte slice.
struct BlockStreams<'a> {
    num_lanes: usize,
    flat_p0: [u16; FLAT_CONTEXTS],
    rans: [Option<RansDecoder<'a>>; LANES],
    bits: [Option<BitReader<'a>>; LANES],
}

impl<'a> BlockStreams<'a> {
    fn parse<const C: usize>(
        bytes: &'a [u8],
        pos: &mut usize,
        expected_lanes: usize,
        max_contexts: usize,
        bank: &mut TableBank<C>,
    ) -> Result<Self, Error> {
        let flags = *bytes.get(*pos).ok_or(Error::Corrupt("TMZ2 truncated block flags"))?;
        *pos += 1;
        if flags & !0x03 != 0 {
            return Err(Error::Corrupt("TMZ2 unknown block flags"));
        }
        let has_flat = (flags & 1) != 0;
        let num_lanes = if (flags & 2) != 0 { LANES } else { 1 };
        if num_lanes != expected_lanes {
            return Err(Error::Corrupt("TMZ2 lane count mismatch"));
        }
        let mut flat_p0 = [512u16; FLAT_CONTEXTS];
        if has_flat {
            for p in &mut flat_p0 {
                let raw = bytes.get(*pos..*pos + 2).ok_or(Error::Corrupt("TMZ2 truncated flat priors"))?;
                *pos += 2;
                let v = u16::from_le_bytes([raw[0], raw[1]]);
                if v == 0 || u32::from(v) >= RANS_PROB_SCALE {
                    return Err(Error::Corrupt("TMZ2 flat prior out of range"));
                }
                *p = v;
            }
        }
        let mask_raw = bytes.get(*pos..*pos + 4).ok_or(Error::Corrupt("TMZ2 truncated context mask"))?;
        *pos += 4;
        let active_mask = u32::from_le_bytes([mask_raw[0], mask_raw[1], mask_raw[2], mask_raw[3]]);
        if max_contexts < 32 && (active_mask >> max_contexts) != 0 {
            return Err(Error::Corrupt("TMZ2 unknown token context bit"));
        }
        bank.active_mask = active_mask;
        for ctx in 0..max_contexts {
            if (active_mask & (1u32 << ctx)) != 0 && !bank.tables[ctx].read_into(bytes, pos) {
                return Err(Error::Corrupt("TMZ2 invalid rANS table"));
            }
        }
        let mut lens = [(0usize, 0usize); LANES];
        for len in &mut lens[..num_lanes] {
            let raw = bytes.get(*pos..*pos + 8).ok_or(Error::Corrupt("TMZ2 truncated lane lengths"))?;
            *pos += 8;
            let rl = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
            let bl = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
            *len = (rl, bl);
        }
        let mut rans: [Option<RansDecoder<'a>>; LANES] = core::array::from_fn(|_| None);
        let mut bits: [Option<BitReader<'a>>; LANES] = core::array::from_fn(|_| None);
        for l in 0..num_lanes {
            let (rl, bl) = lens[l];
            let r_end = pos.checked_add(rl).ok_or(Error::Corrupt("TMZ2 lane bounds"))?;
            let r_slice = bytes.get(*pos..r_end).ok_or(Error::Corrupt("TMZ2 truncated rANS stream"))?;
            *pos = r_end;
            let b_end = pos.checked_add(bl).ok_or(Error::Corrupt("TMZ2 lane bounds"))?;
            let b_slice = bytes.get(*pos..b_end).ok_or(Error::Corrupt("TMZ2 truncated bypass stream"))?;
            *pos = b_end;
            rans[l] = Some(RansDecoder::new(r_slice).map_err(|_| Error::Corrupt("TMZ2 invalid rANS stream"))?);
            bits[l] = Some(BitReader::new(b_slice));
        }
        Ok(Self { num_lanes, flat_p0, rans, bits })
    }

    fn finish(mut self) -> Result<(), Error> {
        for l in 0..self.num_lanes {
            if let Some(r) = self.rans[l].take() {
                r.finish().map_err(|_| Error::Corrupt("TMZ2 rANS stream did not terminate cleanly"))?;
            }
            if let Some(b) = self.bits[l].take() {
                b.finish().map_err(|_| Error::Corrupt("TMZ2 bypass stream did not terminate cleanly"))?;
            }
        }
        Ok(())
    }
}

/// Encodes one `TMZ2` tile using either [`Predictor::Turbo`] or [`Predictor::Neural`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode<S: Sample>(
    samples: &[S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&[i32]>,
    predictor: Predictor,
    models: Option<&ModelSet>,
    max_value: i64,
    enhanced: bool,
) -> Result<Vec<u8>, Error> {
    match (predictor, enhanced) {
        (Predictor::Turbo, true) => {
            encode_turbo::<S, true>(samples, vol_height, vol_width, geom, offset, rank, max_value)
        }
        (Predictor::Turbo, false) => {
            encode_turbo::<S, false>(samples, vol_height, vol_width, geom, offset, rank, max_value)
        }
        (Predictor::Neural, true) => {
            let models = models.ok_or(Error::Corrupt("missing neural models for TMZ2 neural tile"))?;
            encode_neural::<S, true>(samples, vol_height, vol_width, geom, offset, rank, models, max_value)
        }
        (Predictor::Neural, false) => {
            let models = models.ok_or(Error::Corrupt("missing neural models for TMZ2 neural tile"))?;
            encode_neural::<S, false>(samples, vol_height, vol_width, geom, offset, rank, models, max_value)
        }
    }
}

/// Decodes one `TMZ2` tile, delivering each completed row `(z, y, &[u16])` of mapped samples.
pub(crate) fn decode_rows_with(
    bytes: &[u8],
    geom: TileGeom,
    predictor: Predictor,
    models: Option<&ModelSet>,
    max_value: i64,
    enhanced: bool,
    row_sink: impl FnMut(usize, usize, &[u16]),
) -> Result<(), Error> {
    match (predictor, enhanced) {
        (Predictor::Turbo, true) => decode_turbo::<true>(bytes, geom, max_value, row_sink),
        (Predictor::Turbo, false) => decode_turbo::<false>(bytes, geom, max_value, row_sink),
        (Predictor::Neural, true) => {
            let models = models.ok_or(Error::Corrupt("missing neural models for TMZ2 neural tile"))?;
            decode_neural::<true>(bytes, geom, models, max_value, row_sink)
        }
        (Predictor::Neural, false) => {
            let models = models.ok_or(Error::Corrupt("missing neural models for TMZ2 neural tile"))?;
            decode_neural::<false>(bytes, geom, models, max_value, row_sink)
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sample_at<S: Sample>(
    samples: &[S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&[i32]>,
    z: usize,
    y: usize,
    x: usize,
) -> i32 {
    let raw = samples[((geom.z0 + z) * vol_height + (geom.y0 + y)) * vol_width + x].to_i32();
    let shifted = raw - offset;
    match rank {
        None => shifted,
        Some(r) => r[shifted as usize],
    }
}

/// 2-D Turbo predictor: plain MED in legacy mode; noise-reduced NE-blended MED
/// in enhanced mode (reusing `far.p_vert` so [`TurboFar`] stays 8 bytes).
#[inline(always)]
fn turbo_predict_2d<const ENHANCED: bool>(wv: i32, nv: i32, nwv: i32, far: TurboFar) -> i32 {
    let p_med = median3(wv, nv, wv + nv - nwv);
    if ENHANCED {
        let p_ne = median3(wv, nv, (2 * wv + far.p_vert) >> 2);
        (p_med + p_ne + 1) >> 1
    } else {
        p_med
    }
}

/// 3-D Turbo predictor: blends fast MED 2-D predictor with a low-variance 3-D
/// planar/MED combination `(median3(p_horiz, p_vert, p0) + ((p_horiz + p_vert) >> 1)) >> 1`.
#[inline(always)]
fn turbo_predict_3d(wv: i32, nv: i32, nwv: i32, p0: i32, pw: i32, far: TurboFar, max_v: i32) -> (i32, u32) {
    let p2d = median3(wv, nv, wv + nv - nwv);
    let p_horiz = p0 + wv - pw;
    let p_med = median3(p_horiz, far.p_vert, p0);
    let p_avg = (p_horiz + far.p_vert) >> 1;
    let p3d = (p_med + p_avg) >> 1;
    let al = i32::from(far.alpha);
    let pred = (((16 - al) * p2d + al * p3d + 8) >> 4).clamp(0, max_v);
    let d_near = if al >= 8 { (wv - pw).unsigned_abs() } else { (wv - nwv).unsigned_abs() };
    (pred, d_near)
}

// =========================================================================
// Turbo (3-D gradient-blended analytical predictor + 4-lane rANS)
// =========================================================================

fn encode_turbo<S: Sample, const ENHANCED: bool>(
    samples: &[S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&[i32]>,
    max_value: i64,
) -> Result<Vec<u8>, Error> {
    let (w, h) = (geom.width, geom.height);
    let num_lanes = if w >= MIN_PARALLEL_WIDTH { LANES } else { 1 };
    let strip = if num_lanes == LANES { w / LANES } else { w };
    let block_slices = choose_block_slices(geom);
    let t0 = sample_at(samples, vol_height, vol_width, geom, offset, rank, 0, 0, 0);
    let mut out = Vec::with_capacity(geom.samples() / 2 + 64);
    out.extend_from_slice(&(t0 as u16).to_le_bytes());
    out.extend_from_slice(&(block_slices as u16).to_le_bytes());

    let mut cur = Plane::try_new(w, h)?;
    let mut p1 = Plane::try_new(w, h)?;
    let mut trow = TurboRow::default();
    trow.prepare(w)?;
    let mut acc =
        BlockAccum::<TOKEN_CONTEXTS>::new(num_lanes, (block_slices * h * strip).min(BLOCK_SAMPLES / num_lanes + 1024));
    let max_v = max_value as i32;

    let mut z_start = 0usize;
    while z_start < geom.depth {
        let z_end = (z_start + block_slices).min(geom.depth);
        acc.reset();
        for z in z_start..z_end {
            let three_d = z > 0;
            cur.begin(t0);
            for y in 0..h {
                cur.begin_row(y, t0);
                if three_d {
                    trow.compute_3d(&cur, &p1, y);
                } else {
                    trow.compute_2d::<ENHANCED>(&cur, y);
                }
                let yi = y as isize;
                {
                    let dst = cur.row_slice_mut(y);
                    let row_start = ((geom.z0 + z) * vol_height + (geom.y0 + y)) * vol_width;
                    let src = &samples[row_start..row_start + w];
                    match rank {
                        None => {
                            for (slot, &raw) in dst.iter_mut().zip(src) {
                                *slot = (raw.to_i32() - offset) as u16;
                            }
                        }
                        Some(r) => {
                            for (slot, &raw) in dst.iter_mut().zip(src) {
                                *slot = r[(raw.to_i32() - offset) as usize] as u16;
                            }
                        }
                    }
                }
                let cur_row = cur.row_slice(yi, 0);
                let n_row = cur.row_slice(yi - 1, 0);
                let nw_row = cur.row_slice(yi - 1, -1);
                let p_row = p1.row_slice(yi, 0);
                let pn_row = p1.row_slice(yi - 1, 0);
                let far = &trow.far;

                let mut west = [0i32; LANES];
                let mut pw = [0i32; LANES];
                let mut prev_err = [0u32; LANES];
                let mut prev_flat = [false; LANES];
                let bases = [0, strip, 2 * strip, 3 * strip];
                for l in 0..num_lanes {
                    let x0 = bases[l];
                    if ENHANCED && l > 0 {
                        let xm1 = x0 - 1;
                        let n1 = i32::from(n_row[xm1]);
                        if three_d {
                            let p_left = i32::from(p_row[xm1]);
                            let pn_left = i32::from(pn_row[xm1]);
                            west[l] = median3(n1, p_left, n1 + p_left - pn_left);
                            pw[l] = p_left;
                        } else {
                            west[l] = n1;
                            pw[l] = 0;
                        }
                    } else {
                        west[l] = i32::from(n_row[x0]);
                        pw[l] = if three_d { i32::from(p_row[x0]) } else { 0 };
                    }
                }

                macro_rules! enc_2d {
                    ($l:expr, $v:expr, $nv:expr, $nwv:expr, $f:expr) => {{
                        let wv = west[$l];
                        let nv = i32::from($nv);
                        let v = i32::from($v);
                        if $f.flat_ok != 0 && nv == wv {
                            let fctx = flat_context(false, prev_flat[$l]);
                            let neq = v != wv;
                            acc.ops[$l].push(op_flat(fctx, neq));
                            acc.flat_counts[fctx][usize::from(neq)] += 1;
                            if !neq {
                                prev_flat[$l] = true;
                                prev_err[$l] >>= 1;
                            } else {
                                prev_flat[$l] = false;
                                let nwv = i32::from($nwv);
                                let pred = turbo_predict_2d::<ENHANCED>(wv, nv, nwv, $f);
                                let a4 = u32::from($f.d_far) + (wv - nwv).unsigned_abs() + prev_err[$l] + 1;
                                let (k, ctx) = turbo_plan(a4);
                                let e = v - pred;
                                encode_residual(&mut acc.ops[$l], &mut acc.bits[$l], &mut acc.token_counts, ctx, k, e);
                                prev_err[$l] = (prev_err[$l] + e.unsigned_abs().min(4095)) >> 1;
                                west[$l] = v;
                            }
                        } else {
                            prev_flat[$l] = false;
                            let nwv = i32::from($nwv);
                            let pred = turbo_predict_2d::<ENHANCED>(wv, nv, nwv, $f);
                            let a4 = u32::from($f.d_far) + (wv - nwv).unsigned_abs() + prev_err[$l] + 1;
                            let (k, ctx) = turbo_plan(a4);
                            let e = v - pred;
                            encode_residual(&mut acc.ops[$l], &mut acc.bits[$l], &mut acc.token_counts, ctx, k, e);
                            prev_err[$l] = (prev_err[$l] + e.unsigned_abs().min(4095)) >> 1;
                            west[$l] = v;
                        }
                    }};
                }

                macro_rules! enc_3d {
                    ($l:expr, $v:expr, $nv:expr, $nwv:expr, $p0:expr, $f:expr) => {{
                        let wv = west[$l];
                        let nv = i32::from($nv);
                        let v = i32::from($v);
                        let p0 = i32::from($p0);
                        if $f.flat_ok != 0 && nv == wv {
                            let fctx = flat_context(true, prev_flat[$l]);
                            let neq = v != wv;
                            acc.ops[$l].push(op_flat(fctx, neq));
                            acc.flat_counts[fctx][usize::from(neq)] += 1;
                            if !neq {
                                prev_flat[$l] = true;
                                prev_err[$l] >>= 1;
                                pw[$l] = p0;
                            } else {
                                prev_flat[$l] = false;
                                let nwv = i32::from($nwv);
                                let (pred, d_near) = turbo_predict_3d(wv, nv, nwv, p0, pw[$l], $f, max_v);
                                pw[$l] = p0;
                                let a4 = u32::from($f.d_far) + d_near + prev_err[$l] + 1;
                                let (k, ctx) = turbo_plan(a4);
                                let e = v - pred;
                                encode_residual(&mut acc.ops[$l], &mut acc.bits[$l], &mut acc.token_counts, ctx, k, e);
                                prev_err[$l] = (prev_err[$l] + e.unsigned_abs().min(4095)) >> 1;
                                west[$l] = v;
                            }
                        } else {
                            prev_flat[$l] = false;
                            let nwv = i32::from($nwv);
                            let (pred, d_near) = turbo_predict_3d(wv, nv, nwv, p0, pw[$l], $f, max_v);
                            pw[$l] = p0;
                            let a4 = u32::from($f.d_far) + d_near + prev_err[$l] + 1;
                            let (k, ctx) = turbo_plan(a4);
                            let e = v - pred;
                            encode_residual(&mut acc.ops[$l], &mut acc.bits[$l], &mut acc.token_counts, ctx, k, e);
                            prev_err[$l] = (prev_err[$l] + e.unsigned_abs().min(4095)) >> 1;
                            west[$l] = v;
                        }
                    }};
                }

                if num_lanes == LANES {
                    let s1 = strip;
                    let s2 = 2 * strip;
                    let s3 = 3 * strip;
                    let s4 = 4 * strip;
                    if three_d {
                        let (c0, c1, c2, c3) = (&cur_row[0..s1], &cur_row[s1..s2], &cur_row[s2..s3], &cur_row[s3..s4]);
                        let (n0, n1, n2, n3) = (&n_row[0..s1], &n_row[s1..s2], &n_row[s2..s3], &n_row[s3..s4]);
                        let (nw0, nw1, nw2, nw3) = (&nw_row[0..s1], &nw_row[s1..s2], &nw_row[s2..s3], &nw_row[s3..s4]);
                        let (p0s, p1s, p2s, p3s) = (&p_row[0..s1], &p_row[s1..s2], &p_row[s2..s3], &p_row[s3..s4]);
                        let (f0, f1, f2, f3) = (&far[0..s1], &far[s1..s2], &far[s2..s3], &far[s3..s4]);
                        for col in 0..strip {
                            enc_3d!(0, c0[col], n0[col], nw0[col], p0s[col], f0[col]);
                            enc_3d!(1, c1[col], n1[col], nw1[col], p1s[col], f1[col]);
                            enc_3d!(2, c2[col], n2[col], nw2[col], p2s[col], f2[col]);
                            enc_3d!(3, c3[col], n3[col], nw3[col], p3s[col], f3[col]);
                        }
                        for x in s4..w {
                            enc_3d!(3, cur_row[x], n_row[x], nw_row[x], p_row[x], far[x]);
                        }
                    } else {
                        let (c0, c1, c2, c3) = (&cur_row[0..s1], &cur_row[s1..s2], &cur_row[s2..s3], &cur_row[s3..s4]);
                        let (n0, n1, n2, n3) = (&n_row[0..s1], &n_row[s1..s2], &n_row[s2..s3], &n_row[s3..s4]);
                        let (nw0, nw1, nw2, nw3) = (&nw_row[0..s1], &nw_row[s1..s2], &nw_row[s2..s3], &nw_row[s3..s4]);
                        let (f0, f1, f2, f3) = (&far[0..s1], &far[s1..s2], &far[s2..s3], &far[s3..s4]);
                        for col in 0..strip {
                            enc_2d!(0, c0[col], n0[col], nw0[col], f0[col]);
                            enc_2d!(1, c1[col], n1[col], nw1[col], f1[col]);
                            enc_2d!(2, c2[col], n2[col], nw2[col], f2[col]);
                            enc_2d!(3, c3[col], n3[col], nw3[col], f3[col]);
                        }
                        for x in s4..w {
                            enc_2d!(3, cur_row[x], n_row[x], nw_row[x], far[x]);
                        }
                    }
                } else if three_d {
                    for x in 0..w {
                        enc_3d!(0, cur_row[x], n_row[x], nw_row[x], p_row[x], far[x]);
                    }
                } else {
                    for x in 0..w {
                        enc_2d!(0, cur_row[x], n_row[x], nw_row[x], far[x]);
                    }
                }
                cur.end_row(y);
            }
            cur.replicate();
            std::mem::swap(&mut p1, &mut cur);
        }
        acc.flush_into(&mut out);
        z_start = z_end;
    }
    Ok(out)
}

fn decode_turbo<const ENHANCED: bool>(
    bytes: &[u8],
    geom: TileGeom,
    max_value: i64,
    mut row_sink: impl FnMut(usize, usize, &[u16]),
) -> Result<(), Error> {
    if bytes.len() < 4 {
        return Err(Error::Corrupt("TMZ2 tile stream truncated"));
    }
    let t0 = i32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
    if i64::from(t0) > max_value {
        return Err(Error::Corrupt("first sample outside the value range"));
    }
    let block_slices = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
    if block_slices == 0 {
        return Err(Error::Corrupt("TMZ2 block_slices is zero"));
    }
    let mut pos = 4usize;

    let (w, h) = (geom.width, geom.height);
    let num_lanes = if w >= MIN_PARALLEL_WIDTH { LANES } else { 1 };
    let strip = if num_lanes == LANES { w / LANES } else { w };
    let max_contexts = TOKEN_CONTEXTS;
    let max_v = max_value as i32;

    let mut cur = Plane::try_new(w, h)?;
    let mut p1 = Plane::try_new(w, h)?;
    let mut trow = TurboRow::default();
    trow.prepare(w)?;
    let mut bank = TableBank::<TOKEN_CONTEXTS>::new();

    let mut z_start = 0usize;
    while z_start < geom.depth {
        let z_end = (z_start + block_slices).min(geom.depth);
        let mut blk = BlockStreams::parse(bytes, &mut pos, num_lanes, max_contexts, &mut bank)?;
        let flat_p0 = blk.flat_p0;
        let tables = &*bank.tables;
        let active_mask = bank.active_mask;

        for z in z_start..z_end {
            let three_d = z > 0;
            cur.begin(t0);
            for y in 0..h {
                cur.begin_row(y, t0);
                if three_d {
                    trow.compute_3d(&cur, &p1, y);
                } else {
                    trow.compute_2d::<ENHANCED>(&cur, y);
                }
                let yi = y as isize;
                let (n_row, nw_row, dst_row) = cur.split_north_and_row_mut(y);
                let p_row = p1.row_slice(yi, 0);
                let pn_row = p1.row_slice(yi - 1, 0);
                let far = &trow.far;

                let mut west = [0i32; LANES];
                let mut pw = [0i32; LANES];
                let mut prev_err = [0u32; LANES];
                let mut prev_flat = [false; LANES];
                let bases = [0, strip, 2 * strip, 3 * strip];
                for l in 0..num_lanes {
                    let x0 = bases[l];
                    if ENHANCED && l > 0 {
                        let xm1 = x0 - 1;
                        let n1 = i32::from(n_row[xm1]);
                        if three_d {
                            let p_left = i32::from(p_row[xm1]);
                            let pn_left = i32::from(pn_row[xm1]);
                            west[l] = median3(n1, p_left, n1 + p_left - pn_left);
                            pw[l] = p_left;
                        } else {
                            west[l] = n1;
                            pw[l] = 0;
                        }
                    } else {
                        west[l] = i32::from(n_row[x0]);
                        pw[l] = if three_d { i32::from(p_row[x0]) } else { 0 };
                    }
                }

                macro_rules! dec_2d {
                    ($l:expr, $rans:expr, $bits:expr, $nv:expr, $nwv:expr, $f:expr, $dst:expr) => {{
                        let wv = west[$l];
                        let nv = i32::from($nv);
                        let v = if $f.flat_ok != 0
                            && nv == wv
                            && !$rans.get_bit(flat_p0[flat_context(false, prev_flat[$l])])
                        {
                            prev_flat[$l] = true;
                            prev_err[$l] >>= 1;
                            wv
                        } else {
                            prev_flat[$l] = false;
                            let nwv = i32::from($nwv);
                            let pred = turbo_predict_2d::<ENHANCED>(wv, nv, nwv, $f);
                            let a4 = u32::from($f.d_far) + (wv - nwv).unsigned_abs() + prev_err[$l] + 1;
                            let (k, ctx) = turbo_plan(a4);
                            if (active_mask & (1u32 << ctx)) == 0 {
                                return Err(Error::Corrupt("TMZ2 referenced missing token table"));
                            }
                            let e = decode_residual($rans, $bits, &tables[ctx], k)?;
                            let val = pred + e;
                            if val < 0 || val > max_v {
                                return Err(Error::Corrupt("decoded sample outside the value range"));
                            }
                            prev_err[$l] = (prev_err[$l] + e.unsigned_abs().min(4095)) >> 1;
                            west[$l] = val;
                            val
                        };
                        *$dst = v as u16;
                    }};
                }

                macro_rules! dec_3d {
                    ($l:expr, $rans:expr, $bits:expr, $nv:expr, $nwv:expr, $p0:expr, $f:expr, $dst:expr) => {{
                        let wv = west[$l];
                        let nv = i32::from($nv);
                        let p0 = i32::from($p0);
                        let v = if $f.flat_ok != 0
                            && nv == wv
                            && !$rans.get_bit(flat_p0[flat_context(true, prev_flat[$l])])
                        {
                            prev_flat[$l] = true;
                            prev_err[$l] >>= 1;
                            pw[$l] = p0;
                            wv
                        } else {
                            prev_flat[$l] = false;
                            let nwv = i32::from($nwv);
                            let (pred, d_near) = turbo_predict_3d(wv, nv, nwv, p0, pw[$l], $f, max_v);
                            pw[$l] = p0;
                            let a4 = u32::from($f.d_far) + d_near + prev_err[$l] + 1;
                            let (k, ctx) = turbo_plan(a4);
                            if (active_mask & (1u32 << ctx)) == 0 {
                                return Err(Error::Corrupt("TMZ2 referenced missing token table"));
                            }
                            let e = decode_residual($rans, $bits, &tables[ctx], k)?;
                            let val = pred + e;
                            if val < 0 || val > max_v {
                                return Err(Error::Corrupt("decoded sample outside the value range"));
                            }
                            prev_err[$l] = (prev_err[$l] + e.unsigned_abs().min(4095)) >> 1;
                            west[$l] = val;
                            val
                        };
                        *$dst = v as u16;
                    }};
                }

                if num_lanes == LANES {
                    let [r0, r1, r2, r3] = &mut blk.rans;
                    let (r0, r1, r2, r3) = (
                        r0.as_mut().expect("lane 0"),
                        r1.as_mut().expect("lane 1"),
                        r2.as_mut().expect("lane 2"),
                        r3.as_mut().expect("lane 3"),
                    );
                    let [b0, b1, b2, b3] = &mut blk.bits;
                    let (b0, b1, b2, b3) = (
                        b0.as_mut().expect("lane 0"),
                        b1.as_mut().expect("lane 1"),
                        b2.as_mut().expect("lane 2"),
                        b3.as_mut().expect("lane 3"),
                    );
                    let s1 = strip;
                    let s2 = 2 * strip;
                    let s3 = 3 * strip;
                    let s4 = 4 * strip;
                    let (d0, rest) = dst_row.split_at_mut(s1);
                    let (d1, rest) = rest.split_at_mut(s1);
                    let (d2, rest) = rest.split_at_mut(s1);
                    let (d3, d_tail) = rest.split_at_mut(s1);

                    if three_d {
                        let (n0, n1, n2, n3) = (&n_row[0..s1], &n_row[s1..s2], &n_row[s2..s3], &n_row[s3..s4]);
                        let (nw0, nw1, nw2, nw3) = (&nw_row[0..s1], &nw_row[s1..s2], &nw_row[s2..s3], &nw_row[s3..s4]);
                        let (p0s, p1s, p2s, p3s) = (&p_row[0..s1], &p_row[s1..s2], &p_row[s2..s3], &p_row[s3..s4]);
                        let (f0, f1, f2, f3) = (&far[0..s1], &far[s1..s2], &far[s2..s3], &far[s3..s4]);
                        for col in 0..strip {
                            dec_3d!(0, r0, b0, n0[col], nw0[col], p0s[col], f0[col], &mut d0[col]);
                            dec_3d!(1, r1, b1, n1[col], nw1[col], p1s[col], f1[col], &mut d1[col]);
                            dec_3d!(2, r2, b2, n2[col], nw2[col], p2s[col], f2[col], &mut d2[col]);
                            dec_3d!(3, r3, b3, n3[col], nw3[col], p3s[col], f3[col], &mut d3[col]);
                        }
                        for (i, dst) in d_tail.iter_mut().enumerate() {
                            let x = s4 + i;
                            dec_3d!(3, r3, b3, n_row[x], nw_row[x], p_row[x], far[x], dst);
                        }
                    } else {
                        let (n0, n1, n2, n3) = (&n_row[0..s1], &n_row[s1..s2], &n_row[s2..s3], &n_row[s3..s4]);
                        let (nw0, nw1, nw2, nw3) = (&nw_row[0..s1], &nw_row[s1..s2], &nw_row[s2..s3], &nw_row[s3..s4]);
                        let (f0, f1, f2, f3) = (&far[0..s1], &far[s1..s2], &far[s2..s3], &far[s3..s4]);
                        for col in 0..strip {
                            dec_2d!(0, r0, b0, n0[col], nw0[col], f0[col], &mut d0[col]);
                            dec_2d!(1, r1, b1, n1[col], nw1[col], f1[col], &mut d1[col]);
                            dec_2d!(2, r2, b2, n2[col], nw2[col], f2[col], &mut d2[col]);
                            dec_2d!(3, r3, b3, n3[col], nw3[col], f3[col], &mut d3[col]);
                        }
                        for (i, dst) in d_tail.iter_mut().enumerate() {
                            let x = s4 + i;
                            dec_2d!(3, r3, b3, n_row[x], nw_row[x], far[x], dst);
                        }
                    }
                } else {
                    let r0 = blk.rans[0].as_mut().expect("lane 0");
                    let b0 = blk.bits[0].as_mut().expect("lane 0");
                    if three_d {
                        for x in 0..w {
                            dec_3d!(0, r0, b0, n_row[x], nw_row[x], p_row[x], far[x], &mut dst_row[x]);
                        }
                    } else {
                        for x in 0..w {
                            dec_2d!(0, r0, b0, n_row[x], nw_row[x], far[x], &mut dst_row[x]);
                        }
                    }
                }
                cur.end_row(y);
                row_sink(z, y, cur.row_slice(yi, 0));
            }
            cur.replicate();
            std::mem::swap(&mut p1, &mut cur);
        }
        blk.finish()?;
        z_start = z_end;
    }
    if pos != bytes.len() {
        return Err(Error::Corrupt("TMZ2 tile stream has trailing bytes"));
    }
    Ok(())
}

// =========================================================================
// TMZ2 Neural (TZ1 neural networks + 4-strip column-parallel 4-lane rANS)
// =========================================================================

#[derive(Default)]
struct NeuralWork {
    ctx: RowContext,
    scratch: Scratch,
    out: Vec<i32>,
    row_out: Vec<[i32; OUTPUTS]>,
    row_has_out: Vec<bool>,
    row_buf: Vec<u16>,
    single_in: Vec<i8>,
    single_out: [i32; OUTPUTS],
}

impl NeuralWork {
    fn scatter_row_outputs(&mut self, batch: RowBatch, w: usize) {
        if self.row_out.len() != w {
            self.row_out.resize(w, [0; OUTPUTS]);
            self.row_has_out.resize(w, false);
            self.row_buf.resize(w, 0);
        }
        self.row_has_out.fill(false);
        let pred_chunks = self.out.as_chunks::<OUTPUTS>().0;
        match batch {
            RowBatch::Empty => {}
            RowBatch::Range(lo, hi) => {
                self.row_out[lo..hi].copy_from_slice(&pred_chunks[..hi - lo]);
                self.row_has_out[lo..hi].fill(true);
            }
            RowBatch::Sparse => {
                for (slot, &xu) in self.ctx.non_flat.iter().enumerate() {
                    let x = xu as usize;
                    self.row_out[x] = pred_chunks[slot];
                    self.row_has_out[x] = true;
                }
            }
        }
    }
}

#[inline(always)]
fn neural_plan<const ENHANCED: bool>(mu16: i64, log_scale8: i64) -> (i32, u32, usize, bool) {
    if ENHANCED {
        neural_plan_enhanced(mu16, log_scale8)
    } else {
        let (p, k, c) = neural_plan_legacy(mu16, log_scale8);
        (p, k, c, false)
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn neural_escaped_pred<const ENHANCED: bool>(
    kind: ModelKind,
    model: &Model,
    cur: &Plane,
    prev: Option<(&Plane, &Plane)>,
    (y, x): (usize, usize),
    near_vals: [i32; 3],
    max_value: i64,
    work: &mut NeuralWork,
) -> (i32, u32, usize, bool) {
    let r = work.ctx.r[x];
    let a4 = work.ctx.a4[x];
    let (inv, log_a4) = pixel_context(kind, cur, prev, (y, x), r, a4, &mut work.single_in);
    model.network().forward(&work.single_in, 1, &mut work.scratch, &mut work.single_out);
    let nr = near(near_vals, r, inv);
    let (mu16, log_scale8) = head(&work.single_out, r, a4, log_a4, nr, model.out_shift(), max_value);
    neural_plan::<ENHANCED>(mu16, log_scale8)
}

#[allow(clippy::too_many_arguments)]
fn encode_neural<S: Sample, const ENHANCED: bool>(
    samples: &[S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&[i32]>,
    models: &ModelSet,
    max_value: i64,
) -> Result<Vec<u8>, Error> {
    let (w, h) = (geom.width, geom.height);
    let num_lanes = if w >= MIN_PARALLEL_WIDTH { LANES } else { 1 };
    let strip = if num_lanes == LANES { w / LANES } else { w };
    let block_slices = choose_block_slices(geom);
    let t0 = sample_at(samples, vol_height, vol_width, geom, offset, rank, 0, 0, 0);
    let mut out = Vec::with_capacity(geom.samples() / 2 + 64);
    out.extend_from_slice(&(t0 as u16).to_le_bytes());
    out.extend_from_slice(&(block_slices as u16).to_le_bytes());

    let mut cur = Plane::try_new(w, h)?;
    let mut p1 = Plane::try_new(w, h)?;
    let mut p2 = Plane::try_new(w, h)?;
    let mut work = NeuralWork::default();
    let mut acc =
        BlockAccum::<MAX_V2_CONTEXTS>::new(num_lanes, (block_slices * h * strip).min(BLOCK_SAMPLES / num_lanes + 1024));

    let mut z_start = 0usize;
    while z_start < geom.depth {
        let z_end = (z_start + block_slices).min(geom.depth);
        acc.reset();
        for z in z_start..z_end {
            let (model, kind) =
                if z == 0 { (&models.two_d, ModelKind::TwoD) } else { (&models.three_d, ModelKind::ThreeD) };
            let three_d = kind == ModelKind::ThreeD;
            let net = model.network();
            let stride = net.input_stride();
            if work.single_in.len() != stride {
                work.single_in.clear();
                work.single_in.resize(stride, 0);
            }
            let out_shift = model.out_shift();
            cur.begin(t0);
            for y in 0..h {
                cur.begin_row(y, t0);
                let prev = (z > 0).then_some((&p1, if z >= 2 { &p2 } else { &p1 }));
                let (batch, count) = row_context(kind, &cur, prev, y, stride, &mut work.ctx)?;
                if count > 0 {
                    let out_len = count.checked_mul(OUTPUTS).ok_or(Error::TooLarge(usize::MAX))?;
                    if work.out.len() < out_len {
                        work.out.clear();
                        work.out.try_reserve_exact(out_len).map_err(|_| Error::TooLarge(out_len))?;
                        work.out.resize(out_len, 0);
                    }
                    net.forward(&work.ctx.inputs, count, &mut work.scratch, &mut work.out[..out_len]);
                }
                work.scatter_row_outputs(batch, w);
                let yi = y as isize;
                {
                    let dst = cur.row_slice_mut(y);
                    let row_start = ((geom.z0 + z) * vol_height + (geom.y0 + y)) * vol_width;
                    let src = &samples[row_start..row_start + w];
                    match rank {
                        None => {
                            for (slot, &raw) in dst.iter_mut().zip(src) {
                                *slot = (raw.to_i32() - offset) as u16;
                            }
                        }
                        Some(r) => {
                            for (slot, &raw) in dst.iter_mut().zip(src) {
                                *slot = r[(raw.to_i32() - offset) as usize] as u16;
                            }
                        }
                    }
                }
                let cur_row = cur.row_slice(yi, 0);
                let n_row = cur.row_slice(yi - 1, 0);
                let mut west = [0i32; LANES];
                let mut ww = [0i32; LANES];
                let mut www = [0i32; LANES];
                let mut prev_flat = [false; LANES];
                let bases = [0, strip, 2 * strip, 3 * strip];
                for l in 0..num_lanes {
                    let x0 = bases[l];
                    if ENHANCED && l > 0 {
                        // Causal far-context reference estimates for the 3 pixels left of strip l.
                        west[l] = work.ctx.r[x0 - 1];
                        ww[l] = work.ctx.r[x0 - 2];
                        www[l] = work.ctx.r[x0 - 3];
                    } else {
                        let n0 = i32::from(n_row[x0]);
                        west[l] = n0;
                        ww[l] = n0;
                        www[l] = n0;
                    }
                }

                macro_rules! enc_nn {
                    ($l:expr, $x:expr) => {{
                        let x = $x;
                        let v = i32::from(cur_row[x]);
                        let wv = west[$l];
                        let fl = work.ctx.flat[x];
                        if fl >= 0 && fl == wv && (three_d || ww[$l] == wv) {
                            let fctx = flat_context(three_d, prev_flat[$l]);
                            let neq = v != wv;
                            acc.ops[$l].push(op_flat(fctx, neq));
                            acc.flat_counts[fctx][usize::from(neq)] += 1;
                            if !neq {
                                www[$l] = ww[$l];
                                ww[$l] = wv;
                                prev_flat[$l] = true;
                            } else {
                                prev_flat[$l] = false;
                                let (pred, k, ctx, flip) = if work.row_has_out[x] {
                                    let r = work.ctx.r[x];
                                    let nr = near([wv, ww[$l], www[$l]], r, work.ctx.inv[x]);
                                    let (mu16, ls8) = head(
                                        &work.row_out[x],
                                        r,
                                        work.ctx.a4[x],
                                        i64::from(work.ctx.log_a4[x]),
                                        nr,
                                        out_shift,
                                        max_value,
                                    );
                                    neural_plan::<ENHANCED>(mu16, ls8)
                                } else {
                                    neural_escaped_pred::<ENHANCED>(
                                        kind,
                                        model,
                                        &cur,
                                        prev,
                                        (y, x),
                                        [wv, ww[$l], www[$l]],
                                        max_value,
                                        &mut work,
                                    )
                                };
                                let e = v - pred;
                                let ez = if ENHANCED && flip { -e } else { e };
                                encode_residual(&mut acc.ops[$l], &mut acc.bits[$l], &mut acc.token_counts, ctx, k, ez);
                                www[$l] = ww[$l];
                                ww[$l] = wv;
                                west[$l] = v;
                            }
                        } else {
                            prev_flat[$l] = false;
                            let (pred, k, ctx, flip) = if work.row_has_out[x] {
                                let r = work.ctx.r[x];
                                let nr = near([wv, ww[$l], www[$l]], r, work.ctx.inv[x]);
                                let (mu16, ls8) = head(
                                    &work.row_out[x],
                                    r,
                                    work.ctx.a4[x],
                                    i64::from(work.ctx.log_a4[x]),
                                    nr,
                                    out_shift,
                                    max_value,
                                );
                                neural_plan::<ENHANCED>(mu16, ls8)
                            } else {
                                neural_escaped_pred::<ENHANCED>(
                                    kind,
                                    model,
                                    &cur,
                                    prev,
                                    (y, x),
                                    [wv, ww[$l], www[$l]],
                                    max_value,
                                    &mut work,
                                )
                            };
                            let e = v - pred;
                            let ez = if ENHANCED && flip { -e } else { e };
                            encode_residual(&mut acc.ops[$l], &mut acc.bits[$l], &mut acc.token_counts, ctx, k, ez);
                            www[$l] = ww[$l];
                            ww[$l] = wv;
                            west[$l] = v;
                        }
                    }};
                }

                if num_lanes == LANES {
                    for col in 0..strip {
                        enc_nn!(0, col);
                        enc_nn!(1, strip + col);
                        enc_nn!(2, 2 * strip + col);
                        enc_nn!(3, 3 * strip + col);
                    }
                    for x in 4 * strip..w {
                        enc_nn!(3, x);
                    }
                } else {
                    for x in 0..w {
                        enc_nn!(0, x);
                    }
                }
                cur.end_row(y);
            }
            cur.replicate();
            std::mem::swap(&mut p2, &mut p1);
            std::mem::swap(&mut p1, &mut cur);
        }
        acc.flush_into(&mut out);
        z_start = z_end;
    }
    Ok(out)
}

fn decode_neural<const ENHANCED: bool>(
    bytes: &[u8],
    geom: TileGeom,
    models: &ModelSet,
    max_value: i64,
    mut row_sink: impl FnMut(usize, usize, &[u16]),
) -> Result<(), Error> {
    if bytes.len() < 4 {
        return Err(Error::Corrupt("TMZ2 tile stream truncated"));
    }
    let t0 = i32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
    if i64::from(t0) > max_value {
        return Err(Error::Corrupt("first sample outside the value range"));
    }
    let block_slices = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
    if block_slices == 0 {
        return Err(Error::Corrupt("TMZ2 block_slices is zero"));
    }
    let mut pos = 4usize;

    let (w, h) = (geom.width, geom.height);
    let num_lanes = if w >= MIN_PARALLEL_WIDTH { LANES } else { 1 };
    let strip = if num_lanes == LANES { w / LANES } else { w };
    let max_contexts = if ENHANCED { MAX_V2_CONTEXTS } else { TOKEN_CONTEXTS };
    let max_v = max_value as i32;

    let mut cur = Plane::try_new(w, h)?;
    let mut p1 = Plane::try_new(w, h)?;
    let mut p2 = Plane::try_new(w, h)?;
    let mut work = NeuralWork::default();
    let mut bank = TableBank::<MAX_V2_CONTEXTS>::new();

    let mut z_start = 0usize;
    while z_start < geom.depth {
        let z_end = (z_start + block_slices).min(geom.depth);
        let mut blk = BlockStreams::parse(bytes, &mut pos, num_lanes, max_contexts, &mut bank)?;
        let flat_p0 = blk.flat_p0;
        let tables = &*bank.tables;
        let active_mask = bank.active_mask;

        for z in z_start..z_end {
            let (model, kind) =
                if z == 0 { (&models.two_d, ModelKind::TwoD) } else { (&models.three_d, ModelKind::ThreeD) };
            let three_d = kind == ModelKind::ThreeD;
            let net = model.network();
            let stride = net.input_stride();
            if work.single_in.len() != stride {
                work.single_in.clear();
                work.single_in.resize(stride, 0);
            }
            let out_shift = model.out_shift();
            cur.begin(t0);
            for y in 0..h {
                cur.begin_row(y, t0);
                let prev = (z > 0).then_some((&p1, if z >= 2 { &p2 } else { &p1 }));
                let (batch, count) = row_context(kind, &cur, prev, y, stride, &mut work.ctx)?;
                if count > 0 {
                    let out_len = count.checked_mul(OUTPUTS).ok_or(Error::TooLarge(usize::MAX))?;
                    if work.out.len() < out_len {
                        work.out.clear();
                        work.out.try_reserve_exact(out_len).map_err(|_| Error::TooLarge(out_len))?;
                        work.out.resize(out_len, 0);
                    }
                    net.forward(&work.ctx.inputs, count, &mut work.scratch, &mut work.out[..out_len]);
                }
                work.scatter_row_outputs(batch, w);
                let yi = y as isize;
                let mut west = [0i32; LANES];
                let mut ww = [0i32; LANES];
                let mut www = [0i32; LANES];
                let mut prev_flat = [false; LANES];
                let bases = [0, strip, 2 * strip, 3 * strip];
                {
                    let n_row = cur.row_slice(yi - 1, 0);
                    for l in 0..num_lanes {
                        let x0 = bases[l];
                        if ENHANCED && l > 0 {
                            west[l] = work.ctx.r[x0 - 1];
                            ww[l] = work.ctx.r[x0 - 2];
                            www[l] = work.ctx.r[x0 - 3];
                        } else {
                            let n0 = i32::from(n_row[x0]);
                            west[l] = n0;
                            ww[l] = n0;
                            www[l] = n0;
                        }
                    }
                }

                macro_rules! dec_nn {
                    ($l:expr, $rans:expr, $bits:expr, $x:expr) => {{
                        let x = $x;
                        let wv = west[$l];
                        let fl = work.ctx.flat[x];
                        let v = if fl >= 0
                            && fl == wv
                            && (three_d || ww[$l] == wv)
                            && !$rans.get_bit(flat_p0[flat_context(three_d, prev_flat[$l])])
                        {
                            www[$l] = ww[$l];
                            ww[$l] = wv;
                            prev_flat[$l] = true;
                            wv
                        } else {
                            prev_flat[$l] = false;
                            let (pred, k, ctx, flip) = if work.row_has_out[x] {
                                let r = work.ctx.r[x];
                                let nr = near([wv, ww[$l], www[$l]], r, work.ctx.inv[x]);
                                let (mu16, ls8) = head(
                                    &work.row_out[x],
                                    r,
                                    work.ctx.a4[x],
                                    i64::from(work.ctx.log_a4[x]),
                                    nr,
                                    out_shift,
                                    max_value,
                                );
                                neural_plan::<ENHANCED>(mu16, ls8)
                            } else {
                                neural_escaped_pred::<ENHANCED>(
                                    kind,
                                    model,
                                    &cur,
                                    prev,
                                    (y, x),
                                    [wv, ww[$l], www[$l]],
                                    max_value,
                                    &mut work,
                                )
                            };
                            if (active_mask & (1u32 << ctx)) == 0 {
                                return Err(Error::Corrupt("TMZ2 referenced missing token table"));
                            }
                            let ez = decode_residual($rans, $bits, &tables[ctx], k)?;
                            let e = if ENHANCED && flip { -ez } else { ez };
                            let val = pred + e;
                            if val < 0 || val > max_v {
                                return Err(Error::Corrupt("decoded sample outside the value range"));
                            }
                            www[$l] = ww[$l];
                            ww[$l] = wv;
                            west[$l] = val;
                            val
                        };
                        work.row_buf[x] = v as u16;
                    }};
                }

                if num_lanes == LANES {
                    let [r0, r1, r2, r3] = &mut blk.rans;
                    let (r0, r1, r2, r3) = (
                        r0.as_mut().expect("lane 0"),
                        r1.as_mut().expect("lane 1"),
                        r2.as_mut().expect("lane 2"),
                        r3.as_mut().expect("lane 3"),
                    );
                    let [b0, b1, b2, b3] = &mut blk.bits;
                    let (b0, b1, b2, b3) = (
                        b0.as_mut().expect("lane 0"),
                        b1.as_mut().expect("lane 1"),
                        b2.as_mut().expect("lane 2"),
                        b3.as_mut().expect("lane 3"),
                    );
                    for col in 0..strip {
                        dec_nn!(0, r0, b0, col);
                        dec_nn!(1, r1, b1, strip + col);
                        dec_nn!(2, r2, b2, 2 * strip + col);
                        dec_nn!(3, r3, b3, 3 * strip + col);
                    }
                    for x in 4 * strip..w {
                        dec_nn!(3, r3, b3, x);
                    }
                } else {
                    let r0 = blk.rans[0].as_mut().expect("lane 0");
                    let b0 = blk.bits[0].as_mut().expect("lane 0");
                    for x in 0..w {
                        dec_nn!(0, r0, b0, x);
                    }
                }
                cur.row_slice_mut(y).copy_from_slice(&work.row_buf);
                cur.end_row(y);
                row_sink(z, y, &work.row_buf);
            }
            cur.replicate();
            std::mem::swap(&mut p2, &mut p1);
            std::mem::swap(&mut p1, &mut cur);
        }
        blk.finish()?;
        z_start = z_end;
    }
    if pos != bytes.len() {
        return Err(Error::Corrupt("TMZ2 tile stream has trailing bytes"));
    }
    Ok(())
}
