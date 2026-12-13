//! Coding of one tile: a block of consecutive slices and rows coded
//! independently of the rest of the volume.

use tomoz_entropy::{Decoder, Encoder};
use tomoz_nn::Scratch;

use crate::Error;
use crate::context::{Plane, RowBatch, RowContext, head, near, pixel_context, row_context};
use crate::model::{Model, ModelKind, ModelSet, OUTPUTS};
use crate::residual::{self, CoderState, Prediction};
use crate::volume::Sample;

/// Position and size of a tile in the volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileGeom {
    pub z0: usize,
    pub y0: usize,
    pub depth: usize,
    pub height: usize,
    pub width: usize,
}

impl TileGeom {
    pub(crate) fn samples(&self) -> usize {
        self.depth * self.height * self.width
    }
}

/// Per-thread working memory.
#[derive(Default)]
struct Work {
    ctx: RowContext,
    scratch: Scratch,
    out: Vec<i32>,
    single_in: Vec<i8>,
    single_out: [i32; OUTPUTS],
}

/// What a tile pass does with each sample.
trait Pass {
    /// The value of the first sample of the tile.
    fn t0(&mut self, bits: u32) -> Result<i32, Error>;
    /// Codes the flat-region flag; returns whether the sample equals its left
    /// neighbour.
    fn flat(&mut self, state: &mut CoderState, ctx: usize, z: usize, y: usize, x: usize, west: i32) -> bool;
    /// Codes a sample given its prediction; returns its value.
    fn sample(&mut self, state: &mut CoderState, p: Prediction, z: usize, y: usize, x: usize) -> Result<i32, Error>;
}

struct EncodePass<'a, S: Sample> {
    enc: Encoder,
    samples: &'a [S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&'a [i32]>,
}

impl<S: Sample> EncodePass<'_, S> {
    #[inline(always)]
    fn value(&self, z: usize, y: usize, x: usize) -> i32 {
        let raw =
            self.samples[((self.geom.z0 + z) * self.vol_height + (self.geom.y0 + y)) * self.vol_width + x].to_i32();
        let shifted = raw - self.offset;
        match self.rank {
            None => shifted,
            Some(rank) => rank[shifted as usize],
        }
    }
}

impl<S: Sample> Pass for EncodePass<'_, S> {
    fn t0(&mut self, bits: u32) -> Result<i32, Error> {
        let t0 = self.value(0, 0, 0);
        self.enc.encode_bypass(t0 as u32, bits);
        Ok(t0)
    }

    #[inline(always)]
    fn flat(&mut self, state: &mut CoderState, ctx: usize, z: usize, y: usize, x: usize, west: i32) -> bool {
        let equal = self.value(z, y, x) == west;
        residual::encode_flat(&mut self.enc, state, ctx, equal);
        equal
    }

    #[inline(always)]
    fn sample(&mut self, state: &mut CoderState, p: Prediction, z: usize, y: usize, x: usize) -> Result<i32, Error> {
        let v = self.value(z, y, x);
        residual::encode(&mut self.enc, state, p, i64::from(v));
        Ok(v)
    }
}

struct DecodePass<'a> {
    dec: Decoder<'a>,
    max_value: i64,
}

impl Pass for DecodePass<'_> {
    fn t0(&mut self, bits: u32) -> Result<i32, Error> {
        let t0 = i64::from(self.dec.decode_bypass(bits));
        if t0 > self.max_value {
            return Err(Error::Corrupt("first sample outside the value range"));
        }
        Ok(t0 as i32)
    }

    #[inline(always)]
    fn flat(&mut self, state: &mut CoderState, ctx: usize, _z: usize, _y: usize, _x: usize, _west: i32) -> bool {
        residual::decode_flat(&mut self.dec, state, ctx)
    }

    #[inline(always)]
    fn sample(&mut self, state: &mut CoderState, p: Prediction, _z: usize, _y: usize, _x: usize) -> Result<i32, Error> {
        residual::decode(&mut self.dec, state, p, self.max_value).map(|v| v as i32)
    }
}

/// Records predictions instead of coding (golden tests and diagnostics).
struct TracePass<'a, S: Sample> {
    samples: &'a [S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&'a [i32]>,
    trace: Vec<Option<(i64, i64)>>,
}

impl<S: Sample> TracePass<'_, S> {
    #[inline(always)]
    fn value(&self, z: usize, y: usize, x: usize) -> i32 {
        let raw =
            self.samples[((self.geom.z0 + z) * self.vol_height + (self.geom.y0 + y)) * self.vol_width + x].to_i32();
        let shifted = raw - self.offset;
        match self.rank {
            None => shifted,
            Some(rank) => rank[shifted as usize],
        }
    }
}

impl<S: Sample> Pass for TracePass<'_, S> {
    fn t0(&mut self, _bits: u32) -> Result<i32, Error> {
        Ok(self.value(0, 0, 0))
    }

    fn flat(&mut self, _state: &mut CoderState, _ctx: usize, z: usize, y: usize, x: usize, west: i32) -> bool {
        let equal = self.value(z, y, x) == west;
        if equal {
            self.trace.push(None);
        }
        equal
    }

    fn sample(&mut self, _state: &mut CoderState, p: Prediction, z: usize, y: usize, x: usize) -> Result<i32, Error> {
        self.trace.push(Some((p.mu16, p.log_scale8)));
        Ok(self.value(z, y, x))
    }
}

/// Predictions of every sample of a tile in raster order: `None` where the
/// flat-region flag alone codes the sample, else `(mu16, log_scale8)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trace<S: Sample>(
    samples: &[S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&[i32]>,
    models: &ModelSet,
    max_value: i64,
) -> Vec<Option<(i64, i64)>> {
    let mut pass =
        TracePass { samples, vol_height, vol_width, geom, offset, rank, trace: Vec::with_capacity(geom.samples()) };
    let _ = run(&mut pass, geom, models, max_value, |_, _, _| {});
    pass.trace
}

/// Bits needed for values in `0..=max_value`.
fn value_bits(max_value: i64) -> u32 {
    (64 - max_value.leading_zeros()).max(1)
}

/// Cold fallback for a candidate-flat pixel that exited the flat-region
/// shortcut and needs a single-sample network evaluation.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn code_escaped<P: Pass>(
    pass: &mut P,
    state: &mut CoderState,
    kind: ModelKind,
    model: &Model,
    cur: &Plane,
    prev: Option<(&Plane, &Plane)>,
    (z, y, x): (usize, usize, usize),
    near_vals: [i32; 3],
    max_value: i64,
    work: &mut Work,
) -> Result<i32, Error> {
    let r = work.ctx.r[x];
    let a4 = work.ctx.a4[x];
    let (inv, log_a4) = pixel_context(kind, cur, prev, (y, x), r, a4, &mut work.single_in);
    model.network().forward(&work.single_in, 1, &mut work.scratch, &mut work.single_out);
    let nr = near(near_vals, r, inv);
    let (mu16, log_scale8) = head(&work.single_out, r, a4, log_a4, nr, model.out_shift(), max_value);
    pass.sample(state, Prediction { mu16, log_scale8 }, z, y, x)
}

/// Runs a pass over the tile; `row_sink` receives each completed row `(z, y, &[u16])`
/// of mapped samples once the row finishes coding (keeping unmapping, bounds checks
/// and CRC-32C out of the per-pixel entropy loop).
fn run<P: Pass>(
    pass: &mut P,
    geom: TileGeom,
    models: &ModelSet,
    max_value: i64,
    mut row_sink: impl FnMut(usize, usize, &[u16]),
) -> Result<(), Error> {
    let (w, h) = (geom.width, geom.height);
    let mut cur = Plane::try_new(w, h)?;
    let mut p1 = Plane::try_new(w, h)?;
    let mut p2 = Plane::try_new(w, h)?;
    let mut state_2d = CoderState::new(models.two_d.priors());
    let mut state_3d = CoderState::new(models.three_d.priors());
    let mut work = Work::default();
    let t0 = pass.t0(value_bits(max_value))?;
    for z in 0..geom.depth {
        let (model, kind, state): (&Model, ModelKind, &mut CoderState) = if z == 0 {
            (&models.two_d, ModelKind::TwoD, &mut state_2d)
        } else {
            (&models.three_d, ModelKind::ThreeD, &mut state_3d)
        };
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
            let left_pad = cur.begin_row(y, t0);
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
            let (mut www, mut ww, mut west) = (left_pad, left_pad, left_pad);
            let mut previous_was_flat = false;

            // Helper macro so `match batch` is hoisted out of the per-pixel loop
            // and `(www, ww, west)` live in registers instead of `cur.at(...)` loads.
            macro_rules! code_flat_only_range {
                ($range:expr) => {
                    for x in $range {
                        let flat_val = work.ctx.flat[x];
                        if flat_val == west && (three_d || ww == west) {
                            let ctx = residual::flat_context(three_d, previous_was_flat);
                            if pass.flat(state, ctx, z, y, x, west) {
                                cur.row_slice_mut(y)[x] = west as u16;
                                www = ww;
                                ww = west;
                                previous_was_flat = true;
                                continue;
                            }
                        }
                        previous_was_flat = false;
                        let v = code_escaped(
                            pass,
                            state,
                            kind,
                            model,
                            &cur,
                            prev,
                            (z, y, x),
                            [west, ww, www],
                            max_value,
                            &mut work,
                        )?;
                        cur.row_slice_mut(y)[x] = v as u16;
                        www = ww;
                        ww = west;
                        west = v;
                    }
                };
            }

            match batch {
                RowBatch::Empty => {
                    code_flat_only_range!(0..w);
                }
                RowBatch::Range(lo, hi) => {
                    code_flat_only_range!(0..lo);
                    let row_dst = &mut cur.row_slice_mut(y)[lo..hi];
                    let pred_chunks = work.out.as_chunks::<OUTPUTS>().0;
                    for (((((((slot, dst_cell), pred_out), &flat_val), &r), &a4), &inv), &log_a4) in row_dst
                        .iter_mut()
                        .enumerate()
                        .zip(pred_chunks)
                        .zip(&work.ctx.flat[lo..hi])
                        .zip(&work.ctx.r[lo..hi])
                        .zip(&work.ctx.a4[lo..hi])
                        .zip(&work.ctx.inv[lo..hi])
                        .zip(&work.ctx.log_a4[lo..hi])
                    {
                        let x = lo + slot;
                        if flat_val >= 0 && flat_val == west && (three_d || ww == west) {
                            let ctx = residual::flat_context(three_d, previous_was_flat);
                            if pass.flat(state, ctx, z, y, x, west) {
                                *dst_cell = west as u16;
                                www = ww;
                                ww = west;
                                previous_was_flat = true;
                                continue;
                            }
                        }
                        previous_was_flat = false;
                        let nr = near([west, ww, www], r, inv);
                        let (mu16, log_scale8) = head(pred_out, r, a4, i64::from(log_a4), nr, out_shift, max_value);
                        let v = pass.sample(state, Prediction { mu16, log_scale8 }, z, y, x)?;
                        *dst_cell = v as u16;
                        www = ww;
                        ww = west;
                        west = v;
                    }
                    code_flat_only_range!(hi..w);
                }
                RowBatch::Sparse => {
                    let mut nf_idx = 0usize;
                    for x in 0..w {
                        let flat_val = work.ctx.flat[x];
                        let v = if flat_val < 0 {
                            let slot = nf_idx;
                            nf_idx += 1;
                            previous_was_flat = false;
                            let pred_out = &work.out.as_chunks::<OUTPUTS>().0[slot];
                            let r = work.ctx.r[x];
                            let nr = near([west, ww, www], r, work.ctx.inv[x]);
                            let (mu16, log_scale8) = head(
                                pred_out,
                                r,
                                work.ctx.a4[x],
                                i64::from(work.ctx.log_a4[x]),
                                nr,
                                out_shift,
                                max_value,
                            );
                            pass.sample(state, Prediction { mu16, log_scale8 }, z, y, x)?
                        } else {
                            if flat_val == west && (three_d || ww == west) {
                                let ctx = residual::flat_context(three_d, previous_was_flat);
                                if pass.flat(state, ctx, z, y, x, west) {
                                    cur.row_slice_mut(y)[x] = west as u16;
                                    www = ww;
                                    ww = west;
                                    previous_was_flat = true;
                                    continue;
                                }
                            }
                            previous_was_flat = false;
                            code_escaped(
                                pass,
                                state,
                                kind,
                                model,
                                &cur,
                                prev,
                                (z, y, x),
                                [west, ww, www],
                                max_value,
                                &mut work,
                            )?
                        };
                        cur.row_slice_mut(y)[x] = v as u16;
                        www = ww;
                        ww = west;
                        west = v;
                    }
                }
            }
            cur.end_row(y);
            row_sink(z, y, cur.row_slice(y as isize, 0));
        }
        cur.replicate();
        std::mem::swap(&mut p2, &mut p1);
        std::mem::swap(&mut p1, &mut cur);
    }
    Ok(())
}

/// Encodes a tile directly from the volume's unmapped 16-bit samples (mapping
/// each sample on the fly to avoid allocating a full-volume mapped copy or tile copy).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode<S: Sample>(
    samples: &[S],
    vol_height: usize,
    vol_width: usize,
    geom: TileGeom,
    offset: i32,
    rank: Option<&[i32]>,
    models: &ModelSet,
    max_value: i64,
) -> Result<Vec<u8>, Error> {
    // Typical medical tiles compress to 4–6 bits/sample (~0.5–0.75 B/sample),
    // so starting at `samples / 2` avoids over-allocating per tile.
    let mut pass = EncodePass {
        enc: Encoder::with_capacity(geom.samples() / 2),
        samples,
        vol_height,
        vol_width,
        geom,
        offset,
        rank,
    };
    run(&mut pass, geom, models, max_value, |_, _, _| {})?;
    Ok(pass.enc.finish())
}

/// Decodes a tile, delivering each completed row `(z, y, &[u16])` of mapped
/// samples to `row_sink`.
pub(crate) fn decode_rows_with(
    bytes: &[u8],
    geom: TileGeom,
    models: &ModelSet,
    max_value: i64,
    row_sink: impl FnMut(usize, usize, &[u16]),
) -> Result<(), Error> {
    let mut pass = DecodePass { dec: Decoder::new(bytes), max_value };
    run(&mut pass, geom, models, max_value, row_sink)?;
    pass.dec.finish().map_err(|_| Error::Corrupt("tile stream does not end where expected"))
}
