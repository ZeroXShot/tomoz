//! Coding of `TMZ3` tiles.
//!
//! ```text
//! u16  first sample of the tile, which pads the rows above it
//! u16  slices per block
//! u8   least log-scale (1/8 octaves) at which zeros have a flag
//!      point that the 2-D network is moved to, then that of the 3-D one:
//!      number of coordinates (u8) and the coordinates (i8)
//!      blocks (see entropy.rs)
//! ```

use std::array::from_fn;

use tomoz_nn::{Four, Lanes, Left, One, Predictions, predict};

use crate::Error;
use crate::context::Plane;
use crate::source::{EncodedTile, TileSource, crc_of_samples};
use crate::tile::TileGeom;
use crate::volume::Sample;

use super::context::{Coefficients, Errors, Row, Surroundings, error4};
use super::entropy::{
    BlockDecoder, BlockEncoder, KNOWN, Reader, STRIPS, Sink, Tables, first_class, flat_context, fold, limits,
    log_scale_of, unfold, zero_context,
};
use super::{Evaluator, Evaluators, fit};

/// Narrower tiles are a single strip.
const MIN_WIDTH_STRIPS: usize = 4 * STRIPS;
/// Samples per block, about.
const BLOCK_SAMPLES: usize = 1 << 20;
/// Columns of a strip that the decoder takes at once, so that it only checks
/// that they are within the row now and then.
const CHUNK: usize = 32;
/// Least log-scale at which this encoder uses the zero flag.
pub(super) const ZERO_FROM: u8 = 4;

/// Number of strips of a row and width of all but the last one, which also
/// takes the columns left over.
fn strips_of(width: usize) -> (usize, usize) {
    if width < MIN_WIDTH_STRIPS { (1, width) } else { (STRIPS, width / STRIPS) }
}

/// What is to the left of the next samples of some strips.
#[derive(Clone, Copy, Debug)]
pub(super) struct Before<T> {
    pub left: Left<T>,
    /// Mask of the nearest samples that the flat flag coded.
    was_flat: T,
}

impl<T> Before<T> {
    /// At the start of the strips whose first columns are `starts`: the
    /// samples to the left are still unknown and their reference predictions
    /// stand for them, or `north` at the border.
    pub(super) fn at<const N: usize>(starts: [usize; N], r: &[u16], north: u16) -> Self
    where
        T: Lanes<N>,
    {
        let west = |k: usize| T::from(starts.map(|x| i32::from(if x == 0 { north } else { r[x - k] })));
        Self { left: Left { west: [west(1), west(2), west(3)], error: T::splat(0) }, was_flat: T::splat(0) }
    }

    /// Mask of the next samples that have the flat flag, given the common
    /// value of their other neighbours (-1 if they differ).
    #[inline(always)]
    pub(super) fn allows<const N: usize>(&self, flat: T, three_d: bool) -> T
    where
        T: Lanes<N>,
    {
        let same = flat.equals(self.left.west[0]);
        if three_d { same } else { same & flat.equals(self.left.west[1]) }
    }

    #[inline(always)]
    pub(super) fn push<const N: usize>(&mut self, value: T, error: T, was_flat: T)
    where
        T: Lanes<N>,
    {
        let west = self.left.west;
        *self = Self { left: Left { west: [value, west[0], west[1]], error }, was_flat };
    }
}

impl Before<Four> {
    /// What is to the left of the columns after the last strip.
    fn of_last(&self) -> Before<One> {
        let last = |v: Four| One::from([<[i32; STRIPS]>::from(v)[STRIPS - 1]]);
        Before {
            left: Left { west: self.left.west.map(last), error: last(self.left.error) },
            was_flat: last(self.was_flat),
        }
    }
}

/// Mask of the samples that have the zero flag.
#[inline(always)]
pub(super) fn zero_flagged<const N: usize, T: Lanes<N>>(p: &Predictions<T>, zero_from: T) -> T {
    T::splat(0).less(p.zeros).unless(p.class.less(zero_from))
}

/// The slice being coded and the two before it.
pub(super) struct Slices {
    /// First sample of the tile.
    first: i32,
    /// The slice being coded, in the place of the one two back: rows from
    /// the current one on still hold the latter.
    current: Plane,
    previous: Plane,
    errors: Errors,
}

impl Slices {
    pub(super) fn try_new(height: usize, width: usize, first: i32) -> Result<Self, Error> {
        let plane = || Plane::try_new(width, height);
        Ok(Self { first, current: plane()?, previous: plane()?, errors: Errors::try_new(width, height)? })
    }

    pub(super) fn around(&self, z: usize) -> Surroundings<'_> {
        let previous = match z {
            0 => None,
            1 => Some((&self.previous, &self.previous)),
            _ => Some((&self.previous, &self.current)),
        };
        Surroundings { current: &self.current, errors: &self.errors, previous }
    }

    /// Prepares the padding of row `y`.
    pub(super) fn begin_row(&mut self, y: usize) {
        if y == 0 {
            self.current.begin(self.first);
        }
        self.current.begin_row(y, self.first);
    }

    pub(super) fn end_row(&mut self, y: usize, values: &[u16], errors: &[i16]) {
        self.current.row_slice_mut(y).copy_from_slice(values);
        self.current.end_row(y);
        self.errors.row_mut(y).copy_from_slice(errors);
    }

    pub(super) fn end_slice(&mut self) {
        self.current.replicate();
        std::mem::swap(&mut self.current, &mut self.previous);
    }
}

fn try_zeros<T: Clone + Default>(len: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
    v.resize(len, T::default());
    Ok(v)
}

/// A row of known samples.
pub(super) struct RowEncoder<'a> {
    pub values: &'a [u16],
    /// The sample above the first one.
    pub north: u16,
    pub three_d: bool,
    pub max: i32,
}

impl RowEncoder<'_> {
    /// Finds the samples that the flat flag will not code by itself although it
    /// applies to them: the network is wanted there too.
    pub(super) fn find_edges(&self, row: &mut Row) {
        let (count, width) = strips_of(self.values.len());
        for strip in 0..count {
            let end = if strip + 1 == count { self.values.len() } else { (strip + 1) * width };
            let mut before = Before::<One>::at([strip * width], &row.r, self.north);
            for x in strip * width..end {
                let value = One::from([self.values[x].into()]);
                let coded = before.allows(One::from([row.flat[x]]), self.three_d) & value.equals(before.left.west[0]);
                row.wanted[x] = !coded.any();
                before.push(value, value, value);
            }
        }
    }

    /// Codes the samples of the row and keeps their errors. `FLAT` is false
    /// if the flat flag does not apply to any.
    #[inline(always)]
    pub(super) fn row<const FLAT: bool>(&self, row: &Row, block: &mut impl Sink, errors: &mut [i16]) {
        let w = self.values.len();
        let (count, width) = strips_of(w);
        if count == 1 {
            let mut before = Before::<One>::at([0], &row.r, self.north);
            return self.strips::<FLAT, 1, One, _>(0, [0], width, row, block, errors, &mut before);
        }
        let starts = from_fn(|i| i * width);
        let mut before = Before::<Four>::at(starts, &row.r, self.north);
        self.strips::<FLAT, STRIPS, Four, _>(0, starts, width, row, block, errors, &mut before);
        let rest = STRIPS * width;
        let before = &mut before.of_last();
        self.strips::<FLAT, 1, One, _>(STRIPS - 1, [rest], w - rest, row, block, errors, before);
    }

    /// Codes the next `width` columns of the strips from `first` on, whose
    /// first columns are `starts`.
    #[inline(always)]
    #[expect(clippy::too_many_arguments, reason = "the state of a row that is not in `self`")]
    fn strips<const FLAT: bool, const N: usize, T: Lanes<N>, S: Sink>(
        &self,
        first: usize,
        starts: [usize; N],
        width: usize,
        row: &Row,
        block: &mut S,
        errors: &mut [i16],
        before: &mut Before<T>,
    ) {
        let limits = limits(self.max);
        let (max, zero_from) = (T::splat(self.max), T::splat(first_class(ZERO_FROM.into())));
        let values = starts.map(|x| &self.values[x..x + width]);
        let flat = starts.map(|x| &row.flat[x..x + width]);
        let locals = starts.map(|x| &row.locals[x..x + width]);
        let coefficients = starts.map(|x| &row.coefficients[x..x + width]);
        let errors = errors.get_disjoint_mut(starts.map(|x| x..x + width)).expect("strips do not overlap");
        for x in 0..width {
            let value = T::from(from_fn(|i| i32::from(values[i][x])));
            let mut known = T::splat(0);
            if FLAT {
                let flagged = before.allows(T::from(from_fn(|i| flat[i][x])), self.three_d);
                if flagged.any() {
                    known = flagged & value.equals(before.left.west[0]);
                    let context: [i32; N] = (flat_context(self.three_d, before.was_flat) & flagged).into();
                    let coded: [i32; N] = known.into();
                    for i in 0..N {
                        if context[i] != 0 {
                            block.flat(first + i, context[i], coded[i] == 0);
                        }
                    }
                }
            }
            let was_flat = known;
            let p = predict(from_fn(|i| &coefficients[i][x]), from_fn(|i| &locals[i][x]), &before.left, &limits);
            let (mean16, class): ([i32; N], [i32; N]) = (p.mean16.into(), p.class.into());
            (0..N).for_each(|i| block.predicted(first + i, mean16[i], class[i]));
            let flagged = zero_flagged(&p, zero_from).unless(known);
            if flagged.any() {
                let zero = flagged & value.equals(T::splat(0));
                let context: [i32; N] = (zero_context(&p) & flagged).into();
                let coded: [i32; N] = zero.into();
                for i in 0..N {
                    if context[i] != 0 {
                        block.zero(first + i, context[i], coded[i] == 0);
                    }
                }
                known = known | zero;
            }
            let u: [i32; N] = fold(value, p.mean16, flagged & T::splat(1), max).into();
            let coded: [i32; N] = known.into();
            for i in 0..N {
                if coded[i] == 0 {
                    block.number(first + i, class[i], u[i]);
                }
            }
            let error = error4(value, p.mean16).unless(known);
            let e: [i32; N] = error.into();
            for i in 0..N {
                errors[i][x] = e[i] as i16;
            }
            before.push(value, error, was_flat);
        }
    }
}

/// How samples become values: minus an offset, then replaced by their entries
/// in a table if there is one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Values<'a> {
    pub offset: i32,
    pub rank: Option<&'a [i32]>,
    /// The largest one.
    pub max: i32,
}

impl Values<'_> {
    fn of<S: Sample>(&self, samples: &[S], out: &mut [u16]) {
        let shifted = |s: S| s.to_i32() - self.offset;
        let pairs = out.iter_mut().zip(samples);
        match self.rank {
            None => pairs.for_each(|(v, &s)| *v = shifted(s) as u16),
            Some(rank) => pairs.for_each(|(v, &s)| *v = rank[shifted(s) as usize] as u16),
        }
    }
}

/// Codes the tile `source`.
pub(crate) fn encode<S: Sample>(
    source: &mut impl TileSource<S>,
    geom: TileGeom,
    values: Values<'_>,
    evaluators: &Evaluators,
) -> Result<EncodedTile, Error> {
    let slice = geom.width * geom.height;
    let block_slices = (BLOCK_SAMPLES / slice.max(1)).clamp(1, geom.depth.min(usize::from(u16::MAX)));
    let mut first = [0];
    values.of(&source.slice(0)?[..1], &mut first);
    let mut stream = Vec::with_capacity(geom.samples() / 2 + 64);
    stream.extend_from_slice(&first[0].to_le_bytes());
    stream.extend_from_slice(&(block_slices as u16).to_le_bytes());
    stream.push(ZERO_FROM);
    let read = |at: [usize; 3], out: &mut [u16; fit::WIDTH]| {
        let mut samples = [S::default(); fit::WIDTH];
        source.read(at, &mut samples)?;
        values.of(&samples, out);
        Ok(())
    };
    let points = fit::fit(evaluators, geom, values.max, &read)?;
    for point in &points {
        stream.push(point.len() as u8);
        stream.extend(point.iter().map(|p| p.cast_unsigned()));
    }
    let evaluators = &evaluators.at([&points[0], &points[1]])?;
    let mut block = BlockEncoder::new(block_slices * slice);
    let samples_crc = code(source, geom, values, evaluators, &mut block, |block, z| {
        if (z + 1) % block_slices == 0 || z + 1 == geom.depth {
            block.finish_into(&mut stream);
        }
    })?;
    Ok(EncodedTile { stream, samples_crc })
}

/// Passes what becomes of the samples of a tile to `sink`, and calls
/// `end_slice` after every slice. Returns the checksum of the samples.
fn code<S: Sample, K: Sink>(
    source: &mut impl TileSource<S>,
    geom: TileGeom,
    map: Values<'_>,
    evaluators: &Evaluators,
    sink: &mut K,
    mut end_slice: impl FnMut(&mut K, usize),
) -> Result<u32, Error> {
    let w = geom.width;
    let mut first = [0];
    map.of(&source.slice(0)?[..1], &mut first);
    let mut slices = Slices::try_new(geom.height, w, i32::from(first[0]))?;
    let mut row = Row::try_new(w)?;
    let mut values = try_zeros(w)?;
    let mut errors = try_zeros(w)?;
    let mut samples_crc = 0;
    for z in 0..geom.depth {
        let evaluator = evaluators.of_slice(z);
        let slice = source.slice(z)?;
        samples_crc = crc_of_samples(samples_crc, slice);
        for (y, samples) in slice.chunks_exact(w).enumerate() {
            map.of(samples, &mut values);
            slices.begin_row(y);
            let around = slices.around(z);
            let north = around.current.row_slice(y as isize - 1, 0)[0];
            let coder = RowEncoder { values: &values, north, three_d: z > 0, max: map.max };
            let flat = row.begin(&around, y);
            if flat {
                coder.find_edges(&mut row);
            }
            row.compute(&around, y, evaluator);
            evaluator.network.kernel().run(|| {
                if flat {
                    coder.row::<true>(&row, sink, &mut errors);
                } else {
                    coder.row::<false>(&row, sink, &mut errors);
                }
            });
            slices.end_row(y, &values, &errors);
        }
        slices.end_slice();
        end_slice(sink, z);
    }
    Ok(samples_crc)
}

/// How a sample is coded, the mean it is predicted to have in units of 1/16
/// and the logarithm of the scale in units of 1/8, within the limits that make
/// a difference: 0 (without a prediction) if the flat flag codes it, 1 if the
/// zero flag does, 2 if it is a number.
type Trace = [i32; 3];

/// Notes the traces of the samples of each strip.
#[derive(Default)]
struct Tracer {
    prediction: [[i32; 2]; STRIPS],
    strips: [Vec<Trace>; STRIPS],
}

impl Tracer {
    fn put(&mut self, strip: usize, how: i32) {
        let [mean16, log_scale8] = self.prediction[strip];
        self.strips[strip].push([how, mean16, log_scale8]);
    }
}

impl Sink for Tracer {
    fn flat(&mut self, strip: usize, _: i32, differs: bool) {
        if !differs {
            self.strips[strip].push([0; 3]);
        }
    }

    fn zero(&mut self, strip: usize, _: i32, differs: bool) {
        if !differs {
            self.put(strip, 1);
        }
    }

    fn number(&mut self, strip: usize, _: i32, _: i32) {
        self.put(strip, 2);
    }

    fn predicted(&mut self, strip: usize, mean16: i32, class: i32) {
        self.prediction[strip] = [mean16, log_scale_of(class)];
    }
}

/// How every sample of a tile is coded, in raster order, with the networks
/// moved to `points`.
pub(crate) fn trace<S: Sample>(
    source: &mut impl TileSource<S>,
    geom: TileGeom,
    values: Values<'_>,
    evaluators: &Evaluators,
    points: [&[i8]; 2],
) -> Result<Vec<Trace>, Error> {
    let mut tracer = Tracer::default();
    code(source, geom, values, &evaluators.at(points)?, &mut tracer, |_, _| ())?;
    let (count, width) = strips_of(geom.width);
    let mut out = Vec::with_capacity(geom.samples());
    let mut strips = tracer.strips.map(Vec::into_iter);
    for _ in 0..geom.depth * geom.height {
        for (i, strip) in strips[..count].iter_mut().enumerate() {
            out.extend(strip.take(if i + 1 == count { geom.width - i * width } else { width }));
        }
    }
    Ok(out)
}

/// What the decoder needs besides the streams.
struct RowDecoder<'a> {
    tables: &'a Tables,
    /// Class from which on zeros have a flag.
    zero_from: i32,
    max: i32,
}

/// The row being decoded.
struct Target<'a> {
    row: &'a Row,
    around: Surroundings<'a>,
    y: usize,
    evaluator: &'a Evaluator,
    scratch: &'a mut tomoz_nn::Scratch,
    values: &'a mut [u16],
    errors: &'a mut [i16],
}

impl RowDecoder<'_> {
    /// Decodes a row. `FLAT` is false if the flat flag does not apply to any
    /// sample.
    #[inline(always)]
    fn row<const FLAT: bool>(&self, block: &mut BlockDecoder<'_>, target: &mut Target<'_>) -> Result<(), Error> {
        let w = target.values.len();
        let (count, width) = strips_of(w);
        let north = target.around.current.row_slice(target.y as isize - 1, 0)[0];
        if count == 1 {
            let mut before = Before::<One>::at([0], &target.row.r, north);
            return self.strips::<FLAT, 1, One>(0, [0], width, block, target, &mut before);
        }
        let starts = from_fn(|i| i * width);
        let mut before = Before::<Four>::at(starts, &target.row.r, north);
        self.strips::<FLAT, STRIPS, Four>(0, starts, width, block, target, &mut before)?;
        let rest = STRIPS * width;
        self.strips::<FLAT, 1, One>(STRIPS - 1, [rest], w - rest, block, target, &mut before.of_last())
    }

    /// Decodes the next `width` columns of the strips from `first` on, whose
    /// first columns are `starts`.
    ///
    /// Strips advance together: every step is taken for all of them before
    /// the next one, which depends on it. There are no branches on the values
    /// of single samples, because a wrong guess would throw away the work on
    /// all strips; flags and tables that leave the streams as they are take
    /// the place of what a sample does not have.
    #[inline(always)]
    fn strips<const FLAT: bool, const N: usize, T: Lanes<N>>(
        &self,
        first: usize,
        starts: [usize; N],
        width: usize,
        block: &mut BlockDecoder<'_>,
        target: &mut Target<'_>,
        before: &mut Before<T>,
    ) -> Result<(), Error> {
        let mut invalid = T::splat(0);
        let whole = width / CHUNK;
        for x in (0..whole).map(|i| i * CHUNK) {
            let starts = starts.map(|start| start + x);
            invalid = invalid | self.columns::<FLAT, N, T, CHUNK>(first, starts, block, target, before);
        }
        for x in whole * CHUNK..width {
            let starts = starts.map(|start| start + x);
            invalid = invalid | self.columns::<FLAT, N, T, 1>(first, starts, block, target, before);
        }
        if invalid.any() { Err(Error::Corrupt("decoded sample outside the value range")) } else { Ok(()) }
    }

    /// Decodes `C` columns of some strips. Returns a mask of the strips with
    /// samples outside the range.
    #[inline(always)]
    fn columns<const FLAT: bool, const N: usize, T: Lanes<N>, const C: usize>(
        &self,
        first: usize,
        starts: [usize; N],
        block: &mut BlockDecoder<'_>,
        target: &mut Target<'_>,
        before: &mut Before<T>,
    ) -> T {
        const WITHIN: &str = "columns of the row";
        let Target { row, around, y, evaluator, scratch, values, errors } = target;
        let limits = limits(self.max);
        let (max, zero_from) = (T::splat(self.max), T::splat(self.zero_from));
        let three_d = around.previous.is_some();
        let flat = starts.map(|x| row.flat[x..].first_chunk::<C>().expect(WITHIN));
        let wanted = starts.map(|x| row.wanted[x..].first_chunk::<C>().expect(WITHIN));
        let locals = starts.map(|x| row.locals[x..].first_chunk::<C>().expect(WITHIN));
        let coefficients = starts.map(|x| row.coefficients[x..].first_chunk::<C>().expect(WITHIN));
        let (mut new_values, mut new_errors) = ([[0; C]; N], [[0; C]; N]);
        let mut invalid = T::splat(0);
        for x in 0..C {
            // Samples that a flag codes, and which ones the flat flag does.
            let (mut known, mut was_flat) = (T::splat(0), T::splat(0));
            let late: [Coefficients; N];
            let mut outputs = from_fn(|i| &coefficients[i][x]);
            if FLAT {
                let flagged = before.allows(T::from(from_fn(|i| flat[i][x])), three_d);
                if flagged.any() {
                    was_flat = block.flat(self.tables, first, flat_context(three_d, before.was_flat) & flagged);
                    known = was_flat;
                    if !was_flat.equals(T::splat(0)).any() {
                        let west = before.left.west[0];
                        let v: [i32; N] = west.into();
                        (0..N).for_each(|i| new_values[i][x] = v[i] as u16);
                        before.push(west, T::splat(0), was_flat);
                        continue;
                    }
                }
                let missing = T::from(from_fn(|i| i32::from(!wanted[i][x]))).unless(known);
                if missing.any() {
                    let missing: [i32; N] = missing.into();
                    late = from_fn(|i| {
                        if missing[i] == 0 {
                            return *outputs[i];
                        }
                        row.late(around, (*y, starts[i] + x), evaluator, scratch)
                    });
                    outputs = late.each_ref();
                }
            }
            let p = predict(outputs, from_fn(|i| &locals[i][x]), &before.left, &limits);
            let flagged = zero_flagged(&p, zero_from).unless(known);
            if flagged.any() {
                known = known | block.zero(self.tables, first, zero_context(&p) & flagged);
            }
            let class = known.select(T::splat(KNOWN), p.class).into();
            let u = T::from(block.numbers(self.tables, first, class));
            let low = flagged & T::splat(1);
            invalid = invalid | (max - low).less(u);
            let value = known.select(before.left.west[0] & was_flat, unfold(u, p.mean16, low, max));
            let error = error4(value, p.mean16).unless(known);
            let (v, e): ([i32; N], [i32; N]) = (value.into(), error.into());
            for i in 0..N {
                new_values[i][x] = v[i] as u16;
                new_errors[i][x] = e[i] as i16;
            }
            before.push(value, error, was_flat);
        }
        for i in 0..N {
            values[starts[i]..][..C].copy_from_slice(&new_values[i]);
            errors[starts[i]..][..C].copy_from_slice(&new_errors[i]);
        }
        invalid
    }
}

/// Decodes a tile, delivering every row `(z, y, values)` once complete.
pub(crate) fn decode_rows_with(
    bytes: &[u8],
    geom: TileGeom,
    evaluators: &Evaluators,
    max: i32,
    mut row_sink: impl FnMut(usize, usize, &[u16]),
) -> Result<(), Error> {
    let (w, h) = (geom.width, geom.height);
    let mut reader = Reader::new(bytes);
    let first = i32::from(reader.u16()?);
    let block_slices = usize::from(reader.u16()?);
    let zero_from = first_class(i32::from(reader.take(1)?[0]));
    if first > max || block_slices == 0 {
        return Err(Error::Corrupt("invalid tile header"));
    }
    let mut point = || -> Result<Vec<i8>, Error> {
        let len = reader.take(1)?[0];
        Ok(reader.take(len.into())?.iter().map(|b| b.cast_signed()).collect())
    };
    let points = [point()?, point()?];
    let evaluators = &evaluators.at([&points[0], &points[1]])?;
    let mut slices = Slices::try_new(h, w, first)?;
    let mut row = Row::try_new(w)?;
    let mut values = try_zeros(w)?;
    let mut errors = try_zeros(w)?;
    let mut tables = Tables::new();
    let mut scratch = tomoz_nn::Scratch::default();
    for z0 in (0..geom.depth).step_by(block_slices) {
        let mut block = reader.block(&mut tables)?;
        let decoder = RowDecoder { tables: &tables, zero_from, max };
        for z in z0..geom.depth.min(z0 + block_slices) {
            let evaluator = evaluators.of_slice(z);
            for y in 0..h {
                slices.begin_row(y);
                let around = slices.around(z);
                let flat = row.begin(&around, y);
                row.compute(&around, y, evaluator);
                let scratch = &mut scratch;
                let (row, values, errors) = (&row, &mut values, &mut errors);
                let mut target = Target { row, around, y, evaluator, scratch, values, errors };
                evaluator.network.kernel().run(|| {
                    if flat {
                        decoder.row::<true>(&mut block, &mut target)
                    } else {
                        decoder.row::<false>(&mut block, &mut target)
                    }
                })?;
                slices.end_row(y, values, errors);
                row_sink(z, y, values);
            }
            slices.end_slice();
        }
        block.finish()?;
    }
    if !reader.is_at_end() {
        return Err(Error::Corrupt("trailing bytes in a tile"));
    }
    Ok(())
}
