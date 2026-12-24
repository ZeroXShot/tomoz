//! Causal neighbourhoods, network inputs and prediction head of the model
//! family TZ2.
//!
//! This is the Rust twin of `lab/src/tomoz_lab/tz2/context.py`; both define
//! the same integers and golden vectors check that they agree. Padding, the
//! reference prediction and the activity are those of TZ1 (`context.rs`);
//! the inputs are computed by `tomoz_nn::inputs_into`.

use tomoz_nn::{InputRows, Lanes, Local, Network, Scale, inputs_into};

use crate::Error;
use crate::context::{PAD, Plane, reference_row};
use crate::model::{TZ2_INPUTS, TZ2_OUTPUTS};

use super::Evaluator;

/// Neighbours in the rows above, (dy, dx).
const CURRENT_2D: [(isize, isize); 21] = {
    let mut k = [(0, 0); 21];
    let mut i = 0;
    while i < 21 {
        k[i] = (-1 - (i / 7) as isize, (i % 7) as isize - 3);
        i += 1;
    }
    k
};
const CURRENT_3D: [(isize, isize); 11] =
    [(-1, 0), (-2, 0), (-1, -1), (-1, 1), (-2, -1), (-2, 1), (-1, -2), (-1, 2), (-1, 3), (-1, -3), (-3, 0)];
/// Neighbours in the previous slice.
const PREVIOUS: [(isize, isize); 11] =
    [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1), (0, 2), (0, -2)];
/// Prediction errors in the rows above.
const ERRORS_2D: [(isize, isize); 10] =
    [(-1, 0), (-1, 1), (-1, -1), (-2, 0), (-1, 2), (-1, -2), (-2, 1), (-2, -1), (-3, 0), (-1, 3)];
const ERRORS_3D: [(isize, isize); 4] = [(-1, 0), (-1, 1), (-1, -1), (-2, 0)];
/// Prediction errors in the previous slice.
const ERRORS_PREVIOUS: [(isize, isize); 4] = [(0, 0), (0, 1), (1, 0), (0, -1)];

/// Inputs from samples (the last one comes from two slices back) and from
/// errors; the activity goes in between.
const VALUES_2D: usize = CURRENT_2D.len();
const VALUES_3D: usize = CURRENT_3D.len() + PREVIOUS.len() + 1;
const WRONG_2D: usize = ERRORS_2D.len();
const WRONG_3D: usize = ERRORS_3D.len() + ERRORS_PREVIOUS.len();
const _: () = assert!(VALUES_2D + 1 + WRONG_2D == TZ2_INPUTS && VALUES_3D + 1 + WRONG_3D == TZ2_INPUTS);

/// Largest magnitude of a prediction error.
const LIMIT: i32 = i16::MAX as i32;

/// Prediction errors in quarters of a unit, with a border of zeros.
///
/// While a slice is being coded, its errors replace those of the previous
/// slice row by row: rows above the current one belong to the slice, the
/// others still to the previous one, which is all the inputs look at.
#[derive(Debug)]
pub(super) struct Errors {
    width: usize,
    stride: usize,
    data: Vec<i16>,
}

impl Errors {
    pub(super) fn try_new(width: usize, height: usize) -> Result<Self, Error> {
        let stride = width.checked_add(2 * PAD).ok_or(Error::TooLarge(usize::MAX))?;
        let rows = height.checked_add(2 * PAD).ok_or(Error::TooLarge(usize::MAX))?;
        let len = stride.checked_mul(rows).ok_or(Error::TooLarge(usize::MAX))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
        data.resize(len, 0);
        Ok(Self { width, stride, data })
    }

    fn row(&self, y: isize, dx: isize) -> &[i16] {
        let i = (y + PAD as isize) as usize * self.stride + (PAD as isize + dx) as usize;
        &self.data[i..i + self.width]
    }

    pub(super) fn row_mut(&mut self, y: usize) -> &mut [i16] {
        let i = (y + PAD) * self.stride + PAD;
        &mut self.data[i..i + self.width]
    }
}

/// The error of the prediction `mean16` (1/16 units) of `value`, in quarters
/// of a unit.
#[inline(always)]
pub(super) fn error4<const N: usize, T: Lanes<N>>(value: T, mean16: T) -> T {
    (value.shl::<2>() - (mean16 + T::splat(2)).shr::<2>()).clamp(T::splat(-LIMIT), T::splat(LIMIT))
}

/// What the samples of a row are predicted from.
#[derive(Clone, Copy)]
pub(super) struct Surroundings<'a> {
    /// The slice itself, of which only the rows above are looked at.
    pub current: &'a Plane,
    pub errors: &'a Errors,
    /// The previous slice and the one before it (of which only the current
    /// row is looked at, so that `current` may take its place row by row);
    /// `None` for slices coded with the 2-D model.
    pub previous: Option<(&'a Plane, &'a Plane)>,
}

/// Outputs of the network for a sample (see `tomoz_nn::Predictions`).
pub(super) type Coefficients = [i16; TZ2_OUTPUTS];

/// Context of a row of samples and the buffers to compute it.
///
/// [`Row::begin`] finds out which samples may be in a flat region;
/// [`Row::compute`] evaluates the network on the others.
#[derive(Debug, Default)]
pub(super) struct Row {
    /// Common value of the neighbours that are known before the row, -1 if
    /// they differ.
    pub flat: Vec<i32>,
    /// Reference predictions, activities in units of 1/4 and their scales.
    pub r: Vec<u16>,
    pub a4: Vec<i32>,
    pub scales: Vec<Scale>,
    /// What the head needs of them, tagged with how many of the neighbours N,
    /// NE, NW and P are zero.
    pub locals: Vec<Local>,
    /// Which columns to evaluate the network on, then on which it was.
    pub wanted: Vec<bool>,
    pub coefficients: Vec<Coefficients>,
    /// Network inputs, [`TZ2_INPUTS`] per evaluated sample, with room for a
    /// strip more than the row has.
    pub inputs: Vec<i8>,
    /// Evaluated columns and their coefficients, in rows where they are few.
    pub columns: Vec<u32>,
    outputs: Vec<Coefficients>,
    scratch: tomoz_nn::Scratch,
}

/// Columns whose inputs are computed together in rows where few are wanted.
const STRIP: usize = 16;

/// Neighbouring rows of a row of samples, aligned with it: those of samples
/// in the order of the inputs, then those of errors.
struct Neighbours<'a> {
    values: [&'a [u16]; VALUES_3D],
    errors: [&'a [i16]; WRONG_2D],
    three_d: bool,
}

impl<'a> Neighbours<'a> {
    fn of(s: &Surroundings<'a>, y: usize) -> Self {
        let y = y as isize;
        let current = |(dy, dx): (isize, isize)| s.current.row_slice(y + dy, dx);
        let wrong = |(dy, dx): (isize, isize)| s.errors.row(y + dy, dx);
        let mut values = [current((-1, 0)); VALUES_3D];
        let mut errors = [wrong((-1, 0)); WRONG_2D];
        if let Some((p1, p2)) = s.previous {
            let from = CURRENT_3D.iter().map(|&k| current(k));
            let from = from.chain(PREVIOUS.iter().map(|&(dy, dx)| p1.row_slice(y + dy, dx)));
            values.iter_mut().zip(from.chain([p2.row_slice(y, 0)])).for_each(|(dst, row)| *dst = row);
            let from = ERRORS_3D.iter().map(|&k| wrong(k));
            let from = from.chain(ERRORS_PREVIOUS.iter().map(|&k| wrong(k)));
            errors.iter_mut().zip(from).for_each(|(dst, row)| *dst = row);
        } else {
            values.iter_mut().zip(CURRENT_2D).for_each(|(dst, k)| *dst = current(k));
            errors.iter_mut().zip(ERRORS_2D).for_each(|(dst, k)| *dst = wrong(k));
        }
        Self { values, errors, three_d: s.previous.is_some() }
    }

    fn rows<'b>(&'b self, reference: &'b [u16], scales: &'b [Scale]) -> InputRows<'b> {
        let (values, wrong) = if self.three_d { (VALUES_3D, WRONG_3D) } else { (VALUES_2D, WRONG_2D) };
        InputRows { values: &self.values[..values], differences: &self.errors[..wrong], reference, scales }
    }
}

fn try_resize<T: Clone + Default>(v: &mut Vec<T>, len: usize) -> Result<(), Error> {
    v.clear();
    v.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
    v.resize(len, T::default());
    Ok(())
}

impl Row {
    pub(super) fn try_new(width: usize) -> Result<Self, Error> {
        let mut row = Self::default();
        try_resize(&mut row.flat, width)?;
        try_resize(&mut row.locals, width)?;
        try_resize(&mut row.r, width)?;
        try_resize(&mut row.a4, width)?;
        try_resize(&mut row.scales, width)?;
        try_resize(&mut row.wanted, width)?;
        try_resize(&mut row.coefficients, width)?;
        let slots = width.checked_add(STRIP).and_then(|n| n.checked_mul(TZ2_INPUTS));
        try_resize(&mut row.inputs, slots.ok_or(Error::TooLarge(usize::MAX))?)?;
        row.columns.try_reserve_exact(width).map_err(|_| Error::TooLarge(width))?;
        Ok(row)
    }

    /// Reference predictions, activities and candidates to the flat flag of
    /// row `y`. Returns whether there are any; the network is wanted for all
    /// other samples.
    pub(super) fn begin(&mut self, s: &Surroundings<'_>, y: usize) -> bool {
        let at = |dy: isize, dx: isize| s.current.row_slice(y as isize + dy, dx);
        let (n, nn, nw, ne) = (at(-1, 0), at(-2, 0), at(-1, -1), at(-1, 1));
        let Self { locals, r, a4, scales, flat, wanted, .. } = self;
        let p = if let Some((p1, _)) = s.previous {
            let (p, pn) = (p1.row_slice(y as isize, 0), p1.row_slice(y as isize - 1, 0));
            reference_row::<true>([n, nn, nw, ne, p, pn], r, a4, flat);
            Some(p)
        } else {
            reference_row::<false>([n, nn, nw, ne, n, n], r, a4, flat);
            None
        };
        for (scale, &a4) in scales.iter_mut().zip(&*a4) {
            *scale = Scale::new(a4);
        }
        let zero = |v: u16| u8::from(v == 0);
        let zeros = n.iter().zip(nw).zip(ne).map(|((&n, &nw), &ne)| zero(n) + zero(nw) + zero(ne));
        let known = r.iter().zip(&*a4).zip(&*scales).zip(zeros);
        let local = |((&r, &a4), &scale): ((&u16, &i32), &Scale), zeros: u8| Local::new(r, a4, scale, zeros);
        if let Some(p) = p {
            locals.iter_mut().zip(known.zip(p)).for_each(|(l, ((k, zeros), &p))| *l = local(k, zeros + zero(p)));
        } else {
            locals.iter_mut().zip(known).for_each(|(l, (k, zeros))| *l = local(k, zeros));
        }
        let mut any = false;
        for (w, &f) in wanted.iter_mut().zip(&*flat) {
            *w = f < 0;
            any |= f >= 0;
        }
        any
    }

    /// Computes the heads the network is wanted for.
    pub(super) fn compute(&mut self, s: &Surroundings<'_>, y: usize, evaluator: &Evaluator) {
        self.columns.clear();
        let Some(start) = self.wanted.iter().position(|&w| w) else { return };
        let end = self.wanted.iter().rposition(|&w| w).map_or(start, |i| i + 1);
        let count = self.wanted[start..end].iter().filter(|&&w| w).count();
        let neighbours = Neighbours::of(s, y);
        let Self { r, scales, wanted, coefficients, inputs, columns, outputs, scratch, .. } = self;
        let Evaluator { network, shifts, .. } = evaluator;
        let rows = neighbours.rows(r, scales);
        if count * 4 >= (end - start) * 3 {
            inputs_into(network.kernel(), &rows, start..end, inputs);
            network.scaled(inputs, end - start, shifts, scratch, &mut coefficients[start..end]);
            wanted[start..end].fill(true);
            return;
        }
        // Only the strips with wanted columns, whose inputs are gathered.
        let mut next = start;
        while next < end {
            if !wanted[next] {
                next += 1;
                continue;
            }
            let first = next.min(r.len().saturating_sub(STRIP));
            let strip = first..(first + STRIP).min(r.len());
            let slot = columns.len() * TZ2_INPUTS;
            inputs_into(network.kernel(), &rows, strip.clone(), &mut inputs[slot..]);
            for x in (next..strip.end).filter(|&x| wanted[x]) {
                let from = slot + (x - first) * TZ2_INPUTS;
                inputs.copy_within(from..from + TZ2_INPUTS, columns.len() * TZ2_INPUTS);
                columns.push(x as u32);
            }
            next = strip.end;
        }
        outputs.resize(columns.len(), Coefficients::default());
        network.scaled(inputs, columns.len(), shifts, scratch, outputs);
        for (&x, c) in columns.iter().zip(outputs) {
            coefficients[x as usize] = *c;
        }
    }

    /// Computes what the output layer of `network` sees of the whole row.
    pub(super) fn activations_into(
        &mut self,
        s: &Surroundings<'_>,
        y: usize,
        network: &Network,
        scratch: &mut tomoz_nn::Scratch,
        out: &mut [i8],
    ) {
        let Self { r, scales, inputs, .. } = self;
        inputs_into(network.kernel(), &Neighbours::of(s, y).rows(r, scales), 0..r.len(), inputs);
        network.activations(inputs, r.len(), scratch, out);
    }

    /// The coefficients of a column that looked flat to a decoder and is not.
    #[cold]
    #[inline(never)]
    pub(super) fn late(
        &self,
        s: &Surroundings<'_>,
        (y, x): (usize, usize),
        evaluator: &Evaluator,
        scratch: &mut tomoz_nn::Scratch,
    ) -> Coefficients {
        let Evaluator { network, shifts, .. } = evaluator;
        let mut inputs = [0; TZ2_INPUTS];
        inputs_into(network.kernel(), &Neighbours::of(s, y).rows(&self.r, &self.scales), x..x + 1, &mut inputs);
        let mut coefficients = [Coefficients::default()];
        network.scaled(&inputs, 1, shifts, scratch, &mut coefficients);
        coefficients[0]
    }
}
