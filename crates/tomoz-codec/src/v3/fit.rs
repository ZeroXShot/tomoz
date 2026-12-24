//! Fit of a network to the tile being coded.
//!
//! A network is trained on many volumes, and what is best for all of them is
//! not for any. The encoder moves its output layer along the directions of the
//! model (`Directions`) to the point that minimises the code length of some
//! patches of the tile, and the tile says which one it is.
//!
//! The patches are predicted side by side, as if they were a tile, and
//! Newton's method finds the point given what each direction does to the
//! predictions. That depends on the errors of the predictions around a sample,
//! which are those of the network before the fit, so all of it is done twice.
//!
//! Every machine must find the same point: sums are taken in an order that
//! does not change, and floating-point numbers only go through operations
//! that IEEE 754 defines exactly.

use std::array::from_fn;

use tomoz_nn::{Activation, Layer, Network, OUTPUTS, Scratch, log2_8};

use crate::Error;
use crate::tile::TileGeom;

use super::context::{Row, Surroundings};
use super::entropy::{STRIPS, Sink};
use super::lanes::{F, LANE};
use super::tile::{RowEncoder, Slices};
use super::{Evaluator, Evaluators};

/// Rows and columns of a patch whose samples the point is fitted to.
const ROWS: usize = 16;
const COLUMNS: usize = 32;
/// Rows above them and columns on both sides that are only looked at; there is
/// also a row below.
const MARGIN: usize = 4;
const HEIGHT: usize = MARGIN + ROWS + 1;
pub(super) const WIDTH: usize = MARGIN + COLUMNS + MARGIN;

/// Samples of the tile per patch, about, and limits to the number of patches,
/// which are shared out among the strips. Smaller tiles are left alone: they
/// would take too long for what they gain.
const SAMPLES_PER_PATCH: usize = 1 << 18;
const LEAST_PATCHES: usize = STRIPS;
const MOST_PATCHES: usize = 4 * STRIPS;
const LEAST_SAMPLES: usize = 1 << 19;
/// Places that are tried for every patch.
const TRIES: usize = 4;

/// Newton steps with the errors of the network before the fit and with those
/// of the one it leads to.
const STEPS: [usize; 2] = [2, 1];
/// Largest change of a coordinate in a step.
const LONGEST: f64 = 3.0;
/// Units of the coordinates: the points of the volumes a model was trained on
/// have variance one.
const UNIT: f64 = 16.0;
/// How many samples of a patch, which are alike, tell as much as one of them
/// would by itself.
const REDUNDANCY: f64 = 2.0;
/// Share of the probability spread over the whole range of the samples, as
/// escape codes do.
const TAIL: f32 = 1.0 / 1024.0;

/// Bits that the outputs are divided by: the head takes them as an offset of
/// the mean in units of the activity, weights of four times the distances to
/// three samples, a weight of an error and what gives the log-scale, in
/// octaves.
const OUTPUT_BITS: [i32; OUTPUTS] = [13, 15, 15, 15, 11, 11, 12, 12];
/// The outputs that give the mean; the others give the scale.
const MEAN: usize = 5;

/// Reads the mapped values of a row of a patch, from the place `[z, y, x]` of
/// the tile on.
type ReadValues<'a> = dyn Fn([usize; 3], &mut [u16; WIDTH]) -> Result<(), Error> + 'a;

/// `2^n` for small exponents.
fn exp2(n: i32) -> f32 {
    f32::from_bits(((127 + n) as u32) << 23)
}

/// The points that suit a tile for the 2-D and the 3-D network, without the
/// zeros at the end. Only the network of most samples is moved.
pub(super) fn fit(
    evaluators: &Evaluators,
    geom: TileGeom,
    max: i32,
    read: &ReadValues<'_>,
) -> Result<[Vec<i8>; 2], Error> {
    let three_d = geom.depth > 1;
    let evaluator = evaluators.of_slice(usize::from(three_d));
    let none = [Vec::new(), Vec::new()];
    let small = geom.height < HEIGHT || geom.width < WIDTH || geom.samples() < LEAST_SAMPLES;
    if small || evaluator.directions.moves.is_empty() {
        return Ok(none);
    }
    let Some(mosaic) = Mosaic::read(geom, three_d, read)? else { return Ok(none) };
    let moves = &evaluator.directions.moves;
    let mut point = Vec::new();
    // Code lengths of the patches with the network at the points it goes
    // through, the origin first.
    let mut lengths = Vec::with_capacity(STEPS.len() + 1);
    for steps in STEPS {
        let samples = mosaic.samples(&evaluator.at(&point)?, max)?;
        let terms = Terms::new(evaluator, moves, &samples)?;
        let mut coordinates: Vec<f64> = point.iter().map(|&p| f64::from(p) / UNIT).collect();
        coordinates.resize(moves.len(), 0.0);
        // The second derivatives change little.
        let mut curvature = None;
        for i in 0..steps {
            let (bits, gradient) = terms.slopes(&coordinates, max, &mut curvature);
            if i == 0 {
                lengths.push((bits, point.clone()));
            }
            step(&mut coordinates, gradient, curvature.as_ref().expect("found with the slopes"));
        }
        point = coordinates.iter().map(|&c| (c * UNIT).round().clamp(-127.0, 127.0) as i8).collect();
    }
    // Errors that feed back into the predictions may make a point worse than
    // it looked with the errors of the previous one.
    let evaluator = evaluator.at(&point)?;
    let samples = mosaic.samples(&evaluator, max)?;
    lengths.push((Terms::new(&evaluator, &[], &samples)?.slopes(&[], max, &mut None).0, point));
    let origin = lengths[0].0;
    let (bits, mut point) = lengths.into_iter().reduce(|a, b| if b.0 < a.0 { b } else { a }).expect("not empty");
    point.truncate(point.iter().rposition(|&p| p != 0).map_or(0, |i| i + 1));
    // What it saves in the other samples is less than in these.
    let saved = (origin - bits) / mosaic.looked_at() as f64 * geom.samples() as f64;
    if saved < 16.0 * (point.len() + 1) as f64 {
        return Ok(none);
    }
    Ok(if three_d { [Vec::new(), point] } else { [point, Vec::new()] })
}

/// Patches of a tile side by side, with the slices before theirs.
struct Mosaic {
    depth: usize,
    width: usize,
    values: Vec<u16>,
}

impl Mosaic {
    /// Reads patches spread evenly over a tile, where samples differ. `None`
    /// if there are few such places.
    fn read(geom: TileGeom, three_d: bool, read: &ReadValues<'_>) -> Result<Option<Self>, Error> {
        // Multiples of the powers of the inverse of the plastic number of
        // three dimensions, which are spread evenly.
        const STEP: [u64; 3] = [0xD1B5_4A32_D192_ED03, 0xABC9_8388_FB8F_AC03, 0x8CB9_2BA7_2F3D_8DD7];
        let count = (geom.samples() / SAMPLES_PER_PATCH).clamp(LEAST_PATCHES, MOST_PATCHES);
        // The errors in the first slice are not those of the 3-D network.
        let first = if three_d { 2.min(geom.depth - 1) } else { 0 };
        let sides = [geom.depth - first, geom.height - HEIGHT + 1, geom.width - WIDTH + 1];
        let mut places = Vec::with_capacity(count);
        for i in 0..(TRIES * count) as u64 {
            let [z, y, x] = from_fn(|d| {
                let at = (1u64 << 63).wrapping_add(STEP[d].wrapping_mul(i));
                ((u128::from(at) * sides[d] as u128) >> 64) as usize
            });
            let z = z + first;
            let mut row = [0; WIDTH];
            let mut changes = 0;
            for r in 0..ROWS {
                read([z, y + MARGIN + r, x], &mut row)?;
                changes += row[MARGIN..][..COLUMNS].windows(2).filter(|w| w[0] != w[1]).count();
            }
            if changes * 3 > ROWS * COLUMNS {
                places.push([z, y, x]);
                if places.len() == count {
                    break;
                }
            }
        }
        places.truncate(places.len() / STRIPS * STRIPS);
        if places.is_empty() {
            return Ok(None);
        }
        // Two slices are predicted, each from the two before it.
        let depth = if three_d { 4 } else { 1 };
        let width = places.len() * WIDTH;
        let mut values = vec![0; depth * HEIGHT * width];
        for (i, slice) in values.chunks_exact_mut(HEIGHT * width).enumerate() {
            for (y, row) in slice.chunks_exact_mut(width).enumerate() {
                for (patch, &[z, y0, x0]) in row.as_chunks_mut::<WIDTH>().0.iter_mut().zip(&places) {
                    read([(z + i).saturating_sub(depth - 1), y0 + y, x0], patch)?;
                }
            }
        }
        Ok(Some(Self { depth, width, values }))
    }

    /// Number of samples that the fit looks at.
    fn looked_at(&self) -> usize {
        self.width / WIDTH * ROWS * COLUMNS
    }

    /// Predicts the patches like a tile and collects their samples.
    fn samples(&self, evaluator: &Evaluator, max: i32) -> Result<Samples, Error> {
        let (network, w, three_d) = (&evaluator.network, self.width, self.depth > 1);
        let output = network.layers().last().expect("networks have layers").clone();
        let output = Network::with_kernel(vec![output], network.kernel()).map_err(|e| Error::Model(e.to_string()))?;
        let seen = network.activation_stride();
        let mut samples = Samples { groups: Vec::new(), activations: Vec::new() };
        let mut slices = Slices::try_new(HEIGHT, w, i32::from(self.values[0]))?;
        let mut row = Row::try_new(w)?;
        let mut notes = Notes { next: [0; STRIPS], nonzero: [false; STRIPS], states: vec![State::Known; w] };
        let (mut errors, mut activations) = (vec![0; w], vec![0; w * seen]);
        let mut scratch = Scratch::default();
        for (z, slice) in self.values.chunks_exact(HEIGHT * w).enumerate() {
            let last = z + 1 == self.depth;
            for (y, values) in slice.chunks_exact(w).enumerate() {
                slices.begin_row(y);
                if z + 2 < self.depth || (last && y == MARGIN + ROWS) {
                    errors.fill(0);
                    slices.end_row(y, values, &errors);
                    continue;
                }
                let around: Surroundings<'_> = slices.around(z);
                let north = around.current.row_slice(y as isize - 1, 0)[0];
                let coder = RowEncoder { values, north, three_d, max };
                let flat = row.begin(&around, y);
                let wanted = last && y >= MARGIN;
                if wanted {
                    row.activations_into(&around, y, network, &mut scratch, &mut activations);
                    output.scaled(&activations, w, &evaluator.shifts, &mut scratch, &mut row.coefficients);
                } else {
                    if flat {
                        coder.find_edges(&mut row);
                    }
                    row.compute(&around, y, evaluator);
                }
                notes.next = from_fn(|i| i * (w / STRIPS));
                if flat {
                    coder.row::<true>(&row, &mut notes, &mut errors);
                } else {
                    coder.row::<false>(&row, &mut notes, &mut errors);
                }
                if wanted {
                    for x in (0..w).step_by(LANE).filter(|x| (MARGIN..MARGIN + COLUMNS).contains(&(x % WIDTH))) {
                        samples.push(values, &errors, &row, &notes.states, x, max);
                        samples.activations.extend_from_slice(&activations[x * seen..(x + LANE) * seen]);
                    }
                }
                slices.end_row(y, values, &errors);
            }
            slices.end_slice();
        }
        Ok(samples)
    }
}

/// How a sample is coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// By a flag.
    Known,
    /// As a number, after a flag that says it is not zero.
    Nonzero,
    /// As a number.
    Any,
}

/// Takes the place of the entropy coder to note the states of a row.
struct Notes {
    /// The next sample of every strip, and whether it is known not to be zero.
    next: [usize; STRIPS],
    nonzero: [bool; STRIPS],
    states: Vec<State>,
}

impl Notes {
    fn put(&mut self, strip: usize, state: State) {
        self.states[self.next[strip]] = state;
        self.next[strip] += 1;
        self.nonzero[strip] = false;
    }
}

impl Sink for Notes {
    fn flat(&mut self, strip: usize, _: i32, differs: bool) {
        if !differs {
            self.put(strip, State::Known);
        }
    }

    fn zero(&mut self, strip: usize, _: i32, differs: bool) {
        self.nonzero[strip] = true;
        if !differs {
            self.put(strip, State::Known);
        }
    }

    fn number(&mut self, strip: usize, _: i32, _: i32) {
        self.put(strip, if self.nonzero[strip] { State::Nonzero } else { State::Any });
    }
}

/// Samples and what the output layer sees of each.
struct Samples {
    groups: Vec<Group>,
    activations: Vec<i8>,
}

/// Eight samples and what the head predicts them from, relative to the
/// reference prediction and in units of the activity.
#[derive(Clone, Copy, Debug)]
struct Group {
    sample: F,
    /// What the outputs of the network are multiplied by: the constant, four
    /// times the distances to the samples on the left and the error of the
    /// first one give the mean; the constant and the logarithms of the
    /// activity together with that distance and with the error, less that of
    /// the activity, give the log-scale.
    basis: [F; OUTPUTS],
    activity: F,
    /// Inverse of the scale that the head starts from.
    inverse: F,
    /// 0 for samples at the end of their range, where all the probability
    /// beyond them counts, else 1.
    above: F,
    below: F,
    /// 0 for samples that a flag codes.
    present: F,
}

impl Samples {
    /// Adds the eight samples of a row from column `x` on.
    fn push(&mut self, values: &[u16], errors: &[i16], row: &Row, states: &[State], x: usize, max: i32) {
        let of = |f: &dyn Fn(usize) -> f32| F::from_fn(|i| f(x + i));
        let bit = |b: bool| if b { 1.0 } else { 0.0 };
        let reference = |x: usize| i32::from(row.r[x]);
        let west = |x: usize, k: usize| i32::from(values[x - k]) - reference(x);
        let error = |x: usize| i32::from(errors[x - 1]);
        let log = |v: i32| log2_8(v as u32) as f32 / 8.0;
        let activity = of(&|x| row.a4[x] as f32);
        let of_activity = of(&|x| log(row.a4[x]));
        let ln2 = F::splat(std::f32::consts::LN_2);
        let near = |k: usize| of(&|x| (4 * west(x, k)) as f32) / activity;
        let basis = [
            F::splat(1.0),
            near(1),
            near(2),
            near(3),
            of(&|x| error(x) as f32) * F::splat(0.25) / activity,
            F::splat(1.0),
            of(&|x| log(row.a4[x] + 4 * west(x, 1).abs())) - of_activity,
            of(&|x| log(row.a4[x] + 4 * error(x).abs())) - of_activity,
        ];
        self.groups.push(Group {
            sample: of(&|x| (i32::from(values[x]) - reference(x)) as f32) / activity,
            basis,
            activity,
            inverse: ((F::splat(2.0) - of_activity) * ln2).exp(),
            above: of(&|x| bit(i32::from(values[x]) < max)),
            below: of(&|x| bit(i32::from(values[x]) > i32::from(states[x] == State::Nonzero))),
            present: of(&|x| bit(states[x] != State::Known)),
        });
    }
}

/// Derivatives of the code length of eight samples, in nats.
struct Derivatives {
    mean: F,
    scale: F,
    /// Second derivatives, about.
    mean_twice: F,
    scale_twice: F,
    bits: F,
}

impl Group {
    /// Derivatives with respect to the mean and to the log-scale at a point.
    #[inline(always)]
    fn derivatives(&self, [mean, log_scale]: [F; 2], tail: F) -> Derivatives {
        let (one, half) = (F::splat(1.0), F::splat(0.5));
        let ln2 = F::splat(std::f32::consts::LN_2);
        // Width of a unit in scales, then of the activity.
        let unit = (self.inverse * (F::splat(0.0) - log_scale * ln2).exp()).clamp(1.0 / 65536.0, 8.0);
        let relative = unit * self.activity;
        let distance = ((self.sample - mean) * relative).clamp(-1e6, 1e6);
        let (upper, lower) = (distance + half * unit, distance - half * unit);
        // Probabilities beyond both sides of the sample and the rest of each.
        let (up, down) = (upper.exp(), (F::splat(0.0) - lower).exp());
        let (above, below) = (one / (one + up), one / (one + down));
        let slope = below - above;
        let not_above = one - self.above + self.above * up * above;
        let not_below = one - self.below + self.below * down * below;
        let (above, below) = (above * self.above, below * self.below);
        let growth = unit.exp();
        let (rise, inside) = (growth - one, self.above * self.below);
        let within = not_above * not_below * (one - inside + inside * rise / growth);
        let robust = self.present * within / (within + tail);
        let bent = distance * slope + half * distance * distance * (one - slope * slope);
        Derivatives {
            mean: robust * (above - below) * relative,
            scale: robust * (upper * above - lower * below + inside * unit / rise) * ln2,
            mean_twice: robust * relative * relative / (F::splat(3.0) + unit * unit),
            scale_twice: robust * (F::splat(0.4805) * bent).max(F::splat(0.35)),
            bits: F::splat(0.0) - self.present * (within + tail).log2(),
        }
    }
}

/// What the output layer and every direction add to the mean and to the
/// log-scale of the samples.
struct Terms<'a> {
    samples: &'a Samples,
    /// Of every group: first those of the layer, then of each direction.
    values: Vec<[F; 2]>,
    count: usize,
}

impl<'a> Terms<'a> {
    fn new(evaluator: &Evaluator, moves: &[(Vec<i8>, [i32; OUTPUTS])], samples: &'a Samples) -> Result<Self, Error> {
        let network = &evaluator.network;
        let output = network.layers().last().expect("networks have layers");
        // All of them make a single layer.
        let mut layer = output.clone();
        for (weights, bias) in moves {
            layer.weights.extend_from_slice(weights);
            layer.bias.extend_from_slice(bias);
        }
        layer.outputs = OUTPUTS * (moves.len() + 1);
        let layer = Layer { activation: Activation::Linear, ..layer };
        let layer = Network::with_kernel(vec![layer], network.kernel()).map_err(|e| Error::Model(e.to_string()))?;
        let (seen, outputs, count) = (network.activation_stride(), layer.outputs(), moves.len() + 1);
        let shifts = evaluator.shifts.values();
        let of_layer: [F; OUTPUTS] = from_fn(|k| F::splat(exp2(-i32::from(shifts[k]) - OUTPUT_BITS[k])));
        let of_move = F::splat(UNIT as f32 * exp2(-i32::from(evaluator.directions.shift)));
        let mut accumulators = vec![0; LANE * outputs];
        let mut scratch = Scratch::default();
        let mut values = Vec::with_capacity(samples.groups.len() * count);
        for (group, activations) in samples.groups.iter().zip(samples.activations.chunks_exact(LANE * seen)) {
            layer.forward(activations, LANE, &mut scratch, &mut accumulators);
            for term in 0..count {
                let of = |k: usize| {
                    let output = F::from_fn(|i| accumulators[i * outputs + term * OUTPUTS + k] as f32);
                    output * of_layer[k] * group.basis[k]
                };
                let mean = (1..MEAN).fold(of(0), |sum, k| sum + of(k));
                let scale = (MEAN + 1..OUTPUTS).fold(of(MEAN), |sum, k| sum + of(k));
                values.push(if term == 0 { [mean, scale] } else { [mean * of_move, scale * of_move] });
            }
        }
        Ok(Self { samples, values, count })
    }

    /// Code length of the samples at a point, in bits, and its derivatives with
    /// respect to the coordinates, in nats. Also finds the second derivatives
    /// if `curvature` is not known.
    fn slopes(&self, coordinates: &[f64], max: i32, curvature: &mut Option<Curvature>) -> (f64, Vec<f64>) {
        let tail = F::splat(TAIL / (max as f32 + 1.0));
        let n = self.count - 1;
        let mut bits = F::splat(0.0);
        let mut gradient = vec![F::splat(0.0); n];
        let mut squares = curvature.is_none().then(|| vec![F::splat(0.0); n * n]);
        let coordinates: Vec<F> = coordinates.iter().map(|&c| F::splat(c as f32)).collect();
        for (group, terms) in self.samples.groups.iter().zip(self.values.chunks_exact(self.count)) {
            let (&base, moves) = terms.split_first().expect("the layer comes first");
            let at = moves.iter().zip(&coordinates).fold(base, |at, (m, &c)| [at[0] + c * m[0], at[1] + c * m[1]]);
            let d = group.derivatives(at, tail);
            bits = bits + d.bits;
            for (sum, m) in gradient.iter_mut().zip(moves) {
                *sum = *sum + d.mean * m[0] + d.scale * m[1];
            }
            if let Some(squares) = &mut squares {
                for (i, m) in moves.iter().enumerate() {
                    let [mean, scale] = [d.mean_twice * m[0], d.scale_twice * m[1]];
                    for (sum, other) in squares[i * n..=i * n + i].iter_mut().zip(moves) {
                        *sum = *sum + mean * other[0] + scale * other[1];
                    }
                }
            }
        }
        let total = |v: F| v.0.iter().map(|&v| f64::from(v)).sum::<f64>();
        if let Some(squares) = squares {
            *curvature = Some(Curvature::new(n, squares.into_iter().map(total).collect()));
        }
        (total(bits), gradient.into_iter().map(total).collect())
    }
}

/// Moves `coordinates` to where the code length would be least if its second
/// derivatives were `curvature` everywhere, given how likely points are.
fn step(coordinates: &mut [f64], mut gradient: Vec<f64>, curvature: &Curvature) {
    gradient.iter_mut().zip(&*coordinates).for_each(|(g, &c)| *g += REDUNDANCY * c);
    curvature.solve(&mut gradient);
    let longest = gradient.iter().fold(LONGEST, |m, v| if v.abs() > m { v.abs() } else { m });
    coordinates.iter_mut().zip(gradient).for_each(|(c, v)| *c -= v * (LONGEST / longest));
}

/// Second derivatives of the code length and of how unlikely a point is.
struct Curvature {
    n: usize,
    /// Cholesky decomposition: row by row, a lower triangular matrix.
    l: Vec<f64>,
}

impl Curvature {
    /// `l` has the second derivatives of the code length, row by row up to
    /// the diagonal.
    fn new(n: usize, mut l: Vec<f64>) -> Self {
        for i in 0..n {
            let (above, rest) = l.split_at_mut(i * n);
            let row = &mut rest[..=i];
            for j in 0..i {
                let known: f64 = row[..j].iter().zip(&above[j * n..]).map(|(a, b)| a * b).sum();
                row[j] = (row[j] - known) / above[j * (n + 1)];
            }
            let known: f64 = row[..i].iter().map(|a| a * a).sum();
            // At least what is added, but for the rounding.
            row[i] = (row[i] + REDUNDANCY - known).max(REDUNDANCY / 2.0).sqrt();
        }
        Self { n, l }
    }

    /// Replaces `x` by its product with the inverse of the matrix.
    fn solve(&self, x: &mut [f64]) {
        let (n, l) = (self.n, &self.l);
        for i in 0..n {
            let known: f64 = l[i * n..][..i].iter().zip(&*x).map(|(a, b)| a * b).sum();
            x[i] = (x[i] - known) / l[i * (n + 1)];
        }
        for i in (0..n).rev() {
            x[i] /= l[i * (n + 1)];
            let (before, value) = (&l[i * n..][..i], x[i]);
            x[..i].iter_mut().zip(before).for_each(|(v, a)| *v -= a * value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Directions, ModelSet};
    use crate::source::InMemory;
    use std::sync::Arc;
    use tomoz_nn::Kernel;

    /// Untrained networks that may be moved along what they would need.
    fn evaluators(kernel: Kernel) -> Evaluators {
        let mut evaluators = Evaluators::new(&ModelSet::untrained()).expect("valid models");
        for (evaluator, seed) in [(&mut evaluators.two_d, 1), (&mut evaluators.three_d, 2)] {
            let layers = evaluator.network.layers().to_vec();
            let weights = layers[1].weights.len();
            let mut next = numbers(seed);
            let mut moves: Vec<_> = (0..12)
                .map(|_| (vec![0; weights].into_iter().map(|_: i8| (next() % 9) as i8 - 4).collect(), [0; OUTPUTS]))
                .collect();
            // The weight of the sample to the left and the scale.
            moves[3].1[1] = 3000;
            moves[7].1[5] = 200;
            evaluator.directions = Arc::new(Directions { shift: 4, moves });
            evaluator.network = Network::with_kernel(layers, kernel).expect("valid network");
        }
        evaluators
    }

    fn numbers(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x >> 20
        }
    }

    /// Noise that is alike along rows.
    fn samples(geom: TileGeom) -> Vec<u16> {
        let mut next = numbers(3);
        let mut value = 500;
        let of = |_| {
            value = (value * 7 + 500 + (next() % 401) as i64 - 200) / 8;
            value as u16
        };
        (0..geom.samples()).map(of).collect()
    }

    #[test]
    fn points_have_no_more_coordinates_than_directions() {
        let evaluators = evaluators(Kernel::Scalar);
        assert!(evaluators.at([&[1; 12], &[-128; 12]]).is_ok());
        assert!(evaluators.at([&[0; 13], &[]]).is_err());
        assert!(evaluators.at([&[], &[0; 13]]).is_err());
    }

    #[test]
    fn tiles_get_smaller_and_every_kernel_finds_the_same_point() {
        for (depth, height, width) in [(1, 512, 1024), (5, 352, 304)] {
            let geom = TileGeom { z0: 0, y0: 0, depth, height, width };
            let samples = samples(geom);
            let max = i32::from(*samples.iter().max().expect("not empty"));
            let mut coded = Vec::new();
            let kernels = [Kernel::Scalar, Kernel::Neon, Kernel::NeonDot, Kernel::Avx2, Kernel::Wasm128];
            for kernel in kernels.into_iter().filter(|k| k.is_available()) {
                let mut source = InMemory::new(&samples, geom.height, geom);
                let mut code = |evaluators: &Evaluators| {
                    let values = super::super::Values { offset: 0, rank: None, max };
                    super::super::encode(&mut source, geom, values, evaluators).expect("valid tile").stream
                };
                let mut evaluators = evaluators(kernel);
                let fitted = code(&evaluators);
                let point = usize::from(fitted[if depth == 1 { 5 } else { 6 }]);
                assert!(point > 7, "{kernel:?}: {point} coordinates");
                evaluators.two_d.directions = Arc::default();
                evaluators.three_d.directions = Arc::default();
                let without = code(&evaluators).len();
                assert!(fitted.len() * 100 < without * 98, "{kernel:?}: {} bytes instead of {without}", fitted.len());
                coded.push(fitted);
            }
            assert!(coded.iter().all(|c| *c == coded[0]));
        }
    }

    #[test]
    fn slopes_are_derivatives() {
        let mut next = numbers(9);
        let mut uniform = |low: f32, high: f32| F::from_fn(|_| low + (high - low) * (next() % 10_000) as f32 / 1e4);
        for i in 0..200 {
            let activity = uniform(4.0, 400.0);
            let one = F::splat(1.0);
            let end = |here: bool| F::splat(if here { 0.0 } else { 1.0 });
            let group = Group {
                sample: uniform(-3.0, 3.0),
                basis: [one; OUTPUTS],
                activity,
                inverse: uniform(0.5, 4.0) / activity,
                above: end(i % 5 == 1),
                below: end(i % 5 == 2),
                present: one,
            };
            let (at, tail) = ([uniform(-1.0, 1.0), uniform(-1.5, 1.5)], F::splat(1e-6));
            let found = group.derivatives(at, tail);
            for (k, slope) in [found.mean, found.scale].into_iter().enumerate() {
                let bits = |step: f32| {
                    let mut at = at;
                    at[k] = at[k] + F::splat(step);
                    group.derivatives(at, tail).bits
                };
                let h = 1.0 / 128.0;
                let (more, less) = (bits(h), bits(-h));
                for i in 0..LANE {
                    let want = (more.0[i] - less.0[i]) / (2.0 * h) * std::f32::consts::LN_2;
                    assert!((slope.0[i] - want).abs() < 0.02 * (1.0 + want.abs()), "{} instead of {want}", slope.0[i]);
                }
            }
            assert!(found.mean_twice.0.iter().chain(&found.scale_twice.0).all(|&v| v >= 0.0));
        }
    }

    #[test]
    fn curvatures_are_inverted() {
        // The product of a matrix and its transpose, plus the prior.
        let a = [[3.0, 0.0, 0.0], [1.0, 2.0, 0.0], [-2.0, 0.5, 1.0]];
        let product = |i: usize, j: usize| (0..3).map(|k| a[i][k] * a[j][k]).sum::<f64>();
        let l = (0..9).map(|k| if k % 3 <= k / 3 { product(k / 3, k % 3) } else { 0.0 }).collect();
        let curvature = Curvature::new(3, l);
        let want = [1.0, -2.0, 0.25];
        let mut x: Vec<f64> =
            (0..3).map(|i| (0..3).map(|j| product(i, j) * want[j]).sum::<f64>() + REDUNDANCY * want[i]).collect();
        curvature.solve(&mut x);
        assert!(x.iter().zip(want).all(|(x, want)| (x - want).abs() < 1e-12), "{x:?}");
    }
}
