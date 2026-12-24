//! Integer neural network runtime.
//!
//! Tomoz predicts every voxel with a small multilayer perceptron, and the
//! decoder must reproduce the encoder's predictions exactly: a single
//! differing bit anywhere desynchronises the entropy decoder. Floating point
//! cannot promise that across instruction sets, compilers and WebAssembly
//! engines, so the network runs entirely on integers:
//!
//! * weights and activations are 8-bit, accumulators 32-bit;
//! * hidden layers requantise with a rounding right shift and clamp to
//!   `[0, 127]` (a clipped ReLU);
//! * the output layer returns raw 32-bit accumulators. It may also see the
//!   inputs of the network, placed after the activations of the last hidden
//!   layer.
//!
//! [`Network::new`] checks that no accumulator can overflow for any input, so
//! every kernel computes the same function. Kernels for AArch64 (with and
//! without the dot-product extension), x86-64 AVX2 and WebAssembly SIMD are
//! selected at run time and tested against the scalar reference.
//!
//! The binary format of a network ([`Network::from_bytes`]) is part of the
//! Tomoz model format and is stable.

mod head;
mod inputs;
mod kernels;
mod lanes;
mod outputs;
mod transpose;

pub use head::{Left, Limits, Local, Predictions, predict};
pub use inputs::{INPUTS, InputRows, Scale, inputs_into, log2_8};
pub use kernels::Kernel;
pub use lanes::{Four, Lanes, One};
pub use outputs::{OUTPUTS, Shifts};
pub use transpose::transpose_16x16_into;

/// Largest number of inputs or outputs of a layer.
pub const MAX_WIDTH: usize = 256;

/// Largest number of layers.
pub const MAX_LAYERS: usize = 8;

/// Inputs and hidden widths are padded to a multiple of this.
pub const LANES: usize = 16;

/// Bound on the magnitude of any accumulator, checked when a network is
/// built. Leaves room for the rounding term of the requantisation.
const ACC_BOUND: i64 = 1 << 30;

/// Errors raised when a network is built or decoded.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The network has no layers or too many.
    #[error("a network needs 1 to {MAX_LAYERS} layers, got {0}")]
    LayerCount(usize),
    /// A layer is too wide or empty.
    #[error("layer {layer}: width {width} outside 1..={MAX_WIDTH}")]
    Width {
        /// Index of the layer.
        layer: usize,
        /// Offending width.
        width: usize,
    },
    /// Consecutive layers do not connect.
    #[error("layer {layer} expects {expected} inputs but the previous layer has {actual} outputs")]
    Shape {
        /// Index of the layer.
        layer: usize,
        /// Inputs of the layer.
        expected: usize,
        /// Outputs of the previous layer.
        actual: usize,
    },
    /// Weight or bias arrays have the wrong length.
    #[error("layer {0}: weight or bias count does not match its shape")]
    Parameters(usize),
    /// Hidden layers must use the clipped ReLU, the output layer none.
    #[error("layer {0}: invalid activation for its position")]
    Activation(usize),
    /// A requantisation shift is out of range.
    #[error("layer {layer}: shift {shift} outside 0..=24")]
    Shift {
        /// Index of the layer.
        layer: usize,
        /// Offending shift.
        shift: u8,
    },
    /// Some input could overflow a 32-bit accumulator.
    #[error("layer {0}: accumulator could exceed 2^30")]
    Overflow(usize),
    /// The serialised network is malformed.
    #[error("malformed network encoding: {0}")]
    Encoding(&'static str),
}

/// Activation of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// Output layer: the accumulators are returned as they are.
    Linear,
    /// Hidden layer: `clamp((acc + 2^(shift-1)) >> shift, 0, 127)`.
    ClippedRelu,
}

/// A dense layer in its portable, row-major form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    /// Number of inputs.
    pub inputs: usize,
    /// Number of outputs.
    pub outputs: usize,
    /// `outputs × inputs` weights, row by row.
    pub weights: Vec<i8>,
    /// One bias per output.
    pub bias: Vec<i32>,
    /// Requantisation shift (hidden layers).
    pub shift: u8,
    /// Activation.
    pub activation: Activation,
}

/// A validated network, with weights repacked for the selected kernel.
#[derive(Clone, Debug)]
pub struct Network {
    layers: Vec<Layer>,
    packed: Vec<kernels::Packed>,
    kernel: Kernel,
    /// Whether the output layer also sees the inputs of the network.
    skip: bool,
    /// The two parts of such an output layer, for the kernels that use them.
    split: Option<[kernels::Packed; 2]>,
}

/// Reusable buffers for [`Network::forward`].
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    a: Vec<i8>,
    b: Vec<i8>,
    accumulators: Vec<i32>,
}

/// Rounds `n` up to a multiple of [`LANES`].
#[must_use]
pub const fn padded(n: usize) -> usize {
    n.div_ceil(LANES) * LANES
}

/// Samples processed per cache tile in [`Network::forward`]. Keeping each
/// tile small ensures intermediate activations stay in L1D cache regardless of
/// batch width (e.g. 2048-pixel radiographs) and bounds [`Scratch`] size.
const BATCH_TILE: usize = 64;

impl Network {
    /// Validates `layers` and prepares them for the best kernel available on
    /// this machine.
    ///
    /// # Errors
    ///
    /// Any [`Error`] describing why the layers do not form a valid network,
    /// including the possibility of accumulator overflow.
    pub fn new(layers: Vec<Layer>) -> Result<Self, Error> {
        Self::with_kernel(layers, Kernel::detect())
    }

    /// Like [`Network::new`] with an explicit kernel; unsupported kernels fall
    /// back to [`Kernel::Scalar`].
    ///
    /// # Errors
    ///
    /// As [`Network::new`].
    pub fn with_kernel(layers: Vec<Layer>, kernel: Kernel) -> Result<Self, Error> {
        let skip = validate(&layers)?;
        let kernel = if kernel.is_available() { kernel } else { Kernel::Scalar };
        let packed = layers.iter().map(|l| kernels::Packed::new(l, kernel)).collect();
        let split = Self::split(&layers, kernel, skip);
        Ok(Self { layers, packed, kernel, skip, split })
    }

    /// The same network with another output layer.
    ///
    /// # Errors
    ///
    /// As [`Network::new`], and [`Error::Shape`] if `output` does not have
    /// the shape of the layer it replaces.
    pub fn with_output(&self, output: Layer) -> Result<Self, Error> {
        let last = self.layers.len() - 1;
        let old = &self.layers[last];
        if (output.inputs, output.outputs) != (old.inputs, old.outputs) {
            return Err(Error::Shape { layer: last, expected: output.inputs, actual: old.inputs });
        }
        let mut layers = self.layers.clone();
        layers[last] = output;
        validate(&layers)?;
        let mut packed = self.packed.clone();
        packed[last] = kernels::Packed::new(&layers[last], self.kernel);
        let split = Self::split(&layers, self.kernel, self.skip);
        Ok(Self { layers, packed, split, ..self.clone() })
    }

    fn split(layers: &[Layer], kernel: Kernel, skip: bool) -> Option<[kernels::Packed; 2]> {
        let output = layers.last().filter(|_| skip)?;
        kernels::split(kernel, output, output.inputs - layers[0].inputs)
    }

    /// The kernel in use.
    #[must_use]
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The layers in portable form.
    #[must_use]
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Number of inputs.
    #[must_use]
    pub fn inputs(&self) -> usize {
        self.layers[0].inputs
    }

    /// Distance between consecutive samples in the input buffer of
    /// [`Network::forward`]: the number of inputs rounded up to [`LANES`].
    #[must_use]
    pub fn input_stride(&self) -> usize {
        padded(self.inputs())
    }

    /// Number of outputs.
    #[must_use]
    pub fn outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].outputs
    }

    /// Whether the output layer also sees the inputs of the network.
    #[must_use]
    pub fn has_skip(&self) -> bool {
        self.skip
    }

    /// Distance between consecutive samples in the output of
    /// [`Network::activations`]: the inputs of the output layer rounded up to
    /// [`LANES`].
    #[must_use]
    pub fn activation_stride(&self) -> usize {
        self.packed[self.packed.len() - 1].in_pad
    }

    /// Evaluates the network on `batch` samples.
    ///
    /// `inputs` holds `batch` rows of [`Network::input_stride`] values; the
    /// padding at the end of each row must be zero. `out` receives `batch`
    /// rows of [`Network::outputs`] accumulators.
    ///
    /// # Panics
    ///
    /// Panics if the buffers are shorter than `batch` rows.
    pub fn forward(&self, inputs: &[i8], batch: usize, scratch: &mut Scratch, out: &mut [i32]) {
        let stride = self.input_stride();
        let outputs = self.outputs();
        assert!(inputs.len() >= batch * stride, "input buffer too short");
        assert!(out.len() >= batch * outputs, "output buffer too short");
        let n = self.layers.len();
        if n == 1 {
            kernels::linear(self.kernel, &self.packed[0], &self.layers[0], inputs, batch, out);
            return;
        }
        let mut start = 0;
        while start < batch {
            let len = (batch - start).min(BATCH_TILE);
            let src = &inputs[start * stride..(start + len) * stride];
            let dst = &mut out[start * outputs..(start + len) * outputs];
            self.hidden_layers(src, len, scratch);
            self.append_inputs(src, len, scratch);
            kernels::linear(self.kernel, &self.packed[n - 1], &self.layers[n - 1], &scratch.a, len, dst);
            start += len;
        }
    }

    /// Evaluates a network of [`OUTPUTS`] outputs on `batch` samples like
    /// [`Network::forward`] and scales the accumulators.
    ///
    /// # Panics
    ///
    /// Panics if the buffers are shorter than `batch` rows or the network has
    /// another number of outputs.
    pub fn scaled(
        &self,
        inputs: &[i8],
        batch: usize,
        shifts: &Shifts,
        scratch: &mut Scratch,
        out: &mut [[i16; OUTPUTS]],
    ) {
        let stride = self.input_stride();
        assert_eq!(self.outputs(), OUTPUTS, "number of outputs");
        let tiles = inputs[..batch * stride].chunks(BATCH_TILE * stride);
        for (src, dst) in tiles.zip(out[..batch].chunks_mut(BATCH_TILE)) {
            let len = dst.len();
            if let Some([hidden, seen]) = &self.split {
                self.hidden_layers(src, len, scratch);
                if kernels::scaled(self.kernel, [(hidden, &scratch.a), (seen, src)], shifts, dst) {
                    continue;
                }
            }
            let mut accumulators = core::mem::take(&mut scratch.accumulators);
            accumulators.resize(BATCH_TILE * OUTPUTS, 0);
            self.forward(src, len, scratch, &mut accumulators);
            let (rows, _) = accumulators.as_chunks::<OUTPUTS>();
            dst.iter_mut().zip(rows).for_each(|(dst, row)| *dst = shifts.apply(row));
            scratch.accumulators = accumulators;
        }
    }

    /// Evaluates everything but the output layer: `out` receives what that
    /// layer sees of every sample, in rows of [`Network::activation_stride`]
    /// values padded with zeros.
    ///
    /// # Panics
    ///
    /// Panics if the buffers are shorter than `batch` rows.
    pub fn activations(&self, inputs: &[i8], batch: usize, scratch: &mut Scratch, out: &mut [i8]) {
        let (stride, seen) = (self.input_stride(), self.activation_stride());
        assert!(inputs.len() >= batch * stride, "input buffer too short");
        assert!(out.len() >= batch * seen, "output buffer too short");
        if self.layers.len() == 1 {
            out[..batch * seen].copy_from_slice(&inputs[..batch * stride]);
            return;
        }
        let tiles = inputs[..batch * stride].chunks(BATCH_TILE * stride);
        for (src, dst) in tiles.zip(out[..batch * seen].chunks_mut(BATCH_TILE * seen)) {
            let len = src.len() / stride;
            self.hidden_layers(src, len, scratch);
            self.append_inputs(src, len, scratch);
            dst.copy_from_slice(&scratch.a[..dst.len()]);
        }
    }

    /// Leaves in `scratch.a` the last hidden activations of `len` samples.
    fn hidden_layers(&self, src: &[i8], len: usize, scratch: &mut Scratch) {
        let Scratch { a, b, .. } = scratch;
        Self::hidden_into(self.kernel, &self.packed[0], &self.layers[0], src, len, a);
        for i in 1..self.layers.len() - 1 {
            Self::hidden_into(self.kernel, &self.packed[i], &self.layers[i], a, len, b);
            core::mem::swap(a, b);
        }
    }

    /// Adds to the activations in `scratch.a` the inputs of the network, if
    /// the output layer sees them.
    fn append_inputs(&self, src: &[i8], len: usize, scratch: &mut Scratch) {
        if self.skip {
            let Scratch { a, b, .. } = scratch;
            let (stride, seen) = (self.input_stride(), self.activation_stride());
            let hidden = seen - stride;
            if b.len() < len * seen {
                b.resize(len * seen, 0);
            }
            let rows = a.chunks_exact(hidden).zip(src.chunks_exact(stride));
            for (dst, (activations, inputs)) in b[..len * seen].chunks_exact_mut(seen).zip(rows) {
                dst[..hidden].copy_from_slice(activations);
                dst[hidden..].copy_from_slice(inputs);
            }
            core::mem::swap(a, b);
        }
    }

    fn hidden_into(
        kernel: Kernel,
        packed: &kernels::Packed,
        layer: &Layer,
        src: &[i8],
        batch: usize,
        dst: &mut Vec<i8>,
    ) {
        // Kernels write every lane, padding included: no need to clear.
        let n = batch * padded(layer.outputs);
        if dst.len() < n {
            dst.resize(n, 0);
        }
        kernels::hidden(kernel, packed, layer, src, batch, &mut dst[..n]);
    }

    /// Decodes a network from the start of `bytes`; returns it with the
    /// number of bytes read.
    ///
    /// The encoding is: layer count (`u8`), then per layer: inputs (`u16`),
    /// outputs (`u16`), shift (`u8`), activation (`u8`: 0 linear, 1 clipped
    /// ReLU), `outputs × inputs` weights (`i8`), `outputs` biases (`i32`). All
    /// integers are little endian.
    ///
    /// # Errors
    ///
    /// [`Error::Encoding`] for truncated or inconsistent data, or any
    /// validation error.
    pub fn from_bytes(bytes: &[u8]) -> Result<(Self, usize), Error> {
        let mut r = Reader { bytes, pos: 0 };
        let count = usize::from(r.u8()?);
        if count == 0 || count > MAX_LAYERS {
            return Err(Error::LayerCount(count));
        }
        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            let inputs = usize::from(r.u16()?);
            let outputs = usize::from(r.u16()?);
            if inputs == 0 || inputs > MAX_WIDTH || outputs == 0 || outputs > MAX_WIDTH {
                return Err(Error::Encoding("layer width out of range"));
            }
            let shift = r.u8()?;
            let activation = match r.u8()? {
                0 => Activation::Linear,
                1 => Activation::ClippedRelu,
                _ => return Err(Error::Encoding("unknown activation")),
            };
            let weights = r.take(inputs * outputs)?.iter().map(|&b| b as i8).collect();
            let bias = (0..outputs).map(|_| r.i32()).collect::<Result<_, _>>()?;
            layers.push(Layer { inputs, outputs, weights, bias, shift, activation });
        }
        Ok((Self::new(layers)?, r.pos))
    }

    /// Encodes the network in the format read by [`Network::from_bytes`].
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![self.layers.len() as u8];
        for l in &self.layers {
            out.extend_from_slice(&(l.inputs as u16).to_le_bytes());
            out.extend_from_slice(&(l.outputs as u16).to_le_bytes());
            out.push(l.shift);
            out.push(match l.activation {
                Activation::Linear => 0,
                Activation::ClippedRelu => 1,
            });
            out.extend(l.weights.iter().map(|&w| w as u8));
            for b in &l.bias {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        out
    }
}

/// Checks that `layers` form a network; returns whether its output layer
/// also sees the inputs.
fn validate(layers: &[Layer]) -> Result<bool, Error> {
    if layers.is_empty() || layers.len() > MAX_LAYERS {
        return Err(Error::LayerCount(layers.len()));
    }
    let mut skip = false;
    for (i, l) in layers.iter().enumerate() {
        for width in [l.inputs, l.outputs] {
            if width == 0 || width > MAX_WIDTH {
                return Err(Error::Width { layer: i, width });
            }
        }
        let last = i + 1 == layers.len();
        if i > 0 && l.inputs != layers[i - 1].outputs {
            let before = layers[i - 1].outputs;
            // The inputs start at a multiple of `LANES`, as if that were
            // the width of the last hidden layer.
            skip = last && l.inputs == before + layers[0].inputs && before.is_multiple_of(LANES);
            if !skip {
                return Err(Error::Shape { layer: i, expected: l.inputs, actual: before });
            }
        }
        if l.weights.len() != l.inputs * l.outputs || l.bias.len() != l.outputs {
            return Err(Error::Parameters(i));
        }
        if (l.activation == Activation::Linear) != last {
            return Err(Error::Activation(i));
        }
        if l.shift > 24 {
            return Err(Error::Shift { layer: i, shift: l.shift });
        }
        // Inputs of the network span [-128, 127]; hidden activations
        // [0, 127].
        let max_input: i64 = if i == 0 || skip { 128 } else { 127 };
        for (o, row) in l.weights.chunks(l.inputs).enumerate() {
            let bound = i64::from(l.bias[o]).abs() + row.iter().map(|&w| i64::from(w).abs() * max_input).sum::<i64>();
            if bound > ACC_BOUND {
                return Err(Error::Overflow(i));
            }
        }
    }
    Ok(skip)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let s = self.bytes.get(self.pos..self.pos + n).ok_or(Error::Encoding("truncated"))?;
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, Error> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i32(&mut self) -> Result<i32, Error> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// Requantises a hidden accumulator.
#[inline]
#[must_use]
pub fn requantize(acc: i32, shift: u8) -> i8 {
    let v = if shift == 0 { acc } else { (acc + (1 << (shift - 1))) >> shift };
    v.clamp(0, 127) as i8
}
