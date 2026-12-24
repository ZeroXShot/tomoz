//! Layer kernels and their dispatch.
//!
//! Every kernel computes exactly the same integers as [`scalar`]; the SIMD
//! kernels only change the order of additions, which is exact for integers
//! that cannot overflow (guaranteed by [`crate::Network::new`]).

use crate::{LANES, Layer, OUTPUTS, Shifts, padded};

mod scalar;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

/// An implementation of the layer arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// Portable reference.
    Scalar,
    /// AArch64 Advanced SIMD with 16-bit multiply-accumulate.
    Neon,
    /// AArch64 Advanced SIMD with the 8-bit dot-product extension.
    NeonDot,
    /// x86-64 AVX2.
    Avx2,
    /// WebAssembly 128-bit SIMD.
    Wasm128,
    /// WebAssembly 128-bit SIMD with 8-bit multiplications, which only x86
    /// processors do not have.
    Wasm128Mul8,
}

/// Every kernel, the scalar reference first.
const KERNELS: [Kernel; 6] =
    [Kernel::Scalar, Kernel::Neon, Kernel::NeonDot, Kernel::Avx2, Kernel::Wasm128, Kernel::Wasm128Mul8];

impl Kernel {
    /// The fastest kernel supported by this machine, unless the environment
    /// variable `TOMOZ_KERNEL` names another available one (see
    /// [`Kernel::name`]). Every kernel computes the same results; forcing one
    /// is for tests, benchmarks and diagnosis.
    #[must_use]
    pub fn detect() -> Self {
        let forced = std::env::var("TOMOZ_KERNEL").ok().and_then(|n| Self::from_name(&n));
        if let Some(k) = forced.filter(|k| k.is_available()) {
            return k;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let wasm = if wasm::x86_host() { Self::Wasm128 } else { Self::Wasm128Mul8 };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let wasm = Self::Wasm128;
        [Self::NeonDot, Self::Neon, Self::Avx2, wasm].into_iter().find(|k| k.is_available()).unwrap_or(Self::Scalar)
    }

    /// Lower-case name: `scalar`, `neon`, `neon-dot`, `avx2`, `wasm128` or
    /// `wasm128-mul8`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::NeonDot => "neon-dot",
            Self::Avx2 => "avx2",
            Self::Wasm128 => "wasm128",
            Self::Wasm128Mul8 => "wasm128-mul8",
        }
    }

    /// The kernel called `name` (see [`Kernel::name`]).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        KERNELS.into_iter().find(|k| k.name() == name)
    }

    /// Whether this machine can run the kernel.
    #[must_use]
    pub fn is_available(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => true,
            #[cfg(target_arch = "aarch64")]
            Self::NeonDot => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::Wasm128 | Self::Wasm128Mul8 => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// Every kernel this machine can run, the scalar reference first.
    #[must_use]
    pub fn available() -> Vec<Self> {
        KERNELS.into_iter().filter(|k| k.is_available()).collect()
    }

    /// Runs `f` compiled for the instructions of the kernel, as far as the
    /// compiler can inline it.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        #[cfg(target_arch = "x86_64")]
        if self == Self::Avx2 && self.is_available() {
            #[target_feature(enable = "avx2")]
            fn avx2<R>(f: impl FnOnce() -> R) -> R {
                f()
            }
            // SAFETY: the CPU supports AVX2.
            return unsafe { avx2(f) };
        }
        f()
    }

    /// The kernel for `layer`: 16 bits hold the sum of two 8-bit products
    /// unless they are of -128 and -128.
    fn suited(self, layer: &Layer) -> Self {
        if self == Self::Wasm128Mul8 && layer.weights.contains(&i8::MIN) { Self::Wasm128 } else { self }
    }
}

/// Weights of one layer in the layout a kernel reads.
#[derive(Clone, Debug)]
pub(crate) struct Packed {
    /// Inputs rounded up to a multiple of 16.
    pub in_pad: usize,
    /// Outputs rounded up to a multiple of 16.
    pub out_pad: usize,
    /// Biases, `out_pad` of them (zero beyond the real outputs).
    pub bias: Vec<i32>,
    /// Row-major `out_pad × in_pad` weights (scalar kernel), or interleaved
    /// (`Neon`, `NeonDot`, `Wasm128Mul8`).
    pub w8: Vec<i8>,
    /// Interleaved 16-bit weights (`Avx2`, `Wasm128`).
    pub w16: Vec<i16>,
    /// Whether some weight is −128.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub extremes: bool,
}

impl Packed {
    pub(crate) fn new(layer: &Layer, kernel: Kernel) -> Self {
        let in_pad = padded(layer.inputs);
        let out_pad = padded(layer.outputs);
        let w = |o: usize, i: usize| -> i8 {
            if o < layer.outputs && i < layer.inputs { layer.weights[o * layer.inputs + i] } else { 0 }
        };
        let mut bias = layer.bias.clone();
        bias.resize(out_pad, 0);
        let extremes = layer.weights.contains(&i8::MIN);
        let mut p = Self { in_pad, out_pad, bias, w8: Vec::new(), w16: Vec::new(), extremes };
        match kernel.suited(layer) {
            Kernel::Scalar => {
                p.w8 = (0..out_pad).flat_map(|o| (0..in_pad).map(move |i| (o, i))).map(|(o, i)| w(o, i)).collect();
            }
            Kernel::NeonDot => {
                // [output block of 8][input block of 16][lane 0..4][half 0..2][4 outputs × 4 inputs]
                // Streams linearly in 32-byte pairs (outputs o8..o8+4 and o8+4..o8+8) per SDOT lane.
                p.w8.reserve(out_pad * in_pad);
                for o8 in (0..out_pad).step_by(8) {
                    for g16 in (0..in_pad).step_by(16) {
                        for lane in 0..4 {
                            let i0 = g16 + lane * 4;
                            for half in 0..2 {
                                let o4 = o8 + half * 4;
                                for o in o4..o4 + 4 {
                                    for i in i0..i0 + 4 {
                                        p.w8.push(w(o, i));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Kernel::Neon => {
                // [output block of 4][input block of 16][4 outputs × 16 inputs]
                p.w8.reserve(out_pad * in_pad);
                for o4 in (0..out_pad).step_by(4) {
                    for g16 in (0..in_pad).step_by(16) {
                        for o in o4..o4 + 4 {
                            for i in g16..g16 + 16 {
                                p.w8.push(w(o, i));
                            }
                        }
                    }
                }
            }
            Kernel::Wasm128Mul8 => {
                // [output block of 8][input pair][8 outputs × 2 inputs]
                p.w8.reserve(out_pad * in_pad);
                for o8 in (0..out_pad).step_by(8) {
                    for i in (0..in_pad).step_by(2) {
                        p.w8.extend((o8..o8 + 8).flat_map(|o| [w(o, i), w(o, i + 1)]));
                    }
                }
            }
            Kernel::Avx2 | Kernel::Wasm128 => {
                // [output block of B][input pair][B outputs × 2 inputs]
                let b = if kernel == Kernel::Avx2 { 8 } else { 4 };
                for ob in (0..out_pad).step_by(b) {
                    for i in (0..in_pad).step_by(2) {
                        for o in ob..ob + b {
                            p.w16.push(i16::from(w(o, i)));
                            p.w16.push(i16::from(w(o, i + 1)));
                        }
                    }
                }
            }
        }
        p
    }
}

/// Hidden layer: `dst` receives `batch` rows of `out_pad` activations.
#[allow(unsafe_code)]
pub(crate) fn hidden(kernel: Kernel, p: &Packed, layer: &Layer, src: &[i8], batch: usize, dst: &mut [i8]) {
    debug_assert!(src.len() >= batch * p.in_pad && dst.len() >= batch * p.out_pad);
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the kernel is only selected when the CPU supports it.
        Kernel::NeonDot => unsafe { neon::hidden_dot(p, layer.shift, src, batch, dst) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: Advanced SIMD is part of the AArch64 baseline.
        Kernel::Neon => unsafe { neon::hidden(p, layer.shift, src, batch, dst) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the kernel is only selected when the CPU supports AVX2.
        Kernel::Avx2 => unsafe { avx2::hidden(p, layer.shift, src, batch, dst) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Kernel::Wasm128 | Kernel::Wasm128Mul8 => wasm::hidden(p, layer.shift, src, batch, dst),
        _ => scalar::hidden(p, layer.shift, src, batch, dst),
    }
}

/// Output layer: `out` receives `batch` rows of `layer.outputs` accumulators.
#[allow(unsafe_code)]
pub(crate) fn linear(kernel: Kernel, p: &Packed, layer: &Layer, src: &[i8], batch: usize, out: &mut [i32]) {
    debug_assert!(src.len() >= batch * p.in_pad && out.len() >= batch * layer.outputs);
    let n = layer.outputs;
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the kernel is only selected when the CPU supports it.
        Kernel::NeonDot => unsafe { neon::linear_dot(p, n, src, batch, out) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: Advanced SIMD is part of the AArch64 baseline.
        Kernel::Neon => unsafe { neon::linear(p, n, src, batch, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the kernel is only selected when the CPU supports AVX2.
        Kernel::Avx2 => unsafe { avx2::linear(p, n, src, batch, out) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Kernel::Wasm128 | Kernel::Wasm128Mul8 => wasm::linear(p, n, src, batch, out),
        _ => scalar::linear(p, n, src, batch, out),
    }
}

/// The parts of an output layer of [`OUTPUTS`] outputs that sees two buffers,
/// `hidden` values from the first one, for the kernels that take both as they
/// are.
pub(crate) fn split(kernel: Kernel, layer: &Layer, hidden: usize) -> Option<[Packed; 2]> {
    let whole = layer.outputs == OUTPUTS && hidden.is_multiple_of(LANES);
    if !whole
        || !matches!(kernel, Kernel::Neon | Kernel::NeonDot | Kernel::Avx2 | Kernel::Wasm128 | Kernel::Wasm128Mul8)
    {
        return None;
    }
    // The same for both parts.
    let kernel = kernel.suited(layer);
    let part = |columns: core::ops::Range<usize>| {
        let rows = layer.weights.chunks(layer.inputs);
        let weights = rows.flat_map(|row| row[columns.clone()].iter().copied()).collect();
        Packed::new(&Layer { inputs: columns.len(), weights, ..layer.clone() }, kernel)
    };
    Some([part(0..hidden), part(hidden..layer.inputs)])
}

/// Output layer of [`OUTPUTS`] outputs, scaled, of the samples in `out`. The
/// inputs of the layer come from two buffers, each with its part of the
/// weights (see [`split`]); the biases are those of the first part. Returns
/// whether the kernel has this function.
#[allow(unsafe_code)]
#[allow(unused_variables)]
pub(crate) fn scaled(
    kernel: Kernel,
    parts: [(&Packed, &[i8]); 2],
    shifts: &Shifts,
    out: &mut [[i16; OUTPUTS]],
) -> bool {
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the kernel is only selected when the CPU supports it.
        Kernel::NeonDot => unsafe { neon::scaled_dot(parts, shifts, out) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: every AArch64 CPU supports it.
        Kernel::Neon => unsafe { neon::scaled(parts, shifts, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the kernel is only selected when the CPU supports AVX2.
        Kernel::Avx2 => unsafe { avx2::scaled(parts, shifts, out) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Kernel::Wasm128 | Kernel::Wasm128Mul8 => wasm::scaled(parts, shifts, out),
        _ => return false,
    }
    #[allow(unreachable_code)]
    true
}
