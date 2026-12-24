//! Every kernel computes the scalar reference exactly.

use proptest::prelude::*;
use tomoz_nn::{Activation, Error, Kernel, Layer, Network, Scratch, Shifts, padded};

fn layer(inputs: usize, outputs: usize, shift: u8, last: bool, seed: &mut u64) -> Layer {
    let mut next = || {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    };
    // Kernels have a faster way for layers without weights of −128.
    let least = if next() % 2 == 0 { i8::MIN } else { -i8::MAX };
    let weights = (0..inputs * outputs).map(|_| ((next() % 256) as u8 as i8).max(least)).collect();
    let bias = (0..outputs).map(|_| (next() % 200_000) as i32 - 100_000).collect();
    Layer {
        inputs,
        outputs,
        weights,
        bias,
        shift,
        activation: if last { Activation::Linear } else { Activation::ClippedRelu },
    }
}

fn network(widths: &[usize], shifts: &[u8], seed: u64) -> Vec<Layer> {
    let mut s = seed | 1;
    (0..widths.len() - 1)
        .map(|i| layer(widths[i], widths[i + 1], shifts[i % shifts.len()], i + 2 == widths.len(), &mut s))
        .collect()
}

fn run(net: &Network, inputs: &[i8], batch: usize) -> Vec<i32> {
    let mut out = vec![0; batch * net.outputs()];
    net.forward(inputs, batch, &mut Scratch::default(), &mut out);
    out
}

/// Random inputs for `batch` samples of `width` values in rows of `stride`.
fn inputs(width: usize, stride: usize, batch: usize, seed: u64) -> Vec<i8> {
    let mut s = seed | 1;
    let mut out = vec![0i8; batch * stride];
    for row in out.chunks_mut(stride) {
        for v in &mut row[..width] {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = (s >> 56) as u8 as i8;
        }
    }
    out
}

/// Every kernel matches the scalar reference on the topologies of the
/// released models (2-D and 3-D inputs; the hidden layers of the fast,
/// balanced and max profiles) and on the widest layers, for batches on both
/// sides of the internal batch tile (64 samples).
#[test]
fn released_topologies_match_scalar_across_batch_tiles() {
    let topologies: [&[usize]; 9] = [
        &[12, 16, 6],
        &[30, 16, 6],
        &[12, 48, 48, 6],
        &[30, 48, 48, 6],
        &[12, 96, 96, 6],
        &[30, 96, 96, 6],
        &[30, 6],
        &[256, 256, 6],
        &[100, 130, 70, 6],
    ];
    for (t, widths) in topologies.iter().enumerate() {
        for shifts in [&[7u8, 9][..], &[11, 13], &[0, 4]] {
            let layers = network(widths, shifts, 0x9E37_79B9_7F4A_7C15 ^ t as u64);
            let reference = Network::with_kernel(layers.clone(), Kernel::Scalar).unwrap();
            let stride = reference.input_stride();
            for batch in [1, 3, 8, 63, 64, 65, 127, 128, 129, 200] {
                let x = inputs(widths[0], stride, batch, (t * 1000 + batch) as u64);
                let expected = run(&reference, &x, batch);
                for kernel in Kernel::available() {
                    let net = Network::with_kernel(layers.clone(), kernel).unwrap();
                    assert_eq!(run(&net, &x, batch), expected, "kernel {kernel:?}, widths {widths:?}, batch {batch}");
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn kernels_match_scalar_on_wide_layers_and_large_batches(
        widths in prop::collection::vec(1usize..=256, 2..4),
        shifts in prop::collection::vec(0u8..14, 1..4),
        seed in any::<u64>(),
        batch in 1usize..150,
    ) {
        let layers = network(&widths, &shifts, seed);
        let reference = Network::with_kernel(layers.clone(), Kernel::Scalar).unwrap();
        let stride = reference.input_stride();
        let x = inputs(widths[0], stride, batch, seed.rotate_left(17));
        let expected = run(&reference, &x, batch);
        for kernel in Kernel::available() {
            let net = Network::with_kernel(layers.clone(), kernel).unwrap();
            prop_assert_eq!(&run(&net, &x, batch), &expected, "kernel {:?}", kernel);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn kernels_match_scalar(
        widths in prop::collection::vec(1usize..70, 2..5),
        shifts in prop::collection::vec(0u8..14, 1..4),
        seed in any::<u64>(),
        batch in 1usize..9,
        raw in prop::collection::vec(any::<i8>(), 9 * 80),
    ) {
        let layers = network(&widths, &shifts, seed);
        let reference = Network::with_kernel(layers.clone(), Kernel::Scalar).unwrap();
        let stride = reference.input_stride();
        let mut inputs = vec![0i8; batch * stride];
        for s in 0..batch {
            for i in 0..widths[0] {
                inputs[s * stride + i] = raw[(s * 80 + i) % raw.len()];
            }
        }
        let expected = run(&reference, &inputs, batch);
        for kernel in Kernel::available() {
            let net = Network::with_kernel(layers.clone(), kernel).unwrap();
            prop_assert_eq!(net.kernel(), kernel);
            prop_assert_eq!(&run(&net, &inputs, batch), &expected, "kernel {:?}", kernel);
        }
    }

    #[test]
    fn serialization_roundtrip(widths in prop::collection::vec(1usize..40, 2..5), seed in any::<u64>()) {
        let net = Network::new(network(&widths, &[7], seed)).unwrap();
        let bytes = net.to_bytes();
        let (back, used) = Network::from_bytes(&bytes).unwrap();
        prop_assert_eq!(used, bytes.len());
        prop_assert_eq!(back.layers(), net.layers());
    }

    #[test]
    fn decoding_garbage_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..400)) {
        let _ = Network::from_bytes(&bytes);
    }
}

#[test]
fn extreme_values_are_exact() {
    // Largest weights and inputs everywhere: the accumulator bound is tight
    // but valid, and every kernel must agree.
    [-128, -127, 127].into_iter().for_each(extreme_weights_are_exact);
}

fn extreme_weights_are_exact(weight: i8) {
    let inputs_n = 255;
    let l1 = Layer {
        inputs: inputs_n,
        outputs: 20,
        weights: vec![weight; inputs_n * 20],
        bias: vec![0; 20],
        shift: 8,
        activation: Activation::ClippedRelu,
    };
    let l2 = Layer {
        inputs: 20,
        outputs: 3,
        weights: vec![127; 60],
        bias: vec![-5; 3],
        shift: 0,
        activation: Activation::Linear,
    };
    let reference = Network::with_kernel(vec![l1.clone(), l2.clone()], Kernel::Scalar).expect("valid network");
    let stride = padded(inputs_n);
    for fill in [-128i8, 127, 0] {
        let mut x = vec![0i8; stride * 2];
        for v in x.iter_mut().take(inputs_n) {
            *v = fill;
        }
        let expected = run(&reference, &x, 2);
        for kernel in Kernel::available() {
            let net = Network::with_kernel(vec![l1.clone(), l2.clone()], kernel).expect("valid network");
            assert_eq!(run(&net, &x, 2), expected, "{kernel:?}");
        }
    }
}

#[test]
fn validation() {
    let ok = network(&[4, 8, 2], &[5], 1);
    assert!(Network::new(ok.clone()).is_ok());
    assert_eq!(Network::new(vec![]).unwrap_err(), Error::LayerCount(0));
    let mut bad = ok.clone();
    bad[1].inputs = 7;
    bad[1].weights.truncate(14);
    assert!(matches!(Network::new(bad).unwrap_err(), Error::Shape { layer: 1, .. }));
    let mut bad = ok.clone();
    bad[0].activation = Activation::Linear;
    assert_eq!(Network::new(bad).unwrap_err(), Error::Activation(0));
    let mut bad = ok.clone();
    bad[0].bias[0] = i32::MAX;
    assert_eq!(Network::new(bad).unwrap_err(), Error::Overflow(0));
    let mut bad = ok;
    bad[0].shift = 30;
    assert!(matches!(Network::new(bad).unwrap_err(), Error::Shift { .. }));
}

/// A network whose output layer also sees the inputs computes, on every
/// kernel, what its definition says; so do its activations and a copy with
/// another output layer.
#[test]
fn output_layers_may_see_the_inputs() {
    let naive = |layers: &[Layer], row: &[i8]| -> (Vec<i8>, Vec<i32>) {
        let apply = |l: &Layer, x: &[i8]| -> Vec<i32> {
            let sum = |w: &[i8]| w.iter().zip(x).map(|(&w, &x)| i32::from(w) * i32::from(x)).sum::<i32>();
            l.weights.chunks(l.inputs).zip(&l.bias).map(|(w, b)| sum(w) + b).collect()
        };
        let (last, hidden) = layers.split_last().unwrap();
        let mut x = row.to_vec();
        for l in hidden {
            x = apply(l, &x).into_iter().map(|acc| tomoz_nn::requantize(acc, l.shift)).collect();
        }
        x.extend_from_slice(row);
        let out = apply(last, &x);
        (x, out)
    };
    for (t, hidden) in [&[48usize, 48][..], &[96, 96], &[32, 32], &[16], &[20, 16]].iter().enumerate() {
        for n in [32, 21] {
            let mut widths = vec![n];
            widths.extend_from_slice(hidden);
            widths.push(8);
            let mut layers = network(&widths, &[7, 9], 0xD1B5_4A32 + t as u64);
            let mut seed = 77 + t as u64;
            let seen = hidden[hidden.len() - 1] + n;
            let last = layers.len() - 1;
            layers[last] = layer(seen, 8, 0, true, &mut seed);
            let other = layer(seen, 8, 0, true, &mut seed);
            for kernel in Kernel::available() {
                let net = Network::with_kernel(layers.clone(), kernel).unwrap();
                assert!(net.has_skip());
                let refitted = net.with_output(other.clone()).unwrap();
                for batch in [1, 5, 64, 70, 131] {
                    let x = inputs(n, net.input_stride(), batch, (t * 100 + batch) as u64);
                    let (out, out2) = (run(&net, &x, batch), run(&refitted, &x, batch));
                    for (net, out) in [(&net, &out), (&refitted, &out2)] {
                        let mut scaled = vec![[0i16; 8]; batch];
                        let shifts = Shifts::new([12, 5, 1, 0, -3, 9, 24, 6]).unwrap();
                        net.scaled(&x, batch, &shifts, &mut Scratch::default(), &mut scaled);
                        for (got, acc) in scaled.iter().zip(out.as_chunks::<8>().0) {
                            assert_eq!(got, &shifts.apply(acc), "{kernel:?} {widths:?} batch {batch}");
                        }
                    }
                    let mut activations = vec![0i8; batch * net.activation_stride()];
                    net.activations(&x, batch, &mut Scratch::default(), &mut activations);
                    for s in 0..batch {
                        let row = &x[s * net.input_stride()..][..n];
                        let (a, expected) = naive(&layers, row);
                        assert_eq!(out[s * 8..][..8], expected, "{kernel:?} {widths:?} sample {s} of {batch}");
                        let got = &activations[s * net.activation_stride()..][..net.activation_stride()];
                        assert_eq!(got[..seen], a[..], "{kernel:?} {widths:?} activations");
                        assert!(got[seen..].iter().all(|&v| v == 0));
                        let mut replaced = layers.clone();
                        replaced[last] = other.clone();
                        assert_eq!(out2[s * 8..][..8], naive(&replaced, row).1);
                    }
                }
            }
        }
    }
}

/// The inputs start at a multiple of 16: other hidden widths are rejected,
/// and so are output layers of another shape.
#[test]
fn shapes_of_output_layers_are_checked() {
    let mut seed = 5;
    let hidden = |n: usize, seed: &mut u64| layer(32, n, 7, false, seed);
    let odd = vec![hidden(20, &mut seed), layer(52, 8, 0, true, &mut seed)];
    assert_eq!(Network::new(odd).unwrap_err(), Error::Shape { layer: 1, expected: 52, actual: 20 });
    let net = Network::new(vec![hidden(16, &mut seed), layer(48, 8, 0, true, &mut seed)]).unwrap();
    assert!(net.with_output(layer(16, 8, 0, true, &mut seed)).is_err());
    let plain = Network::new(vec![hidden(16, &mut seed), layer(16, 8, 0, true, &mut seed)]).unwrap();
    assert!(!plain.has_skip());
    let bytes = net.to_bytes();
    let (back, used) = Network::from_bytes(&bytes).unwrap();
    assert!(back.has_skip() && used == bytes.len() && back.layers() == net.layers());
}
