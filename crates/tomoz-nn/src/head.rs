//! Prediction head: turns the outputs of a network into a mean and a scale
//! once the samples to the left are known.
//!
//! With the reference prediction `r`, the activity `a` (times four, `a4`), the
//! samples to the left `w1`, `w2`, `w3` and the error `e` of the prediction of
//! the first one (in quarters of a unit), the outputs `c0..c7` give
//!
//! ```text
//! mean  = r + a4 c0 + (w1 - r) c1 + (w2 - r) c2 + (w3 - r) c3 + e c4          (units of 2^-13)
//! scale = lg(a4) - 2 + c5 + c6 (lg(a4 + 4|w1 - r|) - lg(a4)) + c7 (lg(a4 + 4|e|) - lg(a4))
//! ```
//!
//! where `lg` is [`log2_8`](crate::log2_8).

use crate::{Lanes, OUTPUTS, Scale};

/// What a sample is predicted from besides the network and the samples to its
/// left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Local {
    /// The activity; then the reference prediction (16 bits), the logarithm
    /// of the activity (8) and a number of neighbours that are zero (8).
    parts: [i32; 2],
}

impl Local {
    /// `zeros` is how many of the neighbours above and in the previous slice
    /// are zero; the head only adds the left one to them.
    #[inline(always)]
    #[must_use]
    pub fn new(reference: u16, activity4: i32, scale: Scale, zeros: u8) -> Self {
        Self { parts: [activity4, i32::from(reference) | (scale.log2_8() << 16) | (i32::from(zeros) << 24)] }
    }
}

/// What there is to the left of some samples.
#[derive(Clone, Copy, Debug)]
pub struct Left<T> {
    /// Samples to the left, the nearest ones first.
    pub west: [T; 3],
    /// Prediction errors of the nearest ones, in quarters of a unit.
    pub error: T,
}

/// Predictions of some samples.
#[derive(Clone, Copy, Debug)]
pub struct Predictions<T> {
    /// Means in units of 1/16, limited to the range of the samples.
    pub mean16: T,
    /// `log2` of the scales in units of 1/8, limited to `lowest..=highest`,
    /// minus `lowest`; times eight, plus how far the mean is above an integer
    /// in units of 1/8, rounded down.
    pub class: T,
    /// How many neighbours are zero, the one to the left included.
    pub zeros: T,
}

/// Limits of the predictions.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Largest sample, in units of 1/16.
    pub top16: i32,
    /// Least and largest log-scale that make a difference.
    pub lowest: i32,
    /// See `lowest`.
    pub highest: i32,
}

/// Predicts `N` samples with the outputs of a network for each.
#[inline(always)]
#[must_use]
pub fn predict<const N: usize, T: Lanes<N>>(
    outputs: [&[i16; OUTPUTS]; N],
    locals: [&Local; N],
    left: &Left<T>,
    limits: &Limits,
) -> Predictions<T> {
    let c = T::columns(outputs);
    let [a4, rest] = T::unzip(locals.map(|l| &l.parts));
    let (r, log) = (rest & T::splat(0xFFFF), rest.shr_unsigned::<16>() & T::splat(0xFF));
    let west = left.west.map(|w| w - r);
    let error = left.error;
    // Sums are exact unless the mean is four times beyond the range of 16-bit
    // samples, where wrapping around is part of the definition. What depends
    // on the last sample comes last: it is what everything else waits for.
    let mean = r.shl::<13>() + T::splat(256) + c[0] * a4 + c[2] * west[1] + c[3] * west[2];
    let mean = mean + c[1] * west[0] + c[4] * error;
    let mean = mean.shr::<9>().clamp(T::splat(0), T::splat(limits.top16));

    let near = (a4 + west[0].abs().shl::<2>()).log2_8() - log;
    let wrong = (a4 + error.abs().shl::<2>()).log2_8() - log;
    let scale = log.shl::<12>() + T::splat(2048 - ((16 + limits.lowest) << 12)) + c[5].shl::<4>();
    let scale = (scale + c[6] * near + c[7] * wrong).shr::<12>();
    let scale = scale.clamp(T::splat(0), T::splat(limits.highest - limits.lowest));
    let above = mean.shl::<28>().shr_unsigned::<29>();
    let zeros = rest.shr_unsigned::<24>() - left.west[0].equals(T::splat(0));
    Predictions { mean16: mean, class: scale.shl::<3>() | above, zeros }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Four, One, log2_8};

    /// The definition, in integers wide enough not to overflow.
    fn expected(c: &[i16; OUTPUTS], (r, a4, zeros): (i64, i64, i64), w: [i64; 3], e: i64, limits: &Limits) -> [i32; 3] {
        let c = c.map(i64::from);
        let sum = (r << 13) + 256 + a4 * c[0] + (w[0] - r) * c[1] + (w[1] - r) * c[2] + (w[2] - r) * c[3] + e * c[4];
        let mean16 = i64::from(sum as i32 >> 9).clamp(0, limits.top16.into());
        let lg = |x: i64| i64::from(log2_8(x as u32));
        let (near, wrong) = (lg(a4 + 4 * (w[0] - r).abs()) - lg(a4), lg(a4 + 4 * e.abs()) - lg(a4));
        let scale = (((lg(a4) - 16) << 12) + 16 * c[5] + c[6] * near + c[7] * wrong + 2048) >> 12;
        let scale = scale.clamp(limits.lowest.into(), limits.highest.into()) - i64::from(limits.lowest);
        [mean16, 8 * scale + mean16 % 16 / 2, zeros + i64::from(w[0] == 0)].map(|v| v as i32)
    }

    #[test]
    fn predictions_follow_the_definition() {
        let mut state = 3u64;
        let mut random = move |bits: u32| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as i32 >> (24 - bits)
        };
        let mut seen = [0; 8];
        for round in 0..50_000 {
            let depth = [16, 12, 8, 2][round % 4];
            let range = [16, 12, 13, 6][round / 4 % 4];
            let mut signed = |bits: u32| (random(16) as u16 as i16) >> (16 - bits);
            let outputs: [[i16; OUTPUTS]; 4] = core::array::from_fn(|_| core::array::from_fn(|_| signed(range)));
            let error = core::array::from_fn(|_| i32::from(signed(depth)));
            let west: [[i32; 4]; 3] = core::array::from_fn(|_| core::array::from_fn(|_| random(depth)));
            let about: [_; 4] = core::array::from_fn(|_| {
                let bits = random(5) as u32 % 18 + 1;
                (random(depth) as u16, 4 + random(bits), random(2) as u8)
            });
            let locals = about.map(|(r, a4, zeros)| Local::new(r, a4, Scale::new(a4), zeros));
            let limits = Limits { top16: 16 * ((1 << depth) - 1), lowest: -16, highest: 119 };
            let left = Left { west: west.map(Four::from), error: Four::from(error) };
            let p = predict(outputs.each_ref(), locals.each_ref(), &left, &limits);
            let four = [p.mean16, p.class, p.zeros].map(<[i32; 4]>::from);
            for i in 0..4 {
                let (r, a4, zeros) = about[i];
                let known = (r.into(), a4.into(), zeros.into());
                let wanted = expected(&outputs[i], known, west.map(|w| w[i].into()), error[i].into(), &limits);
                assert_eq!(four.map(|v| v[i]), wanted, "round {round}");
                let left = Left { west: west.map(|w| One::from([w[i]])), error: One::from([error[i]]) };
                let p = predict([&outputs[i]], [&locals[i]], &left, &limits);
                assert_eq!([p.mean16, p.class, p.zeros].map(|v| <[i32; 1]>::from(v)[0]), wanted);
                assert!((0..8 * 136).contains(&wanted[1]));
                seen[wanted[1] as usize % 8] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n > 5000), "{seen:?}");
    }

    /// The outputs of a network that has learned nothing give the reference
    /// prediction and a quarter of the activity as scale.
    #[test]
    fn neutral_outputs_predict_the_reference() {
        let local = Local::new(1000, 64, Scale::new(64), 2);
        let left = Left { west: [990, 1015, 7].map(|w| One::from([w])), error: One::from([55]) };
        let limits = Limits { top16: 16 * 4095, lowest: -16, highest: 119 };
        let p = predict([&[0; OUTPUTS]], [&local], &left, &limits);
        assert_eq!([p.mean16, p.class, p.zeros].map(<[i32; 1]>::from), [[16_000], [8 * (32 + 16)], [2]]);
    }
}
