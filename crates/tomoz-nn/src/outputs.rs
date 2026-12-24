//! 16-bit outputs from the accumulators of the output layer.

/// Outputs of the networks that [`crate::Network::scaled`] evaluates.
pub const OUTPUTS: usize = 8;

/// How accumulators become 16-bit outputs: a rounding right shift per output
/// (a left one if negative) that saturates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shifts {
    values: [i8; OUTPUTS],
    /// Magnitudes from here on saturate when shifted left.
    limit: [i32; OUTPUTS],
    left: [i32; OUTPUTS],
    rounding: [i32; OUTPUTS],
    right: [i32; OUTPUTS],
}

impl Shifts {
    /// `None` if a shift is outside `-15..=24`.
    #[must_use]
    pub fn new(values: [i8; OUTPUTS]) -> Option<Self> {
        let of = |f: fn(i32) -> i32| values.map(|s| f(i32::from(s)));
        values.iter().all(|s| (-15..=24).contains(s)).then(|| Self {
            values,
            limit: of(|s| if s < 0 { 32768 >> -s } else { i32::MAX }),
            left: of(|s| (-s).max(0)),
            rounding: of(|s| if s > 0 { 1 << (s - 1) } else { 0 }),
            right: of(|s| s.max(0)),
        })
    }

    /// The shift of every output.
    #[must_use]
    pub fn values(&self) -> [i8; OUTPUTS] {
        self.values
    }

    /// Limit, shift to the left, rounding and shift to the right of every
    /// output, in the order that [`Shifts::apply`] uses them.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn parts(&self) -> [&[i32; OUTPUTS]; 4] {
        [&self.limit, &self.left, &self.rounding, &self.right]
    }

    /// The outputs of a sample. Exact for accumulators up to 2^30 in
    /// magnitude, which networks never exceed.
    #[inline(always)]
    #[must_use]
    pub fn apply(&self, accumulators: &[i32; OUTPUTS]) -> [i16; OUTPUTS] {
        let mut out = [0; OUTPUTS];
        for i in 0..OUTPUTS {
            let v = accumulators[i].clamp(-self.limit[i], self.limit[i]) << self.left[i];
            out[i] = ((v + self.rounding[i]) >> self.right[i]).clamp(i16::MIN.into(), i16::MAX.into()) as i16;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifts_round_and_saturate() {
        assert_eq!(Shifts::new([0, 0, 0, 0, 0, 0, 0, 25]), None);
        assert_eq!(Shifts::new([-16, 0, 0, 0, 0, 0, 0, 0]), None);
        let values = [0, 1, 4, 24, -1, -7, -15, 9];
        let shifts = Shifts::new(values).expect("shifts in range");
        assert_eq!(shifts.values(), values);
        for a in [0, 1, -1, 7, 8, -8, -9, 255, 256, 32767, 32768, -32769, 16384, -16384, 1 << 30, -(1 << 30)] {
            let got = shifts.apply(&[a; OUTPUTS]);
            for (s, got) in values.into_iter().zip(got) {
                let exact = f64::from(a) * f64::from(-i32::from(s)).exp2();
                let want = (exact + 0.5).floor().clamp(-32768.0, 32767.0);
                assert_eq!(i64::from(got), want as i64, "{a} shifted by {s}");
            }
        }
    }
}
