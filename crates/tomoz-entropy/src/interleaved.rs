//! Interleaved rANS: `N` states that share a stream of 16-bit words.
//!
//! States, words and probabilities are those of [`crate::RansEncoder`]. The
//! symbols of different lanes do not depend on each other, so a processor
//! works on several at once, and with a single stream there is only one
//! position to keep and to check.

use alloc::vec::Vec;
use core::array::from_fn;
use core::hint::select_unpredictable;

use crate::range::Error;
use crate::rans::{RANS_L, RANS_PROB_BITS, RANS_PROB_MASK, RANS_PROB_SCALE, encode_step};

/// Words that [`InterleavedDecoder::advance`] looks at.
const WINDOW: usize = 4;

/// Codes symbols in the **reverse** of the order in which they are decoded.
#[derive(Clone, Debug)]
pub struct InterleavedEncoder<const N: usize> {
    states: [u32; N],
    words: Vec<u16>,
}

impl<const N: usize> InterleavedEncoder<N> {
    /// Creates an encoder with room for `words` words.
    #[must_use]
    pub fn with_capacity(words: usize) -> Self {
        Self { states: [RANS_L; N], words: Vec::with_capacity(words) }
    }

    /// Encodes in `lane` the symbol whose range starts at `start` and has a
    /// length of `freq`, at least 1.
    ///
    /// # Panics
    ///
    /// Panics if there is no such lane.
    #[inline(always)]
    pub fn put(&mut self, lane: usize, start: u32, freq: u32) {
        debug_assert!((1..=RANS_PROB_SCALE).contains(&freq) && start + freq <= RANS_PROB_SCALE);
        let state = &mut self.states[lane];
        *state = encode_step(*state, &mut self.words, start, freq);
    }

    /// Appends to `out` the states (`u32`) and the words in decoding order,
    /// all little endian, and starts anew.
    pub fn finish_into(&mut self, out: &mut Vec<u8>) {
        out.reserve(4 * N + 2 * self.words.len());
        self.states.iter().for_each(|s| out.extend_from_slice(&s.to_le_bytes()));
        self.words.iter().rev().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
        self.states = [RANS_L; N];
        self.words.clear();
    }
}

/// Reads what [`InterleavedEncoder`] writes. Never panics on malformed input.
///
/// A step takes symbols from several consecutive lanes; those of the first
/// one come first in the stream. There are no branches that depend on the
/// symbols, which are hard to foresee.
#[derive(Clone, Debug)]
pub struct InterleavedDecoder<'a, const N: usize> {
    states: [u32; N],
    words: &'a [[u8; 2]],
    /// Next word.
    at: usize,
    missing: usize,
}

impl<'a, const N: usize> InterleavedDecoder<'a, N> {
    /// Starts decoding `input`.
    ///
    /// # Errors
    ///
    /// [`Error`] if `input` does not have valid states or an odd length.
    pub fn new(input: &'a [u8]) -> Result<Self, Error> {
        let Some((states, words)) = input.split_at_checked(4 * N) else {
            return Err(Error::Truncated { missing: 4 * N - input.len() });
        };
        let (words, []) = words.as_chunks::<2>() else {
            return Err(Error::TrailingBytes { unread: 1 });
        };
        let states: [u32; N] = from_fn(|i| {
            let s = &states[4 * i..];
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        });
        if states.iter().any(|&s| s < RANS_L) {
            return Err(Error::Truncated { missing: 2 });
        }
        Ok(Self { states, words, at: 0, missing: 0 })
    }

    /// Where the next symbols of `M` lanes are within `0..RANS_PROB_SCALE`,
    /// from lane `first` on.
    ///
    /// # Panics
    ///
    /// Panics if there are no such lanes.
    #[inline(always)]
    #[must_use]
    pub fn slots<const M: usize>(&self, first: usize) -> [u32; M] {
        from_fn(|i| self.states[first + i] & RANS_PROB_MASK)
    }

    /// [`Self::advance`] for symbols so probable that states seldom need a
    /// word.
    ///
    /// # Panics
    ///
    /// Panics if there are no such lanes.
    #[inline(always)]
    pub fn advance_mostly<const M: usize>(&mut self, first: usize, symbols: [(u32, u32); M]) {
        let states = self.next(first, symbols);
        if states.iter().fold(false, |any, &s| any | (s < RANS_L)) {
            self.refill(first, states);
        } else {
            self.states[first..first + M].copy_from_slice(&states);
        }
    }

    /// The states after some symbols, before they take words.
    #[inline(always)]
    fn next<const M: usize>(&self, first: usize, symbols: [(u32, u32); M]) -> [u32; M] {
        from_fn(|i| {
            let (freq, bias) = symbols[i];
            freq.wrapping_mul(self.states[first + i] >> RANS_PROB_BITS).wrapping_add(bias)
        })
    }

    /// Moves on from the symbols at [`Self::slots`], given the frequency of
    /// each and how far the slot is from its start. Nothing is read for
    /// symbols of frequency [`RANS_PROB_SCALE`].
    ///
    /// # Panics
    ///
    /// Panics if there are no such lanes.
    #[inline(always)]
    pub fn advance<const M: usize>(&mut self, first: usize, symbols: [(u32, u32); M]) {
        let states = self.next(first, symbols);
        self.refill(first, states);
    }

    /// Replaces the states of `M` lanes, those too low after taking a word.
    #[inline(always)]
    fn refill<const M: usize>(&mut self, first: usize, states: [u32; M]) {
        const { assert!(M <= WINDOW) };
        let Some(window) = self.words.get(self.at..).and_then(|words| words.first_chunk::<WINDOW>()) else {
            for (i, s) in states.into_iter().enumerate() {
                self.states[first + i] = self.refill_at_end(s);
            }
            return;
        };
        let mut taken = 0;
        for (i, s) in states.into_iter().enumerate() {
            let low = s < RANS_L;
            let refilled = (s << 16) | u32::from(u16::from_le_bytes(window[taken % WINDOW]));
            self.states[first + i] = select_unpredictable(low, refilled, s);
            taken += usize::from(low);
        }
        self.at += taken;
    }

    /// Refills a state when few words are left, or none.
    #[cold]
    #[inline(never)]
    fn refill_at_end(&mut self, state: u32) -> u32 {
        if state >= RANS_L {
            return state;
        }
        let word = match self.words.get(self.at) {
            Some(&word) => {
                self.at += 1;
                u16::from_le_bytes(word)
            }
            None => {
                self.missing += 2;
                1
            }
        };
        (state << 16) | u32::from(word)
    }

    /// Verifies that every word was read and the states are those the encoder
    /// started from.
    ///
    /// # Errors
    ///
    /// [`Error::Truncated`] or [`Error::TrailingBytes`] otherwise.
    pub fn finish(self) -> Result<(), Error> {
        if self.missing > 0 {
            return Err(Error::Truncated { missing: self.missing });
        }
        if self.at < self.words.len() {
            return Err(Error::TrailingBytes { unread: 2 * (self.words.len() - self.at) });
        }
        if self.states != [RANS_L; N] {
            return Err(Error::TrailingBytes { unread: 1 });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ranges of the symbols, of very different lengths.
    const RANGES: [(u32, u32); 5] = [(0, 700), (700, 200), (900, 100), (1000, 23), (1023, 1)];

    fn symbol_at(slot: u32) -> usize {
        RANGES.iter().rposition(|&(start, _)| start <= slot).unwrap()
    }

    fn coded(count: usize) -> (Vec<[usize; 4]>, Vec<u8>) {
        let mut state = 7u64;
        let mut random = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            symbol_at((state >> 54) as u32)
        };
        let symbols: Vec<[usize; 4]> = (0..count).map(|_| from_fn(|_| random())).collect();
        let mut encoder = InterleavedEncoder::<4>::with_capacity(0);
        for (n, step) in symbols.iter().enumerate().rev() {
            // Now and then a step only has a symbol in the last lane.
            for lane in (0..4).rev().filter(|&lane| lane == 3 || n % 5 != 0) {
                let (start, freq) = RANGES[step[lane]];
                encoder.put(lane, start, freq);
            }
        }
        let mut out = Vec::new();
        encoder.finish_into(&mut out);
        (symbols, out)
    }

    fn step<const M: usize>(decoder: &mut InterleavedDecoder<'_, 4>, first: usize) -> [usize; M] {
        let slots = decoder.slots::<M>(first);
        let symbols = slots.map(symbol_at);
        let ranges: [(u32, u32); M] = from_fn(|i| (RANGES[symbols[i]].1, slots[i] - RANGES[symbols[i]].0));
        // Both ways to advance do the same.
        let mut other = decoder.clone();
        other.advance_mostly(first, ranges);
        decoder.advance(first, ranges);
        assert_eq!((decoder.states, decoder.at, decoder.missing), (other.states, other.at, other.missing));
        symbols
    }

    #[test]
    fn lanes_roundtrip() {
        for count in [0, 1, 2, 3, 10, 5000] {
            let (symbols, bytes) = coded(count);
            let mut decoder = InterleavedDecoder::<4>::new(&bytes).unwrap();
            for (n, expected) in symbols.iter().enumerate() {
                if n % 5 == 0 {
                    assert_eq!(step::<1>(&mut decoder, 3), [expected[3]]);
                } else {
                    assert_eq!(step::<4>(&mut decoder, 0), *expected);
                }
                // A certain symbol does not change anything.
                let before = decoder.clone();
                let slots = decoder.slots::<4>(0);
                decoder.advance(0, slots.map(|slot| (RANS_PROB_SCALE, slot)));
                assert_eq!((decoder.states, decoder.at), (before.states, before.at));
            }
            assert_eq!(decoder.finish(), Ok(()));
        }
    }

    #[test]
    fn damage_is_reported() {
        let (symbols, bytes) = coded(1000);
        for cut in [0, 15, 17, 18, bytes.len() - 2] {
            let Ok(mut decoder) = InterleavedDecoder::<4>::new(&bytes[..cut]) else { continue };
            for n in 0..symbols.len() {
                if n % 5 == 0 {
                    step::<1>(&mut decoder, 3);
                } else {
                    step::<4>(&mut decoder, 0);
                }
            }
            assert!(decoder.finish().is_err(), "{cut}");
        }
        assert!(InterleavedDecoder::<4>::new(&bytes).unwrap().finish().is_err());
        assert!(InterleavedDecoder::<4>::new(&[0; 16]).is_err());
    }
}
