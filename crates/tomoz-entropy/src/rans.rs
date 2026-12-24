//! Deterministic 32-bit rANS entropy coding with 10-bit probabilities and
//! 16-bit renormalization.
//!
//! Designed for multi-stream (4-lane) parallel decoding in `TMZ2`:
//!
//! * **Division-free encode and decode:** the encoder uses exact 64-bit
//!   precomputed reciprocals (`umulh` on AArch64, `mul` on x86-64); the
//!   decoder uses a 4 KiB single-load table with precomputed slot biases.
//! * **Single-step renormalization:** state stays in `[2^16, 2^32)`, so every
//!   symbol emits or consumes at most one 16-bit little-endian word.
//! * **100% deterministic integer arithmetic:** zero floating-point, zero
//!   `unsafe`, identical bytes on every platform.

use alloc::vec::Vec;
use core::hint::select_unpredictable;

use crate::range::Error;

/// Probability precision in bits (`1 << 10 = 1024`).
pub const RANS_PROB_BITS: u32 = 10;
/// Sum of all symbol frequencies in a table.
pub const RANS_PROB_SCALE: u32 = 1 << RANS_PROB_BITS;
/// Mask for `state % RANS_PROB_SCALE`.
pub const RANS_PROB_MASK: u32 = RANS_PROB_SCALE - 1;
/// Lower bound of the normalized rANS state (`2^16`).
pub const RANS_L: u32 = 1 << 16;

/// Exact 64-bit reciprocal `ceil(2^64 / f)` for `f in 2..=1024` (0 for 0/1).
const RCP_TABLE: [u64; RANS_PROB_SCALE as usize + 1] = {
    let mut t = [0u64; RANS_PROB_SCALE as usize + 1];
    let mut f = 2usize;
    while f <= RANS_PROB_SCALE as usize {
        t[f] = (1u128 << 64).div_ceil(f as u128) as u64;
        f += 1;
    }
    t
};

/// Exact quotient and remainder of `s / freq` for any `s: u32` and
/// `freq in 1..=RANS_PROB_SCALE`, without hardware division.
#[inline(always)]
fn divmod_freq(s: u32, freq: u32) -> (u32, u32) {
    debug_assert!((1..=RANS_PROB_SCALE).contains(&freq));
    if freq == 1 {
        return (s, 0);
    }
    let rcp = RCP_TABLE[freq as usize];
    let q = ((u128::from(s) * u128::from(rcp)) >> 64) as u32;
    let r = s - q * freq;
    (q, r)
}

/// Static rANS coding table over `N` symbols (`N <= 16`).
#[derive(Clone, Debug)]
pub struct RansTable<const N: usize> {
    /// Cumulative start of each symbol (`0..=1024`).
    pub start: [u16; N],
    /// Frequency of each symbol (`0..=1024`; sum equals `1024`).
    pub freq: [u16; N],
    /// Single-load decoder LUT: `(freq << 16) | ((slot - start) << 4) | sym`.
    lut: [u32; RANS_PROB_SCALE as usize],
}

impl<const N: usize> RansTable<N> {
    /// An empty placeholder table (must be populated via [`Self::fill_from_freqs`]
    /// or [`Self::read_into`] before decoding).
    #[must_use]
    pub const fn empty() -> Self {
        Self { start: [0; N], freq: [0; N], lut: [0; RANS_PROB_SCALE as usize] }
    }

    /// Rebuilds only the encoder fields (`start`, `freq`) in place from
    /// normalized frequencies summing to [`RANS_PROB_SCALE`], skipping the
    /// 4 KiB decoder LUT fill.
    #[must_use]
    pub fn fill_encode_freqs(&mut self, freq: [u16; N]) -> bool {
        let mut sum = 0u32;
        for (i, &fi) in freq.iter().enumerate() {
            let f = u32::from(fi);
            if sum + f > RANS_PROB_SCALE {
                return false;
            }
            self.start[i] = sum as u16;
            self.freq[i] = fi;
            sum += f;
        }
        sum == RANS_PROB_SCALE
    }

    /// Rebuilds this table in place from normalized frequencies summing to
    /// [`RANS_PROB_SCALE`], populating both encoder arrays and the 4 KiB decoder LUT.
    #[must_use]
    pub fn fill_from_freqs(&mut self, freq: [u16; N]) -> bool {
        let mut sum = 0u32;
        for (i, &fi) in freq.iter().enumerate() {
            let f = u32::from(fi);
            if sum + f > RANS_PROB_SCALE {
                return false;
            }
            self.start[i] = sum as u16;
            self.freq[i] = fi;
            let base = (f << 16) | (i as u32);
            let dst = &mut self.lut[sum as usize..(sum + f) as usize];
            for (bias, slot) in dst.iter_mut().enumerate() {
                *slot = base | ((bias as u32) << 4);
            }
            sum += f;
        }
        sum == RANS_PROB_SCALE
    }

    /// Builds a table from normalized frequencies whose sum must equal
    /// [`RANS_PROB_SCALE`].
    #[must_use]
    pub fn from_freqs(freq: [u16; N]) -> Option<Self> {
        let mut t = Self::empty();
        t.fill_from_freqs(freq).then_some(t)
    }

    /// Quantizes raw symbol counts into frequencies summing to
    /// [`RANS_PROB_SCALE`]. Every symbol with `counts[i] > 0` gets `freq >= 1`;
    /// returns `None` if all counts are zero.
    #[must_use]
    pub fn normalize_counts(counts: &[u32; N]) -> Option<[u16; N]> {
        let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
        if total == 0 {
            return None;
        }
        let mut freq = [0u16; N];
        let mut sum = 0u32;
        for i in 0..N {
            if counts[i] > 0 {
                let f = ((u64::from(counts[i]) * u64::from(RANS_PROB_SCALE) + total / 2) / total).max(1) as u32;
                let f = f.min(RANS_PROB_SCALE);
                freq[i] = f as u16;
                sum += f;
            }
        }
        // Deterministically adjust sum to exactly RANS_PROB_SCALE.
        while sum > RANS_PROB_SCALE {
            let mut best_i = 0;
            let mut best_f = 0u16;
            for (i, &f) in freq.iter().enumerate() {
                if f > 1 && f > best_f {
                    best_f = f;
                    best_i = i;
                }
            }
            freq[best_i] -= 1;
            sum -= 1;
        }
        while sum < RANS_PROB_SCALE {
            let mut best_i = 0;
            let mut best_c = 0u32;
            for (i, &c) in counts.iter().enumerate() {
                if c > best_c {
                    best_c = c;
                    best_i = i;
                }
            }
            freq[best_i] += 1;
            sum += 1;
        }
        Some(freq)
    }

    /// Serializes the table compactly into `out`.
    pub fn write(&self, out: &mut Vec<u8>) {
        let mut mask = 0u16;
        let mut present_count = 0usize;
        let mut last = 0usize;
        for (i, &f) in self.freq.iter().enumerate() {
            if f > 0 {
                mask |= 1u16 << i;
                present_count += 1;
                last = i;
            }
        }
        out.extend_from_slice(&mask.to_le_bytes());
        if present_count <= 1 {
            return;
        }
        for (i, &f) in self.freq.iter().enumerate() {
            if f > 0 && i != last {
                if f < 128 {
                    out.push(f as u8);
                } else {
                    out.push(0x80 | (f & 0x7F) as u8);
                    out.push((f >> 7) as u8);
                }
            }
        }
    }

    /// Reads a table written by [`Self::write`] directly into `self`, advancing `pos`.
    #[must_use]
    pub fn read_into(&mut self, bytes: &[u8], pos: &mut usize) -> bool {
        let Some(m_bytes) = bytes.get(*pos..*pos + 2) else {
            return false;
        };
        *pos += 2;
        let mask = u16::from_le_bytes([m_bytes[0], m_bytes[1]]);
        if mask == 0 || (N < 16 && (mask >> N) != 0) {
            return false;
        }
        let mut freq = [0u16; N];
        let mut present = [0usize; 16];
        let mut count = 0usize;
        for i in 0..N {
            if (mask & (1u16 << i)) != 0 {
                present[count] = i;
                count += 1;
            }
        }
        if count == 1 {
            freq[present[0]] = RANS_PROB_SCALE as u16;
            return self.fill_from_freqs(freq);
        }
        let mut sum = 0u32;
        for &idx in &present[..count - 1] {
            let Some(&b0) = bytes.get(*pos) else {
                return false;
            };
            *pos += 1;
            let f = if b0 & 0x80 == 0 {
                u16::from(b0)
            } else {
                let Some(&b1) = bytes.get(*pos) else {
                    return false;
                };
                *pos += 1;
                u16::from(b0 & 0x7F) | (u16::from(b1) << 7)
            };
            if f == 0 || sum + u32::from(f) >= RANS_PROB_SCALE {
                return false;
            }
            freq[idx] = f;
            sum += u32::from(f);
        }
        let rem = RANS_PROB_SCALE - sum;
        if rem == 0 {
            return false;
        }
        freq[present[count - 1]] = rem as u16;
        self.fill_from_freqs(freq)
    }

    /// Reads a table written by [`Self::write`], advancing `pos`.
    pub fn read(bytes: &[u8], pos: &mut usize) -> Option<Self> {
        let mut t = Self::empty();
        t.read_into(bytes, pos).then_some(t)
    }

    /// Look up packed `(freq << 16) | (bias << 4) | sym` for `slot = state & 1023`.
    #[inline(always)]
    pub fn decode_entry(&self, slot: u32) -> u32 {
        self.lut[slot as usize]
    }
}

/// The state after encoding a symbol in the state `s`, which writes a word
/// before if there would not be room for the symbol.
#[inline(always)]
pub(crate) fn encode_step(mut s: u32, words: &mut Vec<u16>, start: u32, freq: u32) -> u32 {
    if freq < RANS_PROB_SCALE && s >= freq << (32 - RANS_PROB_BITS) {
        words.push(s as u16);
        s >>= 16;
    }
    let (q, r) = divmod_freq(s, freq);
    (q << RANS_PROB_BITS) + start + r
}

/// Single-lane rANS encoder writing 16-bit words in reverse order.
///
/// Symbols must be pushed in **reverse** of decoding order; [`Self::finish`]
/// returns the final byte buffer in forward decoding order.
#[derive(Clone, Debug)]
pub struct RansEncoder {
    state: u32,
    words: Vec<u16>,
}

impl Default for RansEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RansEncoder {
    /// Creates an encoder starting from [`RANS_L`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Creates an encoder with preallocated capacity in 16-bit words.
    #[must_use]
    pub fn with_capacity(words: usize) -> Self {
        Self { state: RANS_L, words: Vec::with_capacity(words) }
    }

    /// Encodes a symbol with `(start, freq)` (`1 <= freq <= RANS_PROB_SCALE`).
    #[inline(always)]
    pub fn put(&mut self, start: u32, freq: u32) {
        debug_assert!((1..=RANS_PROB_SCALE).contains(&freq) && start + freq <= RANS_PROB_SCALE);
        self.state = encode_step(self.state, &mut self.words, start, freq);
    }

    /// Encodes symbol `sym` using `table`.
    #[inline(always)]
    pub fn put_symbol<const N: usize>(&mut self, table: &RansTable<N>, sym: usize) {
        self.put(u32::from(table.start[sym]), u32::from(table.freq[sym]));
    }

    /// Encodes a binary decision with `p0` in `1..=RANS_PROB_SCALE - 1`.
    #[inline(always)]
    pub fn put_bit(&mut self, p0: u16, bit: bool) {
        let p0 = u32::from(p0);
        if bit {
            self.put(p0, RANS_PROB_SCALE - p0);
        } else {
            self.put(0, p0);
        }
    }

    /// Resets the encoder to [`RANS_L`] while retaining its word buffer capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.state = RANS_L;
        self.words.clear();
    }

    /// Exact byte length emitted by [`Self::append_to`] / [`Self::finish`].
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        4 + self.words.len() * 2
    }

    /// Appends the final 32-bit state and reversed word stream directly into
    /// `out` (`[state: u32 LE][words in decode order]`) without an intermediate
    /// buffer.
    pub fn append_to(&self, out: &mut Vec<u8>) {
        out.reserve(self.encoded_len());
        out.extend_from_slice(&self.state.to_le_bytes());
        for &w in self.words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    /// Flushes the final 32-bit state and reversed word stream into `out`
    /// (`[state: u32 LE][words in decode order]`), clearing `out` first so the
    /// caller can reuse both buffers across blocks.
    pub fn finish_into(&mut self, out: &mut Vec<u8>) {
        out.clear();
        self.append_to(out);
    }

    /// Flushes the final 32-bit state and reverses the word stream into
    /// forward decoding byte order (`[state: u32 LE][words in decode order]`).
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.words.len() * 2);
        self.finish_into(&mut out);
        out
    }
}

/// Single-lane rANS decoder reading forward from a buffer written by
/// [`RansEncoder::finish`]. Never panics on malformed input.
///
/// Decoding has no branches that depend on the symbols: whether one needs
/// another word is close to random, and a decoder that advances in several
/// lanes would lose the work on all of them with every wrong guess.
#[derive(Clone, Debug)]
pub struct RansDecoder<'a> {
    state: u32,
    words: &'a [[u8; 2]],
    /// Next word.
    at: usize,
    missing: usize,
}

impl<'a> RansDecoder<'a> {
    /// Initializes a decoder from `input`.
    ///
    /// # Errors
    ///
    /// [`Error::Truncated`] if `input` has fewer than 4 bytes or an odd length.
    pub fn new(input: &'a [u8]) -> Result<Self, Error> {
        let Some((state, words)) = input.split_first_chunk::<4>() else {
            return Err(Error::Truncated { missing: 4 - input.len() });
        };
        let (words, []) = words.as_chunks::<2>() else {
            return Err(Error::TrailingBytes { unread: 1 });
        };
        let state = u32::from_le_bytes(*state);
        if state < RANS_L {
            return Err(Error::Truncated { missing: 2 });
        }
        Ok(Self { state, words, at: 0, missing: 0 })
    }

    #[cold]
    #[inline(never)]
    fn renorm_eof(&mut self) {
        if self.state < RANS_L {
            self.missing += 2;
            self.state = (self.state << 16) | 1;
        }
    }

    #[inline(always)]
    fn renorm(&mut self) {
        // Once past the last word most symbols do not need another one.
        let Some(&word) = self.words.get(self.at) else { return self.renorm_eof() };
        let low = self.state < RANS_L;
        let refilled = (self.state << 16) | u32::from(u16::from_le_bytes(word));
        self.state = select_unpredictable(low, refilled, self.state);
        self.at += usize::from(low);
    }

    #[inline(always)]
    fn advance(&mut self, freq: u32, bias: u32) {
        self.state = freq * (self.state >> RANS_PROB_BITS) + bias;
        self.renorm();
    }

    /// Decodes one symbol from `table`.
    #[inline(always)]
    pub fn get_symbol<const N: usize>(&mut self, table: &RansTable<N>) -> usize {
        let e = table.decode_entry(self.state & RANS_PROB_MASK);
        self.advance(e >> 16, (e >> 4) & RANS_PROB_MASK);
        (e & 0xF) as usize
    }

    /// Decodes one binary decision with `p0` in `1..=RANS_PROB_SCALE - 1`.
    #[inline(always)]
    pub fn get_bit(&mut self, p0: u16) -> bool {
        let (p0, slot) = (u32::from(p0), self.state & RANS_PROB_MASK);
        let bit = slot >= p0;
        let freq = select_unpredictable(bit, RANS_PROB_SCALE - p0, p0);
        let bias = select_unpredictable(bit, slot.wrapping_sub(p0), slot);
        self.state = freq * (self.state >> RANS_PROB_BITS) + bias;
        // Unlike most tokens, flags are so probable that few need a word: a
        // branch is nearly always right.
        if self.state < RANS_L {
            self.renorm();
        }
        bit
    }

    /// Verifies that the decoder consumed every word and returned to [`RANS_L`].
    ///
    /// # Errors
    ///
    /// [`Error::Truncated`] or [`Error::TrailingBytes`] if the stream does not
    /// end cleanly at [`RANS_L`].
    pub fn finish(self) -> Result<(), Error> {
        if self.missing > 0 {
            return Err(Error::Truncated { missing: self.missing });
        }
        if self.at < self.words.len() {
            return Err(Error::TrailingBytes { unread: 2 * (self.words.len() - self.at) });
        }
        if self.state != RANS_L {
            return Err(Error::TrailingBytes { unread: 1 });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_divmod_is_exact_for_all_freqs() {
        for freq in 1..=RANS_PROB_SCALE {
            let x_max = if freq == RANS_PROB_SCALE { u32::MAX } else { (freq << (32 - RANS_PROB_BITS)) - 1 };
            for s in [0u32, 1, freq - 1, freq, freq + 1, RANS_L, RANS_L + freq - 1, x_max / 2, x_max - 1, x_max] {
                let (q, r) = divmod_freq(s, freq);
                assert_eq!((q, r), (s / freq, s % freq), "s={s} freq={freq}");
            }
        }
    }

    #[test]
    fn table_roundtrip_and_coding() {
        let counts: [u32; 16] = [500, 220, 110, 60, 35, 20, 12, 8, 5, 3, 2, 1, 0, 0, 1, 2];
        let freqs = RansTable::normalize_counts(&counts).unwrap();
        assert_eq!(freqs.iter().map(|&f| u32::from(f)).sum::<u32>(), RANS_PROB_SCALE);
        let table = RansTable::from_freqs(freqs).unwrap();
        let mut buf = Vec::new();
        table.write(&mut buf);
        let mut pos = 0;
        let back = RansTable::<16>::read(&buf, &mut pos).unwrap();
        assert_eq!(pos, buf.len());
        assert_eq!(back.freq, table.freq);

        // Encode 10_000 pseudo-random symbols & bits, decode and verify exact match.
        let mut syms = Vec::new();
        let mut bits = Vec::new();
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        for _ in 0..10_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mut s = (rng as usize) & 15;
            while table.freq[s] == 0 {
                s = (s + 1) & 15;
            }
            syms.push(s);
            bits.push((rng >> 20) & 3 == 0);
        }
        let mut enc = RansEncoder::new();
        for i in (0..syms.len()).rev() {
            enc.put_bit(768, bits[i]);
            enc.put_symbol(&table, syms[i]);
        }
        let stream = enc.finish();
        let mut dec = RansDecoder::new(&stream).unwrap();
        for i in 0..syms.len() {
            assert_eq!(dec.get_symbol(&table), syms[i], "sym {i}");
            assert_eq!(dec.get_bit(768), bits[i], "bit {i}");
        }
        assert_eq!(dec.finish(), Ok(()));
    }

    #[test]
    fn singleton_table_roundtrips() {
        let mut counts = [0u32; 16];
        counts[7] = 42;
        let freqs = RansTable::normalize_counts(&counts).unwrap();
        let table = RansTable::from_freqs(freqs).unwrap();
        let mut buf = Vec::new();
        table.write(&mut buf);
        assert_eq!(buf.len(), 2);
        let mut pos = 0;
        let back = RansTable::<16>::read(&buf, &mut pos).unwrap();
        assert_eq!(back.freq[7], 1024);

        let mut enc = RansEncoder::new();
        for _ in 0..100 {
            enc.put_symbol(&back, 7);
        }
        let stream = enc.finish();
        assert_eq!(stream.len(), 4);
        let mut dec = RansDecoder::new(&stream).unwrap();
        for _ in 0..100 {
            assert_eq!(dec.get_symbol(&back), 7);
        }
        assert_eq!(dec.finish(), Ok(()));
    }
}
