//! Fast 64-bit little-endian raw bit buffer for bypass bits.
//!
//! Used by `TMZ2` tiles to store low-order residual magnitude bits and escapes
//! without integer division or range-coder renormalization overhead.

use alloc::vec::Vec;

use crate::range::Error;

/// Packs up to 32 bits per call into a little-endian byte stream.
#[derive(Clone, Debug)]
pub struct BitWriter {
    buf: u64,
    bits: u32,
    out: Vec<u8>,
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl BitWriter {
    /// Creates an empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Creates a writer with preallocated byte capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { buf: 0, bits: 0, out: Vec::with_capacity(capacity) }
    }

    /// Appends the lowest `n` bits of `value` (`n <= 32`).
    ///
    /// # Panics
    ///
    /// Panics if `n > 32`.
    #[inline(always)]
    pub fn write(&mut self, value: u32, n: u32) {
        debug_assert!(n <= 32);
        if n == 0 {
            return;
        }
        let mask = if n == 32 { u64::from(u32::MAX) } else { (1u64 << n) - 1 };
        self.buf |= (u64::from(value) & mask) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.out.extend_from_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.bits -= 32;
        }
    }

    /// Clears buffered bits and bytes while retaining allocated capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.buf = 0;
        self.bits = 0;
        self.out.clear();
    }

    /// Flushes any remaining partial byte (zero-padded) and returns the bytes.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        self.flush_tail();
        self.out
    }

    /// Flushes any remaining partial byte into the internal buffer and returns
    /// the completed slice, allowing the writer to be reused via [`Self::reset`].
    #[inline]
    pub fn finish_slice(&mut self) -> &[u8] {
        self.flush_tail();
        &self.out
    }

    #[inline]
    fn flush_tail(&mut self) {
        while self.bits > 0 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
    }
}

/// The lowest `n <= 32` bits of `word`.
#[inline(always)]
fn lowest(word: u64, n: u32) -> u32 {
    (word & !(u64::MAX << n)) as u32
}

/// Reads raw bits written by [`BitWriter`]. Never panics on malformed input;
/// out-of-bounds reads return zero and are reported by [`BitReader::finish`].
///
/// Only the position is kept between reads, so that there is no buffer to
/// refill now and then, which is hard to foresee.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    input: &'a [u8],
    /// Bits read, which may be more than there are.
    at: u64,
}

impl<'a> BitReader<'a> {
    /// Creates a reader over `input`.
    #[must_use]
    pub fn new(input: &'a [u8]) -> Self {
        Self { input, at: 0 }
    }

    /// Reads `n` bits (`0..=32`) little-endian.
    ///
    /// # Panics
    ///
    /// Panics if `n > 32`.
    #[inline(always)]
    pub fn read(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        let word = self.peek();
        self.at += u64::from(n);
        lowest(word, n)
    }

    /// Reads one number after the other, of up to 28 bits each.
    #[inline(always)]
    pub fn read_each<const N: usize>(&mut self, bits: [u32; N]) -> [u32; N] {
        debug_assert!(bits.iter().all(|&n| n <= 28));
        let mut out = [0; N];
        // Two of them fit in what a single look gives.
        for (out, bits) in out.chunks_mut(2).zip(bits.chunks(2)) {
            let word = self.peek();
            let mut taken = 0;
            for (out, &n) in out.iter_mut().zip(bits) {
                *out = lowest(word >> taken, n);
                taken += n;
            }
            self.at += u64::from(taken);
        }
        out
    }

    /// The next 57 bits, at least.
    #[inline(always)]
    fn peek(&self) -> u64 {
        let word = match self.input.get((self.at / 8) as usize..).and_then(|rest| rest.first_chunk::<8>()) {
            Some(bytes) => u64::from_le_bytes(*bytes),
            None => self.last_word(),
        };
        word >> (self.at % 8)
    }

    /// The bytes from the current one on, fewer than eight, followed by
    /// zeros.
    #[cold]
    #[inline(never)]
    fn last_word(&self) -> u64 {
        let rest = usize::try_from(self.at / 8).ok().and_then(|at| self.input.get(at..)).unwrap_or_default();
        rest.iter().rev().fold(0, |word, &b| (word << 8) | u64::from(b))
    }

    /// Verifies that the entire byte buffer was consumed (up to 7 zero padding
    /// bits in the final byte) and no reads ran past the end.
    ///
    /// # Errors
    ///
    /// [`Error::Truncated`] if bits were read past the end, or
    /// [`Error::TrailingBytes`] if unread bytes or non-zero padding remain.
    pub fn finish(self) -> Result<(), Error> {
        let unread = self.input.len() as u64 * 8;
        let Some(unread) = unread.checked_sub(self.at) else {
            return Err(Error::Truncated { missing: (self.at - unread).div_ceil(8) as usize });
        };
        if unread >= 8 {
            return Err(Error::TrailingBytes { unread: (unread / 8) as usize });
        }
        // The rest of the last byte is padding.
        if self.last_word() >> (self.at % 8) != 0 {
            return Err(Error::TrailingBytes { unread: 1 });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_various_widths() {
        let mut w = BitWriter::new();
        let pairs: [(u32, u32); 12] = [
            (0, 0),
            (1, 1),
            (0b101, 3),
            (0x7F, 7),
            (0xABCD, 16),
            (0x1_2345, 17),
            (0, 14),
            (0xFFFF_FFFF, 32),
            (0xDEAD_BEEF, 32),
            (3, 2),
            (0x555, 11),
            (1, 1),
        ];
        for &(v, n) in &pairs {
            w.write(v, n);
        }
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        for &(v, n) in &pairs {
            assert_eq!(r.read(n), v, "width {n}");
        }
        assert_eq!(r.finish(), Ok(()));
    }

    #[test]
    fn numbers_read_together_are_the_same() {
        let mut w = BitWriter::new();
        let bits = |i: u32| [i % 29, (i * 7) % 29, 28, (i * i) % 23];
        let value = |i: u32, n: u32| i.wrapping_mul(0x9E37_79B9) >> 4 & ((1 << n) - 1);
        for i in 0..200 {
            bits(i).into_iter().for_each(|n| w.write(value(i, n), n));
        }
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        for i in 0..200 {
            let expected = bits(i).map(|n| value(i, n));
            if i % 3 == 0 {
                assert_eq!(bits(i).map(|n| r.read(n)), expected);
            } else {
                assert_eq!(r.read_each(bits(i)), expected);
            }
        }
        assert_eq!(r.finish(), Ok(()));
    }

    #[test]
    fn detects_truncation_and_trailing() {
        let mut w = BitWriter::new();
        w.write(0x1234, 16);
        let mut bytes = w.finish();
        let mut r = BitReader::new(&bytes[..1]);
        let _ = r.read(16);
        assert!(matches!(r.finish(), Err(Error::Truncated { .. })));

        bytes.push(0);
        let mut r2 = BitReader::new(&bytes);
        assert_eq!(r2.read(16), 0x1234);
        assert!(matches!(r2.finish(), Err(Error::TrailingBytes { unread: 1 })));
    }
}
