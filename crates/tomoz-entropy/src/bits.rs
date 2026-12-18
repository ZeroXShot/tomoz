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

/// Reads raw bits written by [`BitWriter`]. Never panics on malformed input;
/// out-of-bounds reads return zero and are reported by [`BitReader::finish`].
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    buf: u64,
    bits: u32,
    input: &'a [u8],
    pos: usize,
    missing: usize,
}

impl<'a> BitReader<'a> {
    /// Creates a reader over `input`.
    #[must_use]
    pub fn new(input: &'a [u8]) -> Self {
        let mut r = Self { buf: 0, bits: 0, input, pos: 0, missing: 0 };
        r.refill();
        r
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.bits <= 32 {
            let rem = self.input.len() - self.pos;
            if rem >= 4 {
                let word = u32::from_le_bytes([
                    self.input[self.pos],
                    self.input[self.pos + 1],
                    self.input[self.pos + 2],
                    self.input[self.pos + 3],
                ]);
                self.buf |= u64::from(word) << self.bits;
                self.bits += 32;
                self.pos += 4;
            } else {
                while self.bits <= 56 && self.pos < self.input.len() {
                    self.buf |= u64::from(self.input[self.pos]) << self.bits;
                    self.bits += 8;
                    self.pos += 1;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn read_eof(&mut self, n: u32) -> u32 {
        let short = (n - self.bits).div_ceil(8) as usize;
        self.missing += short;
        let v = if n == 32 { self.buf as u32 } else { (self.buf as u32) & ((1u32 << n) - 1) };
        self.buf = 0;
        self.bits = 0;
        v
    }

    /// Reads `n` bits (`0..=32`) little-endian.
    ///
    /// # Panics
    ///
    /// Panics if `n > 32`.
    #[inline(always)]
    pub fn read(&mut self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return self.read_eof(n);
            }
        }
        let v = if n == 32 { self.buf as u32 } else { (self.buf as u32) & ((1u32 << n) - 1) };
        self.buf >>= n;
        self.bits -= n;
        v
    }

    /// Verifies that the entire byte buffer was consumed (up to 7 zero padding
    /// bits in the final byte) and no reads ran past the end.
    ///
    /// # Errors
    ///
    /// [`Error::Truncated`] if bits were read past the end, or
    /// [`Error::TrailingBytes`] if unread bytes or non-zero padding remain.
    pub fn finish(self) -> Result<(), Error> {
        if self.missing > 0 {
            return Err(Error::Truncated { missing: self.missing });
        }
        let unread_bytes = (self.input.len() - self.pos) + (self.bits / 8) as usize;
        if unread_bytes > 0 {
            return Err(Error::TrailingBytes { unread: unread_bytes });
        }
        if self.buf != 0 {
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
