//! Volumes and the mapping of their values to the coded range.

use std::ops::Range;

use sha2::{Digest, Sha256};
use tomoz_entropy::{BitModel, Decoder, Encoder};

use crate::Error;

/// Largest supported bit depth.
pub const MAX_BITS: u8 = 16;

/// 16-bit sample type (`u16` for unsigned volumes, `i16` for signed volumes).
pub(crate) trait Sample: Copy + Send + Sync + Default {
    /// Smallest value of the type.
    const MIN: i32;
    fn to_i32(self) -> i32;
    fn from_i32(v: i32) -> Self;
    fn to_le_bytes(self) -> [u8; 2];
    /// The sample with the given 16-bit pattern.
    fn from_bits(bits: u16) -> Self;
    /// 16-bit pattern, two's complement if signed.
    fn to_bits(self) -> u16;
}

impl Sample for u16 {
    const MIN: i32 = 0;

    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v as Self
    }

    #[inline(always)]
    fn to_le_bytes(self) -> [u8; 2] {
        self.to_le_bytes()
    }

    #[inline(always)]
    fn from_bits(bits: u16) -> Self {
        bits
    }

    #[inline(always)]
    fn to_bits(self) -> u16 {
        self
    }
}

impl Sample for i16 {
    const MIN: i32 = i16::MIN as i32;

    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v as Self
    }

    #[inline(always)]
    fn to_le_bytes(self) -> [u8; 2] {
        self.to_le_bytes()
    }

    #[inline(always)]
    fn from_bits(bits: u16) -> Self {
        bits.cast_signed()
    }

    #[inline(always)]
    fn to_bits(self) -> u16 {
        self.cast_unsigned()
    }
}

/// Backing 16-bit storage of a [`Volume`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Storage {
    Unsigned(Vec<u16>),
    Signed(Vec<i16>),
}

impl Storage {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Unsigned(v) => v.len(),
            Self::Signed(v) => v.len(),
        }
    }
}

/// A stack of equally sized grayscale (`channels == 1`) or interleaved RGB
/// (`channels == 3`) slices with 1- to 16-bit integer samples.
///
/// Samples are stored compactly in 16 bits (`u16` when unsigned, `i16` when
/// signed), matching the native precision of medical image volumes and the
/// container format's `MAX_BITS = 16` bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Volume {
    depth: usize,
    height: usize,
    width: usize,
    channels: u8,
    bits: u8,
    storage: Storage,
}

fn validate_dims(depth: usize, height: usize, width: usize, channels: u8, bits: u8, len: usize) -> Result<(), Error> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(Error::InvalidVolume("empty dimension".into()));
    }
    if channels != 1 && channels != 3 {
        return Err(Error::InvalidVolume(format!("{channels} channels; 1 (grayscale) or 3 (RGB) are supported")));
    }
    if bits == 0 || bits > MAX_BITS {
        return Err(Error::InvalidVolume(format!("{bits} bits per sample; 1 to {MAX_BITS} are supported")));
    }
    let n =
        depth.checked_mul(height).and_then(|v| v.checked_mul(width)).and_then(|v| v.checked_mul(usize::from(channels)));
    if n != Some(len) {
        return Err(Error::InvalidVolume(if channels == 1 {
            format!("{len} samples for {depth}×{height}×{width}")
        } else {
            format!("{len} samples for {depth}×{height}×{width}×{channels}")
        }));
    }
    Ok(())
}

fn sha256_slice<S: Sample>(samples: &[S]) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut buf = [0u8; 8192];
    for chunk in samples.chunks(4096) {
        for (dst, &v) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
            *dst = v.to_le_bytes();
        }
        h.update(&buf[..chunk.len() * 2]);
    }
    h.finalize().into()
}

impl Volume {
    /// A volume of `depth` slices of `height × width` samples in raster order
    /// (slice, row, column). Values must be representable in `bits` bits,
    /// two's complement if `signed`.
    ///
    /// Prefer [`Volume::from_u16_vec`] or [`Volume::from_i16_vec`] when
    /// samples are already 16-bit to avoid converting from `i32`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidVolume`] if a dimension is zero, the bit depth is
    /// outside `1..=16`, the sample count does not match or a value is out of
    /// range.
    pub fn new(
        depth: usize,
        height: usize,
        width: usize,
        bits: u8,
        signed: bool,
        samples: Vec<i32>,
    ) -> Result<Self, Error> {
        validate_dims(depth, height, width, 1, bits, samples.len())?;
        let (lo, hi) = value_range(bits, signed);
        let storage = if signed {
            let mut out = Vec::new();
            out.try_reserve_exact(samples.len()).map_err(|_| Error::TooLarge(samples.len()))?;
            for v in samples {
                if v < lo || v > hi {
                    return Err(Error::InvalidVolume(format!("value {v} outside [{lo}, {hi}]")));
                }
                out.push(v as i16);
            }
            Storage::Signed(out)
        } else {
            let mut out = Vec::new();
            out.try_reserve_exact(samples.len()).map_err(|_| Error::TooLarge(samples.len()))?;
            for v in samples {
                if v < lo || v > hi {
                    return Err(Error::InvalidVolume(format!("value {v} outside [{lo}, {hi}]")));
                }
                out.push(v as u16);
            }
            Storage::Unsigned(out)
        };
        Ok(Self { depth, height, width, channels: 1, bits, storage })
    }

    /// An interleaved unsigned RGB volume (`depth × height × width × 3`
    /// samples in `R, G, B` pixel order). Values must lie in `0..=2^bits - 1`.
    ///
    /// # Errors
    ///
    /// As [`Volume::new`].
    pub fn new_rgb(depth: usize, height: usize, width: usize, bits: u8, samples: Vec<i32>) -> Result<Self, Error> {
        validate_dims(depth, height, width, 3, bits, samples.len())?;
        let (lo, hi) = value_range(bits, false);
        let mut out = Vec::new();
        out.try_reserve_exact(samples.len()).map_err(|_| Error::TooLarge(samples.len()))?;
        for v in samples {
            if v < lo || v > hi {
                return Err(Error::InvalidVolume(format!("value {v} outside [{lo}, {hi}]")));
            }
            out.push(v as u16);
        }
        Ok(Self { depth, height, width, channels: 3, bits, storage: Storage::Unsigned(out) })
    }

    /// An interleaved unsigned RGB volume taking ownership of 16-bit samples
    /// (`depth × height × width × 3` values in `R, G, B` order, zero-copy).
    ///
    /// # Errors
    ///
    /// As [`Volume::new`].
    pub fn from_u16_rgb(depth: usize, height: usize, width: usize, bits: u8, samples: Vec<u16>) -> Result<Self, Error> {
        validate_dims(depth, height, width, 3, bits, samples.len())?;
        if bits < MAX_BITS {
            let (_, hi) = value_range(bits, false);
            let hi_u16 = hi as u16;
            if let Some(&v) = samples.iter().find(|&&v| v > hi_u16) {
                return Err(Error::InvalidVolume(format!("value {v} outside [0, {hi}]")));
            }
        }
        Ok(Self { depth, height, width, channels: 3, bits, storage: Storage::Unsigned(samples) })
    }

    /// A volume taking ownership of unsigned 16-bit samples with `bits`
    /// significant bits (zero-copy).
    ///
    /// # Errors
    ///
    /// As [`Volume::new`].
    pub fn from_u16_vec(depth: usize, height: usize, width: usize, bits: u8, samples: Vec<u16>) -> Result<Self, Error> {
        validate_dims(depth, height, width, 1, bits, samples.len())?;
        if bits < MAX_BITS {
            let (_, hi) = value_range(bits, false);
            let hi_u16 = hi as u16;
            if let Some(&v) = samples.iter().find(|&&v| v > hi_u16) {
                return Err(Error::InvalidVolume(format!("value {v} outside [0, {hi}]")));
            }
        }
        Ok(Self { depth, height, width, channels: 1, bits, storage: Storage::Unsigned(samples) })
    }

    /// A volume taking ownership of signed 16-bit samples with `bits`
    /// significant bits (zero-copy).
    ///
    /// # Errors
    ///
    /// As [`Volume::new`].
    pub fn from_i16_vec(depth: usize, height: usize, width: usize, bits: u8, samples: Vec<i16>) -> Result<Self, Error> {
        validate_dims(depth, height, width, 1, bits, samples.len())?;
        if bits < MAX_BITS {
            let (lo, hi) = value_range(bits, true);
            let (lo_i16, hi_i16) = (lo as i16, hi as i16);
            if let Some(&v) = samples.iter().find(|&&v| v < lo_i16 || v > hi_i16) {
                return Err(Error::InvalidVolume(format!("value {v} outside [{lo}, {hi}]")));
            }
        }
        Ok(Self { depth, height, width, channels: 1, bits, storage: Storage::Signed(samples) })
    }

    /// A volume of unsigned 16-bit samples with `bits` significant bits.
    ///
    /// # Errors
    ///
    /// As [`Volume::new`].
    pub fn from_u16(depth: usize, height: usize, width: usize, bits: u8, samples: &[u16]) -> Result<Self, Error> {
        Self::from_u16_vec(depth, height, width, bits, samples.to_vec())
    }

    /// A volume of signed 16-bit samples with `bits` significant bits.
    ///
    /// # Errors
    ///
    /// As [`Volume::new`].
    pub fn from_i16(depth: usize, height: usize, width: usize, bits: u8, samples: &[i16]) -> Result<Self, Error> {
        Self::from_i16_vec(depth, height, width, bits, samples.to_vec())
    }

    /// Constructs a volume whose dimensions, bit depth and sample bounds have
    /// already been verified by the decoder.
    pub(crate) fn new_verified(
        depth: usize,
        height: usize,
        width: usize,
        channels: u8,
        bits: u8,
        storage: Storage,
    ) -> Self {
        debug_assert!(depth > 0 && height > 0 && width > 0);
        debug_assert!(channels == 1 || channels == 3);
        debug_assert!(bits > 0 && bits <= MAX_BITS);
        debug_assert_eq!(depth * height * width * usize::from(channels), storage.len());
        debug_assert!({
            let signed = matches!(storage, Storage::Signed(_));
            let (lo, hi) = value_range(bits, signed);
            match &storage {
                Storage::Unsigned(s) => s.iter().all(|&v| i32::from(v) >= lo && i32::from(v) <= hi),
                Storage::Signed(s) => s.iter().all(|&v| i32::from(v) >= lo && i32::from(v) <= hi),
            }
        });
        Self { depth, height, width, channels, bits, storage }
    }

    pub(crate) fn storage(&self) -> &Storage {
        &self.storage
    }

    /// Number of slices.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Rows per slice.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Columns per row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Samples per voxel (`1` for grayscale, `3` for interleaved RGB).
    #[must_use]
    pub fn channels(&self) -> usize {
        usize::from(self.channels)
    }

    /// Whether this volume holds 3-channel interleaved RGB samples.
    #[must_use]
    pub fn is_rgb(&self) -> bool {
        self.channels == 3
    }

    /// Bits per sample.
    #[must_use]
    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// Whether samples are signed.
    #[must_use]
    pub fn signed(&self) -> bool {
        matches!(self.storage, Storage::Signed(_))
    }

    /// Number of samples (`depth × height × width`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// Returns `true` if the volume has no samples (always `false` for valid volumes).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.storage.len() == 0
    }

    /// Unsigned 16-bit samples in raster order, or `None` if [`Volume::signed`].
    #[must_use]
    pub fn as_u16(&self) -> Option<&[u16]> {
        match &self.storage {
            Storage::Unsigned(v) => Some(v),
            Storage::Signed(_) => None,
        }
    }

    /// Signed 16-bit samples in raster order, or `None` if unsigned.
    #[must_use]
    pub fn as_i16(&self) -> Option<&[i16]> {
        match &self.storage {
            Storage::Signed(v) => Some(v),
            Storage::Unsigned(_) => None,
        }
    }

    /// Consumes an unsigned volume and returns its `Vec<u16>` without copying.
    #[must_use]
    pub fn into_u16(self) -> Option<Vec<u16>> {
        match self.storage {
            Storage::Unsigned(v) => Some(v),
            Storage::Signed(_) => None,
        }
    }

    /// Consumes a signed volume and returns its `Vec<i16>` without copying.
    #[must_use]
    pub fn into_i16(self) -> Option<Vec<i16>> {
        match self.storage {
            Storage::Signed(v) => Some(v),
            Storage::Unsigned(_) => None,
        }
    }

    /// Value of sample `index` in raster order as `i32`.
    #[inline]
    #[must_use]
    pub fn sample(&self, index: usize) -> i32 {
        match &self.storage {
            Storage::Unsigned(v) => i32::from(v[index]),
            Storage::Signed(v) => i32::from(v[index]),
        }
    }

    /// Copies all samples into a `Vec<i32>` in raster order.
    #[must_use]
    pub fn to_i32_vec(&self) -> Vec<i32> {
        match &self.storage {
            Storage::Unsigned(v) => v.iter().map(|&s| i32::from(s)).collect(),
            Storage::Signed(v) => v.iter().map(|&s| i32::from(s)).collect(),
        }
    }

    /// Copies a sub-range of slices into a new [`Volume`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidVolume`] if `slices` is empty or outside `0..depth`.
    pub fn slice_range(&self, slices: Range<usize>) -> Result<Self, Error> {
        if slices.start >= slices.end || slices.end > self.depth {
            return Err(Error::InvalidVolume(format!("slices {slices:?} outside 0..{}", self.depth)));
        }
        let plane = self.height * self.width * usize::from(self.channels);
        let lo = slices.start * plane;
        let hi = slices.end * plane;
        let storage = match &self.storage {
            Storage::Unsigned(v) => Storage::Unsigned(v[lo..hi].to_vec()),
            Storage::Signed(v) => Storage::Signed(v[lo..hi].to_vec()),
        };
        Ok(Self::new_verified(slices.len(), self.height, self.width, self.channels, self.bits, storage))
    }

    /// Size of the samples in their natural 16-bit representation.
    #[must_use]
    pub fn raw_bytes(&self) -> usize {
        self.storage.len() * 2
    }

    /// SHA-256 of the samples, each as a 16-bit little-endian integer (two's
    /// complement if signed): the digest of `array.astype('<i2' or
    /// '<u2').tobytes()` in NumPy terms.
    #[must_use]
    pub fn sha256(&self) -> [u8; 32] {
        match &self.storage {
            Storage::Unsigned(v) => sha256_slice(v),
            Storage::Signed(v) => sha256_slice(v),
        }
    }
}

/// Smallest and largest value of `bits`-bit samples. `bits` is clamped to
/// `1..=31`, the widths whose range an `i32` holds (Tomoz volumes use
/// `1..=`[`MAX_BITS`]).
#[must_use]
pub fn value_range(bits: u8, signed: bool) -> (i32, i32) {
    let b = u32::from(bits.clamp(1, 31));
    if signed { (-(1 << (b - 1)), (1 << (b - 1)) - 1) } else { (0, (1 << b) - 1) }
}

/// Maps sample values to the non-negative range the codec works in.
///
/// Values are shifted so that the smallest is zero. When less than three
/// quarters of the resulting range is used (images whose values are all
/// even, or with a padding value far from the rest), values are also replaced
/// by their rank among the values present ("histogram packing"), which keeps
/// their order and removes the gaps; the table of values present is stored
/// in the header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Mapping {
    /// Value of mapped zero.
    pub offset: i32,
    /// Largest mapped value.
    pub max_mapped: i32,
    /// For packed volumes, `values[rank] - offset` for every rank.
    pub table: Option<Vec<i32>>,
}

/// The values a volume uses.
///
/// Marking a value is a single store, so scanning costs less than half a
/// nanosecond per sample; several workers can scan parts of a volume and
/// merge their sets.
pub(crate) struct ValueSet {
    /// One flag per 16-bit pattern.
    seen: Box<[u8; 1 << 16]>,
}

impl ValueSet {
    pub(crate) fn new() -> Self {
        Self { seen: vec![0; 1 << 16].into_boxed_slice().try_into().expect("65536 flags") }
    }

    pub(crate) fn add<S: Sample>(&mut self, samples: &[S]) {
        for &v in samples {
            self.seen[usize::from(v.to_bits())] = 1;
        }
    }

    /// Whether every sample of `words` (16-bit patterns) has a value of the set.
    pub(crate) fn contains(&self, words: &[u16]) -> bool {
        words.iter().fold(1, |all, &w| all & self.seen[usize::from(w)]) == 1
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        for (a, b) in self.seen.iter_mut().zip(other.seen.iter()) {
            *a |= b;
        }
    }

    /// Values present in increasing order, for samples of type `S`.
    fn values<S: Sample>(&self) -> impl DoubleEndedIterator<Item = i32> {
        let (lo, hi) = (S::MIN, S::MIN + (1 << 16) - 1);
        (lo..=hi).filter(|&v| self.seen[usize::from(v as u16)] != 0)
    }

    /// Smallest and largest value present.
    pub(crate) fn range<S: Sample>(&self) -> Option<(i32, i32)> {
        Some((self.values::<S>().next()?, self.values::<S>().next_back()?))
    }

    /// The mapping of a volume of samples of type `S` with these values.
    pub(crate) fn mapping<S: Sample>(&self, allow_packing: bool) -> Mapping {
        let Some((lo, hi)) = self.range::<S>() else {
            return Mapping { offset: 0, max_mapped: 0, table: None };
        };
        let span = hi - lo;
        if allow_packing && span >= 64 {
            let distinct = self.values::<S>().count();
            if distinct * 4 < (span as usize + 1) * 3 {
                let table = self.values::<S>().map(|v| v - lo).collect();
                return Mapping { offset: lo, max_mapped: distinct as i32 - 1, table: Some(table) };
            }
        }
        Mapping { offset: lo, max_mapped: span, table: None }
    }
}

impl Mapping {
    pub(crate) fn analyze_slice<S: Sample>(samples: &[S], allow_packing: bool) -> Self {
        let mut values = ValueSet::new();
        values.add(samples);
        values.mapping::<S>(allow_packing)
    }

    pub(crate) fn analyze_storage(storage: &Storage, allow_packing: bool) -> Self {
        match storage {
            Storage::Unsigned(s) => Self::analyze_slice(s, allow_packing),
            Storage::Signed(s) => Self::analyze_slice(s, allow_packing),
        }
    }

    /// Lookup table `rank[v - offset]` for packed mappings (`None` when
    /// samples are only shifted). Shared read-only across encoder workers so
    /// the encoder never materialises a second full-volume sample buffer.
    pub(crate) fn rank_table(&self) -> Option<Vec<i32>> {
        let t = self.table.as_ref()?;
        let span = t.last().map_or(0, |&v| v as usize);
        let mut rank = vec![0i32; span + 1];
        for (r, &v) in t.iter().enumerate() {
            rank[v as usize] = r as i32;
        }
        Some(rank)
    }

    /// Restores one sample value from its mapped value (`0..=max_mapped`).
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn unmap_value(&self, v: i32) -> i32 {
        match &self.table {
            None => v + self.offset,
            Some(t) => t[v as usize] + self.offset,
        }
    }

    /// Serialises the table of a packed mapping as a range-coded bitmap.
    pub(crate) fn encode_table(&self) -> Vec<u8> {
        let Some(t) = &self.table else { return Vec::new() };
        let span = t.last().map_or(0, |&v| v as usize);
        let mut used = vec![false; span + 1];
        for &v in t {
            used[v as usize] = true;
        }
        let mut enc = Encoder::new();
        enc.encode_bypass(span as u32, 17);
        let mut models = [BitModel::new(); 4];
        let mut ctx = 0usize;
        for &u in &used {
            enc.encode_bit(&mut models[ctx], u);
            ctx = ((ctx << 1) | usize::from(u)) & 3;
        }
        enc.finish()
    }

    /// Reads a table written by [`Mapping::encode_table`].
    pub(crate) fn decode_table(bytes: &[u8], offset: i32, max_mapped: i32) -> Result<Self, Error> {
        let mut dec = Decoder::new(bytes);
        let span = dec.decode_bypass(17) as usize;
        // The span of 16-bit samples is at most 2^16 - 1.
        if span >= 1 << 16 {
            return Err(Error::Corrupt("packing table span out of range"));
        }
        let mut models = [BitModel::new(); 4];
        let mut ctx = 0usize;
        let mut table = Vec::new();
        for i in 0..=span {
            let u = dec.decode_bit(&mut models[ctx]);
            if u {
                table.push(i as i32);
            }
            ctx = ((ctx << 1) | usize::from(u)) & 3;
        }
        dec.finish().map_err(|_| Error::Corrupt("packing table stream"))?;
        if table.len() != max_mapped as usize + 1 || table.last() != Some(&(span as i32)) || table.first() != Some(&0) {
            return Err(Error::Corrupt("packing table does not match the header"));
        }
        Ok(Self { offset, max_mapped, table: Some(table) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_triggers_on_sparse_values() {
        let samples: Vec<i16> = (0..1000).map(|i| ((i % 300) * 2 - 1000) as i16).collect();
        let m = Mapping::analyze_slice(&samples, true);
        assert_eq!(m.offset, -1000);
        assert_eq!(m.max_mapped, 299);
        let rank = m.rank_table().unwrap();
        let mapped: Vec<i32> = samples.iter().map(|&v| rank[(i32::from(v) - m.offset) as usize]).collect();
        assert_eq!(mapped[..3], [0, 1, 2]);
        let table = m.encode_table();
        let back = Mapping::decode_table(&table, m.offset, m.max_mapped).unwrap();
        assert_eq!(back, m);
        let restored: Vec<i16> = mapped.iter().map(|&v| back.unmap_value(v) as i16).collect();
        assert_eq!(restored, samples);
    }

    #[test]
    fn dense_values_are_only_shifted() {
        let samples: Vec<i16> = (0..5000).map(|i| ((i * 7919) % 4096 - 2048) as i16).collect();
        let m = Mapping::analyze_slice(&samples, true);
        assert!(m.table.is_none());
        assert_eq!((m.offset, m.max_mapped), (-2048, 4095));
    }

    #[test]
    fn volume_validation() {
        assert!(Volume::new(1, 2, 2, 12, false, vec![0, 4095, 1, 2]).is_ok());
        assert!(Volume::new(1, 2, 2, 12, false, vec![0, 4096, 1, 2]).is_err());
        assert!(Volume::new(1, 2, 2, 12, true, vec![-2048, 2047, 0, 0]).is_ok());
        assert!(Volume::new(1, 2, 2, 17, false, vec![0; 4]).is_err());
        assert!(Volume::new(1, 2, 3, 8, false, vec![0; 4]).is_err());
        assert!(Volume::from_u16_vec(1, 2, 2, 12, vec![0, 4095, 1, 2]).is_ok());
        assert!(Volume::from_u16_vec(1, 2, 2, 12, vec![0, 4096, 1, 2]).is_err());
        assert!(Volume::from_i16_vec(1, 2, 2, 12, vec![-2048, 2047, 0, 0]).is_ok());
        assert!(Volume::from_i16_vec(1, 2, 2, 12, vec![-2049, 0, 0, 0]).is_err());
    }
}
