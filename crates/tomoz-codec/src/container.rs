//! The `.tmz` volume container (`TMZ1` v1, `TMZ2` v2 and `TMZ3` v3).
//!
//! ```text
//! offset  size  field
//!      0     4  magic: 0x89 'T' 'M' 'Z'
//!      4     2  format version (1 = TMZ1, 2 = TMZ2, 3 = TMZ3)
//!      6     2  flags (bit 0: histogram packing on plane 0, bit 1: metadata)
//!      8     4  depth
//!     12     4  height
//!     16     4  width
//!     20     1  bits per sample
//!     21     1  signed (0 or 1)
//!     22     1  v1: reserved (0); v2, v3: channels (1 = grayscale, 3 = RGB)
//!     23     1  v1: reserved (0); v2: coding_mode (bit 0: 0=neural/1=turbo,
//!               bit 1: 0=none/1=YCoCg-R, bit 2: 0=v0.4/1=v0.5 enhanced);
//!               v3: bit 1 as in v2, the others 0
//!     24     4  offset (i32): value of mapped zero (plane 0)
//!     28     4  largest mapped value (plane 0)
//!     32     2  slab depth (slices per tile)
//!     34     2  stripe height (rows per tile)
//!     36     4  number of tiles (slabs × stripes × channels)
//!     40     4  length of the variable header part
//!     44    16  2-D model identifier (all zeros for Turbo)
//!     60    16  3-D model identifier (all zeros for Turbo)
//!     76    32  SHA-256 of the samples (16-bit little endian)
//!    108     4  length of plane-0 packing table (0 without packing)
//!    112     n  plane-0 packing table
//!      .     .  (v2 and v3 with channels == 3 only) for planes 1 and 2:
//!               offset (i32), max_mapped (i32), packing_len (u32) and packing
//!               bytes
//!      .     4  length of the application metadata (0 without)
//!      .     m  application metadata (opaque to the codec)
//!      .  20×t  tile table: offset (u64, from the end of the header),
//!               length (u32), CRC-32C of the stream (u32), CRC-32C of the
//!               decoded plane samples as 16-bit little endian (u32)
//!      .     4  CRC-32C of every header byte before this field
//! ```
//!
//! All integers are little endian. Tiles cover `slab` slices and `stripe`
//! rows; for `channels == 1`, tile `i` is slab `i / stripes`, stripe `i % stripes`.
//! For `channels == 3`, tile `(slab * stripes + stripe) * 3 + ch` codes plane `ch`.

use crate::Error;
use crate::color::ColorTransform;
use crate::model::{Family, ModelId};
use crate::source::EncodedTile;
use crate::tile_v2::Predictor;

pub(crate) const MAGIC: [u8; 4] = [0x89, b'T', b'M', b'Z'];
pub(crate) const VERSION_V1: u16 = 1;
pub(crate) const VERSION_V2: u16 = 2;
pub(crate) const VERSION_V3: u16 = 3;
/// Bytes of the header before its variable part.
pub(crate) const FIXED: usize = 44;
const FLAG_PACKED: u16 = 1;
const FLAG_METADATA: u16 = 2;
const KNOWN_FLAGS: u16 = FLAG_PACKED | FLAG_METADATA;
/// `TMZ2` `coding_mode` bit 2: v0.5 enhanced entropy/prediction coding.
pub(crate) const MODE_ENHANCED_V2: u8 = 0x04;

/// Container format version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FormatVersion {
    /// `TMZ1` (version 1): legacy adaptive range coder, 100 % compatible with
    /// Tomoz 0.1–0.4 for grayscale neural profiles.
    V1,
    /// `TMZ2` (version 2, default of 0.5): 4-way interleaved rANS + 64-bit
    /// raw bypass + 4-strip column parallelism, supporting both neural and
    /// analytical `Turbo` predictors and lossless RGB (`YCoCg-R`).
    V2,
    /// `TMZ3` (version 3, default since 0.6): networks that also see how wrong
    /// the predictions around a sample were and adapt to every tile, and a
    /// finer entropy coder, in the strips of `TMZ2`.
    #[default]
    V3,
}

impl FormatVersion {
    /// Numeric wire version (`1`, `2` or `3`).
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        match self {
            Self::V1 => VERSION_V1,
            Self::V2 => VERSION_V2,
            Self::V3 => VERSION_V3,
        }
    }

    /// Generation of the neural models that code this version.
    #[must_use]
    pub const fn family(self) -> Family {
        match self {
            Self::V1 | Self::V2 => Family::Tz1,
            Self::V3 => Family::Tz2,
        }
    }
}

/// Upper bound on the samples of a volume the decoder accepts by default
/// (1 Gi samples, 2 GiB as 16-bit samples), bounding the memory a crafted
/// header can make it allocate.
pub const DEFAULT_MAX_SAMPLES: u64 = 1 << 30;

/// Limit for files the caller trusts, such as local files named on a command
/// line or archives written by the same service (16 Gi samples, 32 GiB as
/// 16-bit samples): the default of Tomoz 0.1 and 0.2, which therefore
/// decodes every container those versions wrote.
pub const TRUSTED_MAX_SAMPLES: u64 = 1 << 34;

/// What the header says of a color plane but the first one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlaneHeader {
    pub offset: i32,
    pub max_mapped: i32,
    pub packing: Vec<u8>,
}

/// Entry of the tile table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileEntry {
    pub offset: u64,
    pub length: u32,
    pub stream_crc: u32,
    pub samples_crc: u32,
}

/// Decoded container header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// Format version (`1` for `TMZ1`, `2` for `TMZ2`, `3` for `TMZ3`).
    pub version: u16,
    /// Number of slices.
    pub depth: u32,
    /// Rows per slice.
    pub height: u32,
    /// Columns per row.
    pub width: u32,
    /// Samples per voxel (`1` for grayscale, `3` for RGB).
    pub channels: u8,
    /// Predictor family (`Turbo` for analytical `TMZ2`, `Neural` for the
    /// other containers).
    pub predictor: Predictor,
    /// Reversible color transform applied to 3-channel RGB volumes.
    pub color_transform: ColorTransform,
    /// Whether this `TMZ2` container uses the v0.5 enhanced coding mode (`coding_mode` bit 2).
    pub(crate) enhanced_v2: bool,
    /// Bits per sample.
    pub bits: u8,
    /// Whether samples are signed.
    pub signed: bool,
    /// Value of mapped zero (plane 0).
    pub offset: i32,
    /// Largest mapped value (plane 0).
    pub max_mapped: i32,
    /// Slices per tile.
    pub slab: u16,
    /// Rows per tile.
    pub stripe: u16,
    /// 2-D model (`00..00` for `Predictor::Turbo`).
    pub model_2d: ModelId,
    /// 3-D model (`00..00` for `Predictor::Turbo`).
    pub model_3d: ModelId,
    /// SHA-256 of the samples.
    pub sha256: [u8; 32],
    pub(crate) packing: Vec<u8>,
    pub(crate) extra_planes: Vec<PlaneHeader>,
    /// Application metadata stored with the volume (for example the header
    /// of the file it came from).
    pub metadata: Vec<u8>,
    pub(crate) tiles: Vec<TileEntry>,
    /// Total header length; tile offsets start here.
    pub header_len: usize,
}

impl TileEntry {
    /// The entry of `tile` stored `offset` bytes after the header.
    pub(crate) fn new(offset: u64, tile: &EncodedTile) -> Result<Self, Error> {
        let length =
            u32::try_from(tile.stream.len()).map_err(|_| Error::InvalidVolume("tile larger than 4 GiB".into()))?;
        Ok(Self { offset, length, stream_crc: crc32c::crc32c(&tile.stream), samples_crc: tile.samples_crc })
    }
}

fn plane_value_range(bits: u8, signed: bool, color: ColorTransform, plane_idx: usize) -> (i32, i32) {
    if plane_idx == 0 {
        crate::value_range(bits, signed)
    } else if color == ColorTransform::YCoCgR {
        let hi = (1i32 << u32::from(bits)) - 1;
        (-hi, hi)
    } else {
        crate::value_range(bits, false)
    }
}

impl Header {
    /// Number of slabs.
    #[must_use]
    pub fn slabs(&self) -> usize {
        (self.depth as usize).div_ceil(usize::from(self.slab))
    }

    /// Number of stripes per slab.
    #[must_use]
    pub fn stripes(&self) -> usize {
        (self.height as usize).div_ceil(usize::from(self.stripe))
    }

    /// Number of tiles.
    #[must_use]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Whether the volume uses histogram packing on any plane.
    #[must_use]
    pub fn packed(&self) -> bool {
        !self.packing.is_empty() || self.extra_planes.iter().any(|p| !p.packing.is_empty())
    }

    /// Bytes of tile data.
    #[must_use]
    pub fn data_len(&self) -> u64 {
        self.tiles.iter().map(|t| u64::from(t.length)).sum()
    }

    /// Length of the serialised header with `tiles` tiles.
    pub(crate) fn written_len(&self, tiles: usize) -> usize {
        let first_len = 4 + self.packing.len();
        let extra_len: usize = self.extra_planes.iter().map(|p| 12 + p.packing.len()).sum();
        FIXED + 16 + 16 + 32 + first_len + extra_len + 4 + self.metadata.len() + 20 * tiles + 4
    }

    pub(crate) fn write(&self) -> Vec<u8> {
        let variable = self.written_len(self.tiles.len()) - FIXED;
        let mut out = Vec::with_capacity(FIXED + variable);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        let flags = if self.packing.is_empty() { 0 } else { FLAG_PACKED }
            | if self.metadata.is_empty() { 0 } else { FLAG_METADATA };
        out.extend_from_slice(&flags.to_le_bytes());
        for v in [self.depth, self.height, self.width] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let color = self.color_transform.code() << 1;
        let (b22, b23) = match self.version {
            VERSION_V1 => (0, 0),
            VERSION_V2 => {
                let enhanced = if self.enhanced_v2 { MODE_ENHANCED_V2 } else { 0 };
                (self.channels, self.predictor.code() | color | enhanced)
            }
            _ => (self.channels, color),
        };
        out.extend_from_slice(&[self.bits, u8::from(self.signed), b22, b23]);
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.max_mapped.to_le_bytes());
        out.extend_from_slice(&self.slab.to_le_bytes());
        out.extend_from_slice(&self.stripe.to_le_bytes());
        out.extend_from_slice(&(self.tiles.len() as u32).to_le_bytes());
        out.extend_from_slice(&(variable as u32).to_le_bytes());
        out.extend_from_slice(&self.model_2d.0);
        out.extend_from_slice(&self.model_3d.0);
        out.extend_from_slice(&self.sha256);
        let part = |out: &mut Vec<u8>, bytes: &[u8]| {
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        };
        part(&mut out, &self.packing);
        for p in &self.extra_planes {
            out.extend_from_slice(&p.offset.to_le_bytes());
            out.extend_from_slice(&p.max_mapped.to_le_bytes());
            part(&mut out, &p.packing);
        }
        part(&mut out, &self.metadata);
        for t in &self.tiles {
            out.extend_from_slice(&t.offset.to_le_bytes());
            out.extend_from_slice(&t.length.to_le_bytes());
            out.extend_from_slice(&t.stream_crc.to_le_bytes());
            out.extend_from_slice(&t.samples_crc.to_le_bytes());
        }
        let crc = crc32c::crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parses and validates the header at the start of `bytes`.
    ///
    /// # Errors
    ///
    /// [`Error::NotTomoz`] if the magic is missing, [`Error::Unsupported`] for
    /// newer format versions, [`Error::Corrupt`] for inconsistent headers,
    /// [`Error::LimitExceeded`] for volumes of more than `max_samples` samples.
    pub fn parse(bytes: &[u8], max_samples: u64) -> Result<Self, Error> {
        if bytes.len() < 4 || bytes[..4] != MAGIC {
            return Err(Error::NotTomoz);
        }
        let mut r = Reader { bytes, pos: 4 };
        let version = r.u16()?;
        if !(VERSION_V1..=VERSION_V3).contains(&version) {
            return Err(Error::Unsupported(format!("container version {version}")));
        }
        let flags = r.u16()?;
        if flags & !KNOWN_FLAGS != 0 {
            return Err(Error::Unsupported(format!("container flags {flags:#06x}")));
        }
        let (depth, height, width) = (r.u32()?, r.u32()?, r.u32()?);
        let bits = r.u8()?;
        let signed = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(Error::Corrupt("signedness flag")),
        };
        let b22 = r.u8()?;
        let b23 = r.u8()?;
        let (channels, predictor, color_transform, enhanced_v2) = if version == VERSION_V1 {
            if b22 != 0 || b23 != 0 {
                return Err(Error::Corrupt("reserved header field"));
            }
            (1u8, Predictor::Neural, ColorTransform::None, false)
        } else {
            if b22 != 1 && b22 != 3 {
                return Err(Error::Corrupt("channel count"));
            }
            let known = if version == VERSION_V2 { 0x03 | MODE_ENHANCED_V2 } else { 0x02 };
            if b23 & !known != 0 {
                return Err(Error::Unsupported(format!("TMZ{version} coding mode {b23:#04x}")));
            }
            let pred = Predictor::from_code(b23 & 1).ok_or(Error::Corrupt("predictor mode"))?;
            let ct = ColorTransform::from_code((b23 >> 1) & 1).ok_or(Error::Corrupt("color transform"))?;
            let enhanced = (b23 & MODE_ENHANCED_V2) != 0;
            if b22 == 1 && ct != ColorTransform::None {
                return Err(Error::Corrupt("color transform on grayscale volume"));
            }
            if b22 == 3 && signed {
                return Err(Error::Corrupt("signed RGB volumes are not supported"));
            }
            if ct == ColorTransform::YCoCgR && bits > 15 {
                return Err(Error::Corrupt("YCoCg-R requires bits <= 15"));
            }
            (b22, pred, ct, enhanced)
        };
        let offset = r.i32()?;
        let max_mapped = r.i32()?;
        let slab = r.u16()?;
        let stripe = r.u16()?;
        let tile_count = r.u32()? as usize;
        let variable = r.u32()? as usize;
        // Four dimensions can overflow even a u64.
        let samples = u64::from(depth)
            .checked_mul(u64::from(height))
            .and_then(|n| n.checked_mul(u64::from(width)))
            .and_then(|n| n.checked_mul(u64::from(channels)));
        let Some(samples) = samples.filter(|_| depth != 0 && height != 0 && width != 0) else {
            return Err(Error::Corrupt("volume dimensions"));
        };
        if samples > max_samples {
            return Err(Error::LimitExceeded { samples, limit: max_samples });
        }
        if bits == 0 || bits > crate::MAX_BITS || slab == 0 || stripe == 0 {
            return Err(Error::Corrupt("sample format or tiling"));
        }
        let (lo0, hi0) = plane_value_range(bits, signed, color_transform, 0);
        if offset < lo0 || max_mapped < 0 || i64::from(offset) + i64::from(max_mapped) > i64::from(hi0) {
            return Err(Error::Corrupt("value mapping"));
        }
        // In u64: usize is 32 bits on WebAssembly.
        let expected_tiles = u64::from(depth)
            .div_ceil(u64::from(slab))
            .checked_mul(u64::from(height).div_ceil(u64::from(stripe)))
            .and_then(|n| n.checked_mul(u64::from(channels)));
        if expected_tiles != Some(tile_count as u64) {
            return Err(Error::Corrupt("tile count does not match the tiling"));
        }
        if variable.checked_add(FIXED).is_none_or(|n| bytes.len() < n) {
            return Err(Error::Truncated);
        }
        let mut id = || -> Result<[u8; 16], Error> { r.take(16)?.try_into().map_err(|_| Error::Truncated) };
        let model_2d = ModelId(id()?);
        let model_3d = ModelId(id()?);
        let sha256: [u8; 32] = r.take(32)?.try_into().map_err(|_| Error::Truncated)?;
        let packing = r.part()?;
        if (flags & FLAG_PACKED != 0) == packing.is_empty() {
            return Err(Error::Corrupt("packing flag and table disagree"));
        }
        let mut extra_planes = Vec::new();
        if channels == 3 {
            extra_planes.reserve(2);
            for plane_idx in 1..=2 {
                let p_off = r.i32()?;
                let p_max = r.i32()?;
                let (lo, hi) = plane_value_range(bits, signed, color_transform, plane_idx);
                if p_off < lo || p_max < 0 || i64::from(p_off) + i64::from(p_max) > i64::from(hi) {
                    return Err(Error::Corrupt("color plane value mapping"));
                }
                let packing = r.part()?;
                extra_planes.push(PlaneHeader { offset: p_off, max_mapped: p_max, packing });
            }
        }
        let metadata = r.part()?;
        if (flags & FLAG_METADATA != 0) == metadata.is_empty() {
            return Err(Error::Corrupt("metadata flag and length disagree"));
        }
        let mut tiles = Vec::with_capacity(tile_count.min(1 << 20));
        let mut next_offset = 0u64;
        for _ in 0..tile_count {
            let t = TileEntry { offset: r.u64()?, length: r.u32()?, stream_crc: r.u32()?, samples_crc: r.u32()? };
            if t.offset != next_offset {
                return Err(Error::Corrupt("tile table is not contiguous"));
            }
            next_offset = next_offset.checked_add(u64::from(t.length)).ok_or(Error::Corrupt("tile table"))?;
            tiles.push(t);
        }
        let crc_pos = r.pos;
        let crc = r.u32()?;
        if r.pos != FIXED + variable {
            return Err(Error::Corrupt("header length"));
        }
        if crc32c::crc32c(&bytes[..crc_pos]) != crc {
            return Err(Error::Corrupt("header checksum mismatch"));
        }
        Ok(Self {
            version,
            depth,
            height,
            width,
            channels,
            predictor,
            color_transform,
            enhanced_v2,
            bits,
            signed,
            offset,
            max_mapped,
            slab,
            stripe,
            model_2d,
            model_3d,
            sha256,
            packing,
            extra_planes,
            metadata,
            tiles,
            header_len: r.pos,
        })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self.pos.checked_add(n).ok_or(Error::Truncated)?;
        let s = self.bytes.get(self.pos..end).ok_or(Error::Truncated)?;
        self.pos = end;
        Ok(s)
    }

    /// Bytes preceded by their number.
    fn part(&mut self) -> Result<Vec<u8>, Error> {
        let len = self.u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().map_err(|_| Error::Truncated)?))
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| Error::Truncated)?))
    }

    fn i32(&mut self) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().map_err(|_| Error::Truncated)?))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| Error::Truncated)?))
    }
}
