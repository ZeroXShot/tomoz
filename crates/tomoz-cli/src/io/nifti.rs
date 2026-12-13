//! NIfTI-1 images (`.nii`, `.nii.gz`) of 8- and 16-bit integers.
//!
//! The header and extensions (everything before the voxel data) are kept
//! verbatim as container metadata, so an uncompressed `.nii` file is restored
//! byte for byte.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use tomoz_codec::Volume;

/// Prefix of the metadata that marks a NIfTI header.
pub const METADATA_TAG: &[u8; 8] = b"nifti1\0\0";

/// A NIfTI image split into its header bytes and its voxels.
pub struct Nifti {
    /// Header and extensions, up to the voxel offset.
    pub header: Vec<u8>,
    /// Voxels as a volume of `dim[3] * dim[4]` slices.
    pub volume: Volume,
    big_endian: bool,
}

/// Upper bound on an uncompressed NIfTI file read from gzip (guards against
/// gzip bombs).
const MAX_NIFTI_BYTES: u64 = 4 << 30;
/// Maximum NIfTI header + extension bytes (matches the container's 16 MiB metadata limit).
const MAX_HEADER_BYTES: usize = 16 << 20;

/// Streams a NIfTI-1 file (plain `.nii` or gzip-compressed `.nii.gz`) from disk
/// without buffering the whole uncompressed file in memory.
pub fn read_file(path: &Path) -> Result<Nifti> {
    let mut reader = BufReader::new(File::open(path).with_context(|| format!("reading {}", path.display()))?);
    let peek = reader.fill_buf().with_context(|| format!("reading {}", path.display()))?;
    if peek.starts_with(&[0x1f, 0x8b]) {
        let limited = flate2::read::MultiGzDecoder::new(reader).take(MAX_NIFTI_BYTES + 1);
        read_reader(limited, Some(MAX_NIFTI_BYTES))
    } else {
        read_reader(reader, None)
    }
}

/// Streams a single uncompressed NIfTI-1 image from `r` directly into 16-bit
/// [`Volume`] storage.
pub fn read_reader<R: Read>(mut r: R, max_bytes: Option<u64>) -> Result<Nifti> {
    let mut fixed = [0u8; 352];
    r.read_exact(&mut fixed).map_err(|_| anyhow::anyhow!("too short for a NIfTI-1 file"))?;
    let big_endian = match (i32::from_le_bytes(fixed[0..4].try_into()?), i32::from_be_bytes(fixed[0..4].try_into()?)) {
        (348, _) => false,
        (_, 348) => true,
        _ => bail!("not a NIfTI-1 file (sizeof_hdr is not 348)"),
    };
    let i16_at = |o: usize| {
        let b = [fixed[o], fixed[o + 1]];
        if big_endian { i16::from_be_bytes(b) } else { i16::from_le_bytes(b) }
    };
    let f32_at = |o: usize| {
        let b = [fixed[o], fixed[o + 1], fixed[o + 2], fixed[o + 3]];
        if big_endian { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) }
    };
    if &fixed[344..347] != b"n+1" {
        bail!("only single-file NIfTI-1 images (magic n+1) are supported");
    }
    let dims: Vec<usize> = (0..8).map(|i| i16_at(40 + 2 * i).max(0) as usize).collect();
    if dims[0] < 2 || dims[0] > 4 {
        bail!("NIfTI images with {} dimensions are not supported", dims[0]);
    }
    let (w, h) = (dims[1].max(1), dims[2].max(1));
    let depth = (if dims[0] >= 3 { dims[3].max(1) } else { 1 })
        .checked_mul(if dims[0] >= 4 { dims[4].max(1) } else { 1 })
        .context("NIfTI dimensions overflow")?;
    let datatype = i16_at(70);
    let offset = f32_at(108);
    if !(offset >= 352.0 && offset.fract() == 0.0 && offset <= MAX_HEADER_BYTES as f32) {
        bail!("invalid voxel offset {offset}");
    }
    let offset = offset as usize;
    let (bits, signed): (u8, bool) = match datatype {
        2 => (8, false),
        256 => (8, true),
        4 => (16, true),
        512 => (16, false),
        t => bail!("NIfTI datatype {t} is not supported: Tomoz codes 8- and 16-bit integers"),
    };
    let n = w.checked_mul(h).and_then(|v| v.checked_mul(depth)).context("NIfTI dimensions overflow")?;
    let expected = n.checked_mul(usize::from(bits / 8)).context("NIfTI byte length overflow")?;
    if let Some(limit) = max_bytes
        && (offset as u64).checked_add(expected as u64).is_none_or(|t| t > limit)
    {
        bail!("decompressed NIfTI exceeds {limit} bytes");
    }
    let mut header = Vec::with_capacity(offset);
    header.extend_from_slice(&fixed);
    if offset > 352 {
        header.resize(offset, 0);
        r.read_exact(&mut header[352..]).context("voxel data missing")?;
    }
    let mut buf = [0u8; 65536];
    let mut remaining = n;
    let volume = if signed {
        let mut samples = Vec::new();
        samples.try_reserve_exact(n).context("cannot allocate NIfTI samples")?;
        if bits == 8 {
            while remaining > 0 {
                let take = remaining.min(buf.len());
                r.read_exact(&mut buf[..take]).context("voxel data truncated")?;
                samples.extend(buf[..take].iter().map(|&v| i16::from(v as i8)));
                remaining -= take;
            }
        } else {
            while remaining > 0 {
                let take = remaining.min(buf.len() / 2);
                let bytes = &mut buf[..take * 2];
                r.read_exact(bytes).context("voxel data truncated")?;
                if big_endian {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| i16::from_be_bytes(c)));
                } else {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| i16::from_le_bytes(c)));
                }
                remaining -= take;
            }
        }
        Volume::from_i16_vec(depth, h, w, bits, samples)?
    } else {
        let mut samples = Vec::new();
        samples.try_reserve_exact(n).context("cannot allocate NIfTI samples")?;
        if bits == 8 {
            while remaining > 0 {
                let take = remaining.min(buf.len());
                r.read_exact(&mut buf[..take]).context("voxel data truncated")?;
                samples.extend(buf[..take].iter().map(|&v| u16::from(v)));
                remaining -= take;
            }
        } else {
            while remaining > 0 {
                let take = remaining.min(buf.len() / 2);
                let bytes = &mut buf[..take * 2];
                r.read_exact(bytes).context("voxel data truncated")?;
                if big_endian {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_be_bytes(c)));
                } else {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)));
                }
                remaining -= take;
            }
        }
        Volume::from_u16_vec(depth, h, w, bits, samples)?
    };
    let mut extra = [0u8; 1];
    if r.read(&mut extra)? > 0 {
        bail!("trailing bytes after the voxel data are not supported");
    }
    Ok(Nifti { header, volume, big_endian })
}

#[cfg(test)]
pub fn read(bytes: &[u8]) -> Result<Nifti> {
    read_reader(bytes, None)
}

impl Nifti {
    /// Container metadata: tag, endianness flag, header bytes.
    pub fn metadata(&self) -> Vec<u8> {
        let mut m = METADATA_TAG.to_vec();
        m.push(u8::from(self.big_endian));
        m.extend_from_slice(&self.header);
        m
    }

    /// Streams the rebuilt NIfTI file from container metadata and decoded voxels to `w`.
    pub fn write_writer<W: Write>(metadata: &[u8], volume: &Volume, mut w: W) -> Result<()> {
        let rest = metadata.strip_prefix(METADATA_TAG.as_slice()).context("metadata is not a NIfTI header")?;
        let (&big, header) = rest.split_first().context("truncated NIfTI metadata")?;
        w.write_all(header)?;
        let mut buf = [0u8; 65536];
        macro_rules! write_slice {
            ($samples:expr) => {
                if volume.bits() <= 8 {
                    for chunk in $samples.chunks(buf.len()) {
                        for (dst, &s) in buf[..chunk.len()].iter_mut().zip(chunk) {
                            *dst = s as u8;
                        }
                        w.write_all(&buf[..chunk.len()])?;
                    }
                } else if big == 1 {
                    for chunk in $samples.chunks(buf.len() / 2) {
                        for (dst, &s) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                            *dst = s.to_be_bytes();
                        }
                        w.write_all(&buf[..chunk.len() * 2])?;
                    }
                } else {
                    for chunk in $samples.chunks(buf.len() / 2) {
                        for (dst, &s) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                            *dst = s.to_le_bytes();
                        }
                        w.write_all(&buf[..chunk.len() * 2])?;
                    }
                }
            };
        }
        if let Some(s) = volume.as_i16() {
            write_slice!(s);
        } else if let Some(s) = volume.as_u16() {
            write_slice!(s);
        }
        Ok(())
    }

    /// Rebuilds the file into a byte buffer (used by tests).
    #[cfg(test)]
    pub fn restore(metadata: &[u8], volume: &Volume) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        Self::write_writer(metadata, volume, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(datatype: i16, dims: [i16; 4], data: &[u8]) -> Vec<u8> {
        let mut h = vec![0u8; 352];
        h[0..4].copy_from_slice(&348i32.to_le_bytes());
        h[40..42].copy_from_slice(&dims[0].to_le_bytes());
        for (i, d) in dims[1..].iter().enumerate() {
            h[42 + 2 * i..44 + 2 * i].copy_from_slice(&d.to_le_bytes());
        }
        h[70..72].copy_from_slice(&datatype.to_le_bytes());
        h[108..112].copy_from_slice(&352f32.to_le_bytes());
        h[344..348].copy_from_slice(b"n+1\0");
        h.extend_from_slice(data);
        h
    }

    #[test]
    fn int16_roundtrip_is_byte_exact() {
        let data: Vec<u8> = (0..2 * 3 * 4i16).flat_map(|v| (v * 300 - 900).to_le_bytes()).collect();
        let bytes = file(4, [3, 4, 3, 2], &data);
        let n = read(&bytes).unwrap();
        assert_eq!((n.volume.depth(), n.volume.height(), n.volume.width()), (2, 3, 4));
        assert_eq!(n.volume.sample(1), -600);
        assert_eq!(Nifti::restore(&n.metadata(), &n.volume).unwrap(), bytes);
    }

    #[test]
    fn floats_are_rejected() {
        assert!(read(&file(16, [3, 2, 2, 1], &[0; 16])).is_err());
    }
}
