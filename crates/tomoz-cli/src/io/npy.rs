//! NumPy `.npy` arrays of 8- and 16-bit integers.

use std::io::{Read, Write};

use anyhow::{Context, Result, bail};
use tomoz_codec::Volume;

const MAX_HEADER_LEN: usize = 1 << 20;

/// Streams a 2-D `(H, W)` or 3-D `(Z, H, W)` C-ordered array of `u1`, `i1`,
/// `u2` or `i2` samples from `r` directly into 16-bit [`Volume`] storage
/// without buffering the whole file in memory.
pub fn read_reader<R: Read>(mut r: R) -> Result<Volume> {
    let mut prefix = [0u8; 10];
    r.read_exact(&mut prefix).map_err(|_| anyhow::anyhow!("not a .npy file"))?;
    if &prefix[..6] != b"\x93NUMPY" {
        bail!("not a .npy file");
    }
    let major = prefix[6];
    let header_len: usize = match major {
        1 => usize::from(u16::from_le_bytes([prefix[8], prefix[9]])),
        2 | 3 => {
            let mut hi = [0u8; 2];
            r.read_exact(&mut hi).context("truncated .npy header")?;
            u32::from_le_bytes([prefix[8], prefix[9], hi[0], hi[1]]) as usize
        }
        v => bail!("unsupported .npy version {v}"),
    };
    if header_len > MAX_HEADER_LEN {
        bail!(".npy header too large ({header_len} bytes)");
    }
    let mut header_bytes = vec![0u8; header_len];
    r.read_exact(&mut header_bytes).context("truncated .npy header")?;
    let header = std::str::from_utf8(&header_bytes)?;
    let descr = field(header, "descr").context("missing dtype in .npy header")?;
    if field(header, "fortran_order").is_some_and(|v| v.starts_with("True")) {
        bail!("Fortran-ordered arrays are not supported");
    }
    let shape_text = header.split("'shape':").nth(1).context("missing shape in .npy header")?;
    let open = shape_text.find('(').context("bad shape")?;
    let after_open = &shape_text[open + 1..];
    let close = after_open.find(')').context("bad shape")?;
    let shape_text = &after_open[..close];
    let shape: Vec<usize> =
        shape_text.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::parse).collect::<Result<_, _>>()?;
    let (depth, height, width, channels) = match shape[..] {
        [h, w] => (1, h, w, 1usize),
        [z, h, w] => (z, h, w, 1),
        [z, h, w, 3] => (z, h, w, 3),
        _ => bail!("expected a 2-D (H, W), 3-D (Z, H, W) or 4-D RGB (Z, H, W, 3) array, got shape {shape:?}"),
    };
    let n = depth
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .and_then(|v| v.checked_mul(channels))
        .context("array dimensions overflow")?;
    let descr = descr.trim_matches(|c| c == '\'' || c == '"');
    let (bits, signed, big): (u8, bool, bool) = match descr {
        "|u1" | "<u1" | "u1" => (8, false, false),
        "|i1" | "<i1" | "i1" => (8, true, false),
        "<u2" => (16, false, false),
        ">u2" => (16, false, true),
        "<i2" => (16, true, false),
        ">i2" => (16, true, true),
        other => bail!("unsupported dtype {other}: Tomoz codes 8- and 16-bit integers"),
    };
    let mut buf = [0u8; 65536];
    let mut remaining = n;
    if signed {
        if channels == 3 {
            bail!("RGB .npy arrays must be unsigned (uint8 or uint16)");
        }
        let mut samples = Vec::new();
        samples.try_reserve_exact(n).context("cannot allocate volume samples")?;
        if bits == 8 {
            while remaining > 0 {
                let take = remaining.min(buf.len());
                r.read_exact(&mut buf[..take]).context("array data truncated")?;
                samples.extend(buf[..take].iter().map(|&v| i16::from(v as i8)));
                remaining -= take;
            }
        } else {
            while remaining > 0 {
                let take = remaining.min(buf.len() / 2);
                let bytes = &mut buf[..take * 2];
                r.read_exact(bytes).context("array data truncated")?;
                if big {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| i16::from_be_bytes(c)));
                } else {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| i16::from_le_bytes(c)));
                }
                remaining -= take;
            }
        }
        Ok(Volume::from_i16_vec(depth, height, width, bits, samples)?)
    } else {
        let mut samples = Vec::new();
        samples.try_reserve_exact(n).context("cannot allocate volume samples")?;
        if bits == 8 {
            while remaining > 0 {
                let take = remaining.min(buf.len());
                r.read_exact(&mut buf[..take]).context("array data truncated")?;
                samples.extend(buf[..take].iter().map(|&v| u16::from(v)));
                remaining -= take;
            }
        } else {
            while remaining > 0 {
                let take = remaining.min(buf.len() / 2);
                let bytes = &mut buf[..take * 2];
                r.read_exact(bytes).context("array data truncated")?;
                if big {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_be_bytes(c)));
                } else {
                    samples.extend(bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)));
                }
                remaining -= take;
            }
        }
        if channels == 3 {
            Ok(Volume::from_u16_rgb(depth, height, width, bits, samples)?)
        } else {
            Ok(Volume::from_u16_vec(depth, height, width, bits, samples)?)
        }
    }
}

/// Reads a 2-D (H, W) or 3-D (Z, H, W) C-ordered array of `u1`, `i1`, `u2` or
/// `i2` samples from memory.
#[cfg(test)]
pub fn read(bytes: &[u8]) -> Result<Volume> {
    read_reader(bytes)
}

fn field<'a>(header: &'a str, name: &str) -> Option<&'a str> {
    let rest = header.split(&format!("'{name}':")).nth(1)?;
    Some(rest.trim_start().split(',').next()?.trim())
}

/// Streams a volume as a C-ordered 3-D array (2-D if it has one slice) to `w`.
pub fn write_writer<W: Write>(v: &Volume, mut w: W) -> Result<()> {
    let descr = match (v.bits() <= 8, v.signed()) {
        (true, false) => "|u1",
        (true, true) => "|i1",
        (false, false) => "<u2",
        (false, true) => "<i2",
    };
    let shape = match (v.depth(), v.is_rgb()) {
        (1, false) => format!("({}, {})", v.height(), v.width()),
        (d, false) => format!("({d}, {}, {})", v.height(), v.width()),
        (d, true) => format!("({d}, {}, {}, 3)", v.height(), v.width()),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // Pad so that the data starts on a 64-byte boundary, ending with '\n'.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    w.write_all(b"\x93NUMPY\x01\x00")?;
    w.write_all(&(header.len() as u16).to_le_bytes())?;
    w.write_all(header.as_bytes())?;
    let mut buf = [0u8; 65536];
    if let Some(samples) = v.as_i16() {
        if v.bits() <= 8 {
            for chunk in samples.chunks(buf.len()) {
                for (dst, &s) in buf[..chunk.len()].iter_mut().zip(chunk) {
                    *dst = s as u8;
                }
                w.write_all(&buf[..chunk.len()])?;
            }
        } else {
            for chunk in samples.chunks(buf.len() / 2) {
                for (dst, &s) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                    *dst = s.to_le_bytes();
                }
                w.write_all(&buf[..chunk.len() * 2])?;
            }
        }
    } else if let Some(samples) = v.as_u16() {
        if v.bits() <= 8 {
            for chunk in samples.chunks(buf.len()) {
                for (dst, &s) in buf[..chunk.len()].iter_mut().zip(chunk) {
                    *dst = s as u8;
                }
                w.write_all(&buf[..chunk.len()])?;
            }
        } else {
            for chunk in samples.chunks(buf.len() / 2) {
                for (dst, &s) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                    *dst = s.to_le_bytes();
                }
                w.write_all(&buf[..chunk.len() * 2])?;
            }
        }
    }
    Ok(())
}

/// Writes a volume as a C-ordered 3-D array (2-D if it has one slice) into a byte buffer.
#[cfg(test)]
pub fn write(v: &Volume) -> Vec<u8> {
    let elem = if v.bits() <= 8 { 1 } else { 2 };
    let mut out = Vec::with_capacity(128 + v.len() * elem);
    let _ = write_writer(v, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        for (bits, signed) in [(8, false), (8, true), (16, false), (16, true)] {
            let (lo, hi) = tomoz_codec::value_range(bits, signed);
            let samples: Vec<i32> = (0..2 * 3 * 5).map(|i| lo + (i * 997) % (hi - lo + 1)).collect();
            let v = Volume::new(2, 3, 5, bits, signed, samples).unwrap();
            assert_eq!(read(&write(&v)).unwrap(), v);
        }
    }
}
