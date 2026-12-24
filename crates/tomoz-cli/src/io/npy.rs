//! NumPy `.npy` arrays of 8- and 16-bit integers.

use std::io::Read;

use anyhow::{Context, Result, bail};
use tomoz_codec::{Volume, VolumeInfo};

use super::samples::{self, Layout};

const MAX_HEADER_LEN: usize = 1 << 20;

/// Reads the header of a 2-D `(H, W)` or 3-D `(Z, H, W)` C-ordered array of
/// `u1`, `i1`, `u2` or `i2` samples (or 4-D with three channels), leaving `r`
/// at the first sample.
pub fn read_header<R: Read>(mut r: R) -> Result<Layout> {
    let mut prefix = [0u8; 10];
    r.read_exact(&mut prefix).map_err(|_| anyhow::anyhow!("not a .npy file"))?;
    if &prefix[..6] != b"\x93NUMPY" {
        bail!("not a .npy file");
    }
    let major = prefix[6];
    let (prefix_len, header_len) = match major {
        1 => (10, usize::from(u16::from_le_bytes([prefix[8], prefix[9]]))),
        2 | 3 => {
            let mut hi = [0u8; 2];
            r.read_exact(&mut hi).context("truncated .npy header")?;
            (12, u32::from_le_bytes([prefix[8], prefix[9], hi[0], hi[1]]) as usize)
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
        [h, w] => (1, h, w, 1u8),
        [z, h, w] => (z, h, w, 1),
        [z, h, w, 3] => (z, h, w, 3),
        _ => bail!("expected a 2-D (H, W), 3-D (Z, H, W) or 4-D RGB (Z, H, W, 3) array, got shape {shape:?}"),
    };
    let descr = descr.trim_matches(|c| c == '\'' || c == '"');
    let (bits, signed, big_endian): (u8, bool, bool) = match descr {
        "|u1" | "<u1" | "u1" => (8, false, false),
        "|i1" | "<i1" | "i1" => (8, true, false),
        "<u2" => (16, false, false),
        ">u2" => (16, false, true),
        "<i2" => (16, true, false),
        ">i2" => (16, true, true),
        other => bail!("unsupported dtype {other}: Tomoz codes 8- and 16-bit integers"),
    };
    if channels == 3 && signed {
        bail!("RGB .npy arrays must be unsigned (uint8 or uint16)");
    }
    let info = VolumeInfo { depth, height, width, channels, bits, signed };
    let layout = Layout { info, offset: (prefix_len + header_len) as u64, big_endian };
    layout.byte_len().context("array dimensions overflow")?;
    Ok(layout)
}

/// Streams an array accepted by [`read_header`] from `r` into memory.
pub fn read_reader<R: Read>(mut r: R) -> Result<Volume> {
    let layout = read_header(&mut r)?;
    samples::read_volume(r, &layout)
}

/// Reads an array from memory.
#[cfg(test)]
pub fn read(bytes: &[u8]) -> Result<Volume> {
    read_reader(bytes)
}

fn field<'a>(header: &'a str, name: &str) -> Option<&'a str> {
    let rest = header.split(&format!("'{name}':")).nth(1)?;
    Some(rest.trim_start().split(',').next()?.trim())
}

/// Header of a volume as a C-ordered 3-D array (2-D if it has one slice).
pub fn header(info: &VolumeInfo) -> Vec<u8> {
    let descr = match (info.bits <= 8, info.signed) {
        (true, false) => "|u1",
        (true, true) => "|i1",
        (false, false) => "<u2",
        (false, true) => "<i2",
    };
    let shape = match (info.depth, info.channels) {
        (1, 1) => format!("({}, {})", info.height, info.width),
        (d, 1) => format!("({d}, {}, {})", info.height, info.width),
        (d, c) => format!("({d}, {}, {}, {c})", info.height, info.width),
    };
    let mut text = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // Pad so that the data starts on a 64-byte boundary, ending with '\n'.
    while (10 + text.len() + 1) % 64 != 0 {
        text.push(' ');
    }
    text.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(text.len() as u16).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let write = |v: &Volume| {
            let info = samples::info_of(v);
            let mut out = header(&info);
            samples::write_volume(v, &Layout { info, offset: 0, big_endian: false }, &mut out).unwrap();
            out
        };
        for (bits, signed) in [(8, false), (8, true), (16, false), (16, true)] {
            let (lo, hi) = tomoz_codec::value_range(bits, signed);
            let samples: Vec<i32> = (0..2 * 3 * 5).map(|i| lo + (i * 997) % (hi - lo + 1)).collect();
            let v = Volume::new(2, 3, 5, bits, signed, samples).unwrap();
            assert_eq!(read(&write(&v)).unwrap(), v);
        }
    }
}
