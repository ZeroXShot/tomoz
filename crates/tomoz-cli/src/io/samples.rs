//! Volumes stored in files as plain arrays of 8- or 16-bit samples.

use std::fs::File;
use std::io::{self, Read, Write};

use anyhow::{Context, Result};
use tomoz_codec::{ReadBytes, ReadVolume, Shared, Volume, VolumeInfo, WriteVolume};

/// Bytes read or written at once.
const BUFFER: usize = 1 << 16;

/// How a file stores the samples of a volume: one byte each up to 8 bits,
/// two otherwise, in raster order.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub info: VolumeInfo,
    /// Position of the first sample in the file.
    pub offset: u64,
    /// Whether 16-bit samples are big endian.
    pub big_endian: bool,
}

impl Layout {
    fn sample_bytes(&self) -> usize {
        if self.info.bits <= 8 { 1 } else { 2 }
    }

    /// Length of the samples in bytes, `None` if it overflows.
    pub fn byte_len(&self) -> Option<u64> {
        (self.info.samples()? as u64).checked_mul(self.sample_bytes() as u64)
    }

    fn unpack(&self, bytes: &[u8], out: &mut [u16]) {
        let words = bytes.as_chunks::<2>().0;
        match (self.sample_bytes(), self.info.signed, self.big_endian) {
            (1, false, _) => out.iter_mut().zip(bytes).for_each(|(w, &b)| *w = u16::from(b)),
            (1, true, _) => out.iter_mut().zip(bytes).for_each(|(w, &b)| *w = i16::from(b.cast_signed()) as u16),
            (_, _, false) => out.iter_mut().zip(words).for_each(|(w, &b)| *w = u16::from_le_bytes(b)),
            (_, _, true) => out.iter_mut().zip(words).for_each(|(w, &b)| *w = u16::from_be_bytes(b)),
        }
    }

    fn pack(&self, samples: &[u16], out: &mut [u8]) {
        if self.sample_bytes() == 1 {
            out.iter_mut().zip(samples).for_each(|(b, &w)| *b = w as u8);
        } else if self.big_endian {
            out.as_chunks_mut::<2>().0.iter_mut().zip(samples).for_each(|(b, &w)| *b = w.to_be_bytes());
        } else {
            out.as_chunks_mut::<2>().0.iter_mut().zip(samples).for_each(|(b, &w)| *b = w.to_le_bytes());
        }
    }
}

/// A volume whose samples stay in a file.
pub struct SampleFile {
    file: Shared<File>,
    layout: Layout,
}

impl SampleFile {
    pub fn new(file: File, layout: Layout) -> Self {
        Self { file: Shared::new(file), layout }
    }

    /// Bytes in the file after the last sample (negative if some are
    /// missing).
    pub fn excess(&self) -> Result<i128> {
        let end = i128::from(self.layout.offset) + i128::from(self.layout.byte_len().context("volume too large")?);
        Ok(i128::from(self.file.len()?) - end)
    }

    /// Calls `f` with the file position and the samples of every buffer.
    fn chunks(&self, first: usize, len: usize) -> impl Iterator<Item = (u64, std::ops::Range<usize>)> {
        let (size, step) = (self.layout.sample_bytes(), BUFFER / self.layout.sample_bytes());
        let start = self.layout.offset + first as u64 * size as u64;
        (0..len).step_by(step).map(move |i| (start + (i * size) as u64, i..len.min(i + step)))
    }
}

impl ReadVolume for SampleFile {
    fn info(&self) -> VolumeInfo {
        self.layout.info
    }

    fn read_samples(&self, first: usize, out: &mut [u16]) -> io::Result<()> {
        let mut buf = [0u8; BUFFER];
        for (at, part) in self.chunks(first, out.len()) {
            let bytes = &mut buf[..part.len() * self.layout.sample_bytes()];
            self.file.read_bytes(at, bytes)?;
            self.layout.unpack(bytes, &mut out[part]);
        }
        Ok(())
    }
}

impl WriteVolume for SampleFile {
    fn write_samples(&self, first: usize, samples: &[u16]) -> io::Result<()> {
        let mut buf = [0u8; BUFFER];
        for (at, part) in self.chunks(first, samples.len()) {
            let bytes = &mut buf[..part.len() * self.layout.sample_bytes()];
            self.layout.pack(&samples[part], bytes);
            self.file.write_bytes(at, bytes)?;
        }
        Ok(())
    }
}

/// Reads the samples of a volume from a stream positioned at the first one.
pub fn read_volume<R: Read>(mut r: R, layout: &Layout) -> Result<Volume> {
    let i = layout.info;
    let n = i.samples().context("volume dimensions overflow")?;
    let mut buf = [0u8; BUFFER];
    let mut words = [0u16; BUFFER];
    let step = BUFFER / layout.sample_bytes();
    let mut next = |remaining: usize| -> Result<([u16; BUFFER], usize)> {
        let take = remaining.min(step);
        let bytes = &mut buf[..take * layout.sample_bytes()];
        r.read_exact(bytes).context("the sample data are truncated")?;
        layout.unpack(bytes, &mut words[..take]);
        Ok((words, take))
    };
    if i.signed {
        let mut samples = Vec::new();
        samples.try_reserve_exact(n).context("cannot allocate the volume")?;
        while samples.len() < n {
            let (words, len) = next(n - samples.len())?;
            samples.extend(words[..len].iter().map(|w| w.cast_signed()));
        }
        Ok(Volume::from_i16_vec(i.depth, i.height, i.width, i.bits, samples)?)
    } else {
        let mut samples = Vec::new();
        samples.try_reserve_exact(n).context("cannot allocate the volume")?;
        while samples.len() < n {
            let (words, len) = next(n - samples.len())?;
            samples.extend_from_slice(&words[..len]);
        }
        if i.channels == 3 {
            Ok(Volume::from_u16_rgb(i.depth, i.height, i.width, i.bits, samples)?)
        } else {
            Ok(Volume::from_u16_vec(i.depth, i.height, i.width, i.bits, samples)?)
        }
    }
}

/// Writes the samples of `volume` in the format of `layout`.
pub fn write_volume<W: Write>(volume: &Volume, layout: &Layout, mut w: W) -> Result<()> {
    let mut buf = [0u8; BUFFER];
    let mut words = [0u16; BUFFER];
    let step = BUFFER / layout.sample_bytes();
    let mut write = |words: &[u16]| -> Result<()> {
        let bytes = &mut buf[..words.len() * layout.sample_bytes()];
        layout.pack(words, bytes);
        Ok(w.write_all(bytes)?)
    };
    if let Some(samples) = volume.as_i16() {
        for chunk in samples.chunks(step) {
            words.iter_mut().zip(chunk).for_each(|(w, s)| *w = s.cast_unsigned());
            write(&words[..chunk.len()])?;
        }
    } else if let Some(samples) = volume.as_u16() {
        for chunk in samples.chunks(step) {
            write(chunk)?;
        }
    }
    Ok(())
}

/// Shape and sample format of a volume in memory.
#[cfg(test)]
pub fn info_of(v: &Volume) -> VolumeInfo {
    VolumeInfo {
        depth: v.depth(),
        height: v.height(),
        width: v.width(),
        channels: v.channels() as u8,
        bits: v.bits(),
        signed: v.signed(),
    }
}
