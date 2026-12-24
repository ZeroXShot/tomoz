//! Where the tile coders take their samples from.
//!
//! A tile is coded slice after slice, so its samples never have to be in
//! memory all at once: volumes held in memory lend their slices, files are
//! read one slice at a time (see `stream.rs`).

use crate::Error;
use crate::tile::TileGeom;
use crate::volume::Sample;

/// The original samples of one tile.
pub(crate) trait TileSource<S> {
    /// The `height × width` samples of slice `z` of the tile. Encoders ask
    /// for slice 0 first and then for every slice in order.
    fn slice(&mut self, z: usize) -> Result<&[S], Error>;

    /// Reads the samples at `[z, y, x]` and to its right.
    fn read(&self, at: [usize; 3], out: &mut [S]) -> Result<(), Error>;
}

/// A tile of a volume held in memory.
pub(crate) struct InMemory<'a, S> {
    samples: &'a [S],
    vol_height: usize,
    geom: TileGeom,
}

impl<'a, S: Sample> InMemory<'a, S> {
    /// `samples` are those of the whole volume, whose slices have
    /// `vol_height` rows; tiles span its whole width.
    pub(crate) fn new(samples: &'a [S], vol_height: usize, geom: TileGeom) -> Self {
        Self { samples, vol_height, geom }
    }
}

impl<S: Sample> TileSource<S> for InMemory<'_, S> {
    fn slice(&mut self, z: usize) -> Result<&[S], Error> {
        let g = self.geom;
        let start = ((g.z0 + z) * self.vol_height + g.y0) * g.width;
        Ok(&self.samples[start..start + g.height * g.width])
    }

    fn read(&self, [z, y, x]: [usize; 3], out: &mut [S]) -> Result<(), Error> {
        let g = self.geom;
        let start = ((g.z0 + z) * self.vol_height + g.y0 + y) * g.width + x;
        out.copy_from_slice(&self.samples[start..start + out.len()]);
        Ok(())
    }
}

/// A coded tile.
pub(crate) struct EncodedTile {
    pub stream: Vec<u8>,
    /// CRC-32C of the original samples as 16-bit little endian.
    pub samples_crc: u32,
}

/// Continues the CRC-32C `crc` with `samples` as 16-bit little endian.
pub(crate) fn crc_of_samples<S: Sample>(mut crc: u32, samples: &[S]) -> u32 {
    let mut buf = [0u8; 8192];
    for chunk in samples.chunks(4096) {
        for (dst, &v) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
            *dst = v.to_le_bytes();
        }
        crc = crc32c::crc32c_append(crc, &buf[..chunk.len() * 2]);
    }
    crc
}
