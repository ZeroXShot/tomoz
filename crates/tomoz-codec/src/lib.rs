//! Learned, deterministic lossless compression of medical image volumes.
//!
//! Tomoz codes each sample of a volume with a prediction from a small
//! integer neural network that sees the causal neighbourhood of the sample
//! in its own slice and in the two previous slices. The network outputs the
//! coefficients of a local linear predictor and a scale; an adaptive range
//! coder codes the residual in a context chosen by that scale. Because the
//! network and every step around it run on integers with specified rounding
//! ([`tomoz_nn`]), the decoder reproduces the encoder's predictions exactly
//! on every platform.
//!
//! Volumes are cut into tiles (a slab of consecutive slices × a stripe of
//! rows) coded independently, which allows parallel coding and decoding a
//! slice without decoding the whole volume. Every tile carries checksums of
//! its stream and of its samples, and the container a SHA-256 of all
//! samples.
//!
//! ```
//! use tomoz_codec::{DecodeOptions, EncodeOptions, ModelSet, Volume, decode, encode};
//!
//! let samples: Vec<i32> = (0..4 * 32 * 32).map(|i| (i % 97) as i32).collect();
//! let volume = Volume::new(4, 32, 32, 12, false, samples)?;
//! let models = ModelSet::untrained();
//! let bytes = encode(&volume, &EncodeOptions::with_models(models.clone()))?;
//! let back = decode(&bytes, &DecodeOptions::with_registry(&models))?;
//! assert_eq!(back, volume);
//! # Ok::<(), tomoz_codec::Error>(())
//! ```

mod container;
mod context;
mod math;
mod model;
mod residual;
mod tile;
mod volume;

pub use container::{DEFAULT_MAX_SAMPLES, Header, TRUSTED_MAX_SAMPLES};
pub use model::{
    FLAT_CONTEXTS, INPUTS_2D, INPUTS_3D, Model, ModelId, ModelKind, ModelRegistry, ModelSet, OUTPUTS, Priors, Profile,
    SIGN_CONTEXTS, TOKEN_CONTEXTS, TOKENS,
};
pub use volume::{MAX_BITS, Volume, value_range};

use container::{TileEntry, VERSION};
use tile::TileGeom;
use volume::{Mapping, Sample, Storage};

/// Errors of the codec.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The data is not a Tomoz container.
    #[error("not a Tomoz container")]
    NotTomoz,
    /// The data ends before the container does.
    #[error("container is truncated")]
    Truncated,
    /// The container uses a feature this version does not support.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The container is internally inconsistent.
    #[error("corrupt container: {0}")]
    Corrupt(&'static str),
    /// A checksum does not match.
    #[error("checksum mismatch in {0}")]
    Checksum(String),
    /// The container names a model this decoder does not have.
    #[error("model {0} is not available")]
    UnknownModel(ModelId),
    /// A model file is invalid.
    #[error("invalid model: {0}")]
    Model(String),
    /// The volume passed to the encoder is invalid.
    #[error("invalid volume: {0}")]
    InvalidVolume(String),
    /// Memory for the decoded samples cannot be allocated.
    #[error("cannot allocate {0} samples")]
    TooLarge(usize),
    /// The volume is larger than [`DecodeOptions::max_samples`] allows. The
    /// container may be valid: raise the limit to decode it if the file is
    /// trusted and the memory is available.
    #[error(
        "volume of {samples} samples exceeds the decoder limit of {limit} samples \
         (raise max_samples to decode it)"
    )]
    LimitExceeded {
        /// Samples of the volume.
        samples: u64,
        /// The limit in force.
        limit: u64,
    },
}

/// Encoder settings. None of them affects the decoded samples; the tiling
/// trades compression for parallelism and random access.
#[derive(Clone, Debug)]
pub struct EncodeOptions {
    /// Models to code with.
    pub models: ModelSet,
    /// Slices per tile.
    pub slab: u16,
    /// Rows per tile.
    pub stripe: u16,
    /// Allow histogram packing of sparse value sets.
    pub packing: bool,
    /// Worker threads (`None`: one per core; `Some(1)`: the calling thread).
    pub threads: Option<usize>,
}

impl EncodeOptions {
    /// Default tiling (32 slices × 512 rows) with the given models.
    #[must_use]
    pub fn with_models(models: ModelSet) -> Self {
        Self { models, slab: 32, stripe: 512, packing: true, threads: None }
    }

    /// Default tiling (32 slices × 512 rows) with a built-in predictor [`Profile`].
    #[must_use]
    pub fn with_profile(profile: Profile) -> Self {
        Self::with_models(ModelSet::for_profile(profile))
    }
}

/// Decoder settings.
#[derive(Clone, Copy)]
pub struct DecodeOptions<'a> {
    /// Where models named by the container are looked up.
    pub registry: &'a dyn ModelRegistry,
    /// Largest volume, in samples, the decoder accepts (default
    /// [`DEFAULT_MAX_SAMPLES`], 2³⁰). The samples are held as 16-bit
    /// integers, so callers decoding untrusted containers should set a limit
    /// that fits their memory: a few bytes of container can describe a large
    /// constant volume. Callers decoding files they trust can raise it, up to
    /// [`TRUSTED_MAX_SAMPLES`] (the default of Tomoz 0.1 and 0.2); a larger
    /// volume is refused with [`Error::LimitExceeded`].
    pub max_samples: u64,
    /// Check the SHA-256 of the decoded samples (the per-tile checksums are
    /// always checked).
    pub verify_sha256: bool,
    /// Worker threads (`None`: one per core; `Some(1)`: the calling thread).
    pub threads: Option<usize>,
}

impl<'a> DecodeOptions<'a> {
    /// Default limits with the given model registry.
    #[must_use]
    pub fn with_registry(registry: &'a dyn ModelRegistry) -> Self {
        Self { registry, max_samples: DEFAULT_MAX_SAMPLES, verify_sha256: true, threads: None }
    }
}

fn tiles(depth: usize, height: usize, slab: usize, stripe: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::new();
    for z0 in (0..depth).step_by(slab) {
        for y0 in (0..height).step_by(stripe) {
            out.push((z0, y0, slab.min(depth - z0), stripe.min(height - y0)));
        }
    }
    out
}

/// Unmaps one L1-hot decoded row `mapped` into `dst_row`, validates sample
/// bounds when `all_in_range` is false, and folds the 16-bit LE bytes into `crc`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn unmap_row_and_crc<S: Sample>(
    mapped: &[u16],
    dst_row: &mut [S],
    offset: i32,
    table: Option<&[i32]>,
    all_in_range: bool,
    lo: i32,
    hi: i32,
    in_range: &mut bool,
    crc: &mut u32,
    crc_buf: &mut [u8; 8192],
) {
    if all_in_range {
        match table {
            None => {
                for (dst, &m) in dst_row.iter_mut().zip(mapped) {
                    *dst = S::from_i32(i32::from(m) + offset);
                }
            }
            Some(t) => {
                for (dst, &m) in dst_row.iter_mut().zip(mapped) {
                    *dst = S::from_i32(t[usize::from(m)] + offset);
                }
            }
        }
    } else {
        let mut ok = *in_range;
        match table {
            None => {
                for (dst, &m) in dst_row.iter_mut().zip(mapped) {
                    let orig = i32::from(m) + offset;
                    ok &= orig >= lo && orig <= hi;
                    *dst = S::from_i32(orig);
                }
            }
            Some(t) => {
                for (dst, &m) in dst_row.iter_mut().zip(mapped) {
                    let orig = t[usize::from(m)] + offset;
                    ok &= orig >= lo && orig <= hi;
                    *dst = S::from_i32(orig);
                }
            }
        }
        *in_range = ok;
    }
    for chunk in dst_row.chunks(4096) {
        for (dst, &v) in crc_buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
            *dst = v.to_le_bytes();
        }
        *crc = crc32c::crc32c_append(*crc, &crc_buf[..chunk.len() * 2]);
    }
}

/// CRC-32C of the original 16-bit little-endian samples belonging to `geom`,
/// read directly from the volume slice without copying or unmapping.
fn crc_of_tile_samples<S: Sample>(samples: &[S], vol_height: usize, vol_width: usize, geom: TileGeom) -> u32 {
    let mut crc = 0u32;
    let mut buf = [0u8; 8192];
    for z in geom.z0..geom.z0 + geom.depth {
        for y in geom.y0..geom.y0 + geom.height {
            let start = (z * vol_height + y) * vol_width;
            for chunk in samples[start..start + geom.width].chunks(4096) {
                for (dst, &v) in buf.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                    *dst = v.to_le_bytes();
                }
                crc = crc32c::crc32c_append(crc, &buf[..chunk.len() * 2]);
            }
        }
    }
    crc
}

/// A thread pool of `threads` workers, built once per size and then reused:
/// building a pool spawns its threads, which costs more than coding a small
/// volume. `None` if the pool cannot be built (the caller then runs on the
/// calling thread). At most a few sizes are kept; others get a fresh pool.
#[cfg(feature = "parallel")]
fn thread_pool(threads: usize) -> Option<std::sync::Arc<rayon::ThreadPool>> {
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};
    /// Pools by number of threads.
    type Pools = Mutex<Vec<(usize, Arc<rayon::ThreadPool>)>>;
    const KEPT: usize = 8;
    static POOLS: OnceLock<Pools> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(Vec::new()));
    if let Some((_, pool)) = pools.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(t, _)| *t == threads) {
        return Some(pool.clone());
    }
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()?);
    let mut pools = pools.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, existing)) = pools.iter().find(|(t, _)| *t == threads) {
        return Some(existing.clone());
    }
    if pools.len() < KEPT {
        pools.push((threads, pool.clone()));
    }
    Some(pool)
}

/// Runs `f` on every tile index, in parallel unless `threads == Some(1)`.
/// The result does not depend on the number of threads.
#[cfg(feature = "parallel")]
fn map_tiles<T: Send, F: Fn(usize) -> T + Sync + Send>(n: usize, threads: Option<usize>, f: F) -> Vec<T> {
    use rayon::prelude::*;
    match threads {
        Some(1) => (0..n).map(f).collect(),
        Some(t) => match thread_pool(t) {
            Some(pool) => pool.install(|| (0..n).into_par_iter().map(&f).collect()),
            None => (0..n).map(f).collect(),
        },
        None => (0..n).into_par_iter().map(f).collect(),
    }
}

#[cfg(not(feature = "parallel"))]
fn map_tiles<T, F: Fn(usize) -> T>(n: usize, _threads: Option<usize>, f: F) -> Vec<T> {
    (0..n).map(f).collect()
}

/// Runs `f` on every mutable chunk of `slice` of size `chunk_len`, in parallel
/// unless `threads == Some(1)`.
#[cfg(feature = "parallel")]
fn try_for_each_chunk<S: Send, F: Fn(usize, &mut [S]) -> Result<(), Error> + Sync + Send>(
    slice: &mut [S],
    chunk_len: usize,
    threads: Option<usize>,
    f: F,
) -> Result<(), Error> {
    use rayon::prelude::*;
    match threads {
        Some(1) => slice.chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c)),
        Some(t) => match thread_pool(t) {
            Some(pool) => pool.install(|| slice.par_chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c))),
            None => slice.chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c)),
        },
        None => slice.par_chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c)),
    }
}

#[cfg(not(feature = "parallel"))]
fn try_for_each_chunk<S, F: Fn(usize, &mut [S]) -> Result<(), Error>>(
    slice: &mut [S],
    chunk_len: usize,
    _threads: Option<usize>,
    f: F,
) -> Result<(), Error> {
    slice.chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c))
}

/// Compresses a volume.
///
/// # Errors
///
/// [`Error::InvalidVolume`] if the tiling is invalid.
pub fn encode(volume: &Volume, options: &EncodeOptions) -> Result<Vec<u8>, Error> {
    encode_with_metadata(volume, &[], options)
}

/// Compresses a volume and stores `metadata` (opaque bytes, at most 16 MiB)
/// in the container header, where [`inspect`] finds it.
///
/// # Errors
///
/// [`Error::InvalidVolume`] if the tiling is invalid or the metadata too
/// large.
pub fn encode_with_metadata(volume: &Volume, metadata: &[u8], options: &EncodeOptions) -> Result<Vec<u8>, Error> {
    if metadata.len() > 1 << 24 {
        return Err(Error::InvalidVolume("metadata larger than 16 MiB".into()));
    }
    if options.slab == 0 || options.stripe == 0 {
        return Err(Error::InvalidVolume("tile dimensions must be positive".into()));
    }
    let (d, h, w) = (volume.depth(), volume.height(), volume.width());
    if u32::try_from(d).is_err() || u32::try_from(h).is_err() || u32::try_from(w).is_err() {
        return Err(Error::InvalidVolume("dimension exceeds 2^32 - 1".into()));
    }
    let mapping = Mapping::analyze_storage(volume.storage(), options.packing);
    let rank = mapping.rank_table();
    let max_value = i64::from(mapping.max_mapped);
    let layout = tiles(d, h, usize::from(options.slab), usize::from(options.stripe));
    let encode_one = |i: usize| -> Result<(Vec<u8>, u32), Error> {
        let (z0, y0, depth, height) = layout[i];
        let geom = TileGeom { z0, y0, depth, height, width: w };
        match volume.storage() {
            Storage::Unsigned(s) => {
                let stream = tile::encode(s, h, w, geom, mapping.offset, rank.as_deref(), &options.models, max_value)?;
                Ok((stream, crc_of_tile_samples(s, h, w, geom)))
            }
            Storage::Signed(s) => {
                let stream = tile::encode(s, h, w, geom, mapping.offset, rank.as_deref(), &options.models, max_value)?;
                Ok((stream, crc_of_tile_samples(s, h, w, geom)))
            }
        }
    };
    #[cfg(feature = "parallel")]
    let (streams, sha256) = {
        use rayon::prelude::*;
        match options.threads {
            Some(1) => ((0..layout.len()).map(&encode_one).collect::<Result<Vec<_>, _>>()?, volume.sha256()),
            Some(t) => match thread_pool(t) {
                Some(pool) => {
                    let (s, digest) = pool.install(|| {
                        rayon::join(
                            || (0..layout.len()).into_par_iter().map(&encode_one).collect::<Result<Vec<_>, _>>(),
                            || volume.sha256(),
                        )
                    });
                    (s?, digest)
                }
                None => ((0..layout.len()).map(&encode_one).collect::<Result<Vec<_>, _>>()?, volume.sha256()),
            },
            None => {
                let (s, digest) = rayon::join(
                    || (0..layout.len()).into_par_iter().map(&encode_one).collect::<Result<Vec<_>, _>>(),
                    || volume.sha256(),
                );
                (s?, digest)
            }
        }
    };
    #[cfg(not(feature = "parallel"))]
    let (streams, sha256) = ((0..layout.len()).map(&encode_one).collect::<Result<Vec<_>, _>>()?, volume.sha256());
    let mut entries = Vec::with_capacity(streams.len());
    let mut offset = 0u64;
    for (stream, samples_crc) in &streams {
        let length = u32::try_from(stream.len()).map_err(|_| Error::InvalidVolume("tile larger than 4 GiB".into()))?;
        entries.push(TileEntry { offset, length, stream_crc: crc32c::crc32c(stream), samples_crc: *samples_crc });
        offset += u64::from(length);
    }
    let header = Header {
        version: VERSION,
        depth: d as u32,
        height: h as u32,
        width: w as u32,
        bits: volume.bits(),
        signed: volume.signed(),
        offset: mapping.offset,
        max_mapped: mapping.max_mapped,
        slab: options.slab,
        stripe: options.stripe,
        model_2d: options.models.two_d.id(),
        model_3d: options.models.three_d.id(),
        sha256,
        packing: mapping.encode_table(),
        metadata: metadata.to_vec(),
        tiles: entries,
        header_len: 0,
    };
    let header_bytes = header.write();
    let total_len = header_bytes.len() + offset as usize;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header_bytes);
    for (stream, _) in streams {
        out.extend_from_slice(&stream);
    }
    Ok(out)
}

/// Predictions of every sample, tile by tile in raster order: `None` where
/// the flat-region flag alone codes the sample, else the predicted mean in
/// 1/16 units and the log2 scale in 1/8 octaves. For tests against the
/// reference implementation and for diagnostics.
#[doc(hidden)]
#[must_use]
pub fn trace_predictions(volume: &Volume, options: &EncodeOptions) -> Vec<Option<(i64, i64)>> {
    let (d, h, w) = (volume.depth(), volume.height(), volume.width());
    let mapping = Mapping::analyze_storage(volume.storage(), options.packing);
    let rank = mapping.rank_table();
    let mut out = Vec::with_capacity(volume.len());
    for (z0, y0, depth, height) in tiles(d, h, usize::from(options.slab), usize::from(options.stripe)) {
        let geom = TileGeom { z0, y0, depth, height, width: w };
        let max_v = i64::from(mapping.max_mapped);
        match volume.storage() {
            Storage::Unsigned(s) => {
                out.extend(tile::trace(s, h, w, geom, mapping.offset, rank.as_deref(), &options.models, max_v));
            }
            Storage::Signed(s) => {
                out.extend(tile::trace(s, h, w, geom, mapping.offset, rank.as_deref(), &options.models, max_v));
            }
        }
    }
    out
}

/// Reads the header of a container without decoding it.
///
/// # Errors
///
/// As [`Header::parse`].
pub fn inspect(bytes: &[u8]) -> Result<Header, Error> {
    Header::parse(bytes, u64::MAX)
}

/// A container whose header has been checked and whose models are resolved.
struct Prepared<'a> {
    header: Header,
    models: ModelSet,
    mapping: Mapping,
    data: &'a [u8],
    layout: Vec<(usize, usize, usize, usize)>,
}

fn prepare<'a>(bytes: &'a [u8], options: &DecodeOptions<'_>) -> Result<Prepared<'a>, Error> {
    let header = Header::parse(bytes, options.max_samples)?;
    let models = ModelSet {
        two_d: options.registry.get(&header.model_2d).ok_or(Error::UnknownModel(header.model_2d))?,
        three_d: options.registry.get(&header.model_3d).ok_or(Error::UnknownModel(header.model_3d))?,
    };
    if models.two_d.kind() != ModelKind::TwoD || models.three_d.kind() != ModelKind::ThreeD {
        return Err(Error::Corrupt("model kinds do not match their roles"));
    }
    let mapping = if header.packed() {
        Mapping::decode_table(&header.packing, header.offset, header.max_mapped)?
    } else {
        Mapping { offset: header.offset, max_mapped: header.max_mapped, table: None }
    };
    let data = &bytes[header.header_len..];
    if (data.len() as u64) < header.data_len() {
        return Err(Error::Truncated);
    }
    let layout =
        tiles(header.depth as usize, header.height as usize, usize::from(header.slab), usize::from(header.stripe));
    Ok(Prepared { header, models, mapping, data, layout })
}

impl Prepared<'_> {
    fn all_in_range(&self, lo: i32, hi: i32) -> bool {
        let off = i64::from(self.mapping.offset);
        let (lo, hi) = (i64::from(lo), i64::from(hi));
        match &self.mapping.table {
            None => off >= lo && off + i64::from(self.mapping.max_mapped) <= hi,
            Some(t) => {
                t.first().is_none_or(|&f| off + i64::from(f) >= lo)
                    && t.last().is_none_or(|&l| off + i64::from(l) <= hi)
            }
        }
    }

    /// Decodes a single tile directly into a contiguous 16-bit destination slice
    /// (unmapping samples, checking bounds and computing CRC-32C per L1-hot row).
    fn decode_tile_contiguous<S: Sample>(&self, tile_idx: usize, dst: &mut [S]) -> Result<(), Error> {
        let entry = self.header.tiles[tile_idx];
        let stream = &self.data[entry.offset as usize..(entry.offset + u64::from(entry.length)) as usize];
        if crc32c::crc32c(stream) != entry.stream_crc {
            return Err(Error::Checksum(format!("stream of tile {tile_idx}")));
        }
        let (z0, y0, depth, height) = self.layout[tile_idx];
        let w = self.header.width as usize;
        let geom = TileGeom { z0, y0, depth, height, width: w };
        let max_value = i64::from(self.header.max_mapped);
        let (lo, hi) = value_range(self.header.bits, self.header.signed);
        let all_in_range = self.all_in_range(lo, hi);
        let offset = self.mapping.offset;
        let table = self.mapping.table.as_deref();
        let mut crc = 0u32;
        let mut crc_buf = [0u8; 8192];
        let mut in_range = true;
        tile::decode_rows_with(stream, geom, &self.models, max_value, |z, y, row| {
            let start = (z * height + y) * w;
            unmap_row_and_crc(
                row,
                &mut dst[start..start + w],
                offset,
                table,
                all_in_range,
                lo,
                hi,
                &mut in_range,
                &mut crc,
                &mut crc_buf,
            );
        })?;
        if crc != entry.samples_crc {
            return Err(Error::Checksum(format!("samples of tile {tile_idx}")));
        }
        if !in_range {
            return Err(Error::Corrupt("decoded values outside the declared format"));
        }
        Ok(())
    }

    /// Decodes a single tile directly into its stripe rows inside a slab buffer
    /// of shape `depth × vol_height × width`.
    fn decode_tile_strided<S: Sample>(&self, tile_idx: usize, slab_dst: &mut [S]) -> Result<(), Error> {
        let entry = self.header.tiles[tile_idx];
        let stream = &self.data[entry.offset as usize..(entry.offset + u64::from(entry.length)) as usize];
        if crc32c::crc32c(stream) != entry.stream_crc {
            return Err(Error::Checksum(format!("stream of tile {tile_idx}")));
        }
        let (z0, y0, depth, height) = self.layout[tile_idx];
        let (h, w) = (self.header.height as usize, self.header.width as usize);
        let geom = TileGeom { z0, y0, depth, height, width: w };
        let max_value = i64::from(self.header.max_mapped);
        let (lo, hi) = value_range(self.header.bits, self.header.signed);
        let all_in_range = self.all_in_range(lo, hi);
        let offset = self.mapping.offset;
        let table = self.mapping.table.as_deref();
        let mut crc = 0u32;
        let mut crc_buf = [0u8; 8192];
        let mut in_range = true;
        tile::decode_rows_with(stream, geom, &self.models, max_value, |z, y, row| {
            let start = (z * h + y0 + y) * w;
            unmap_row_and_crc(
                row,
                &mut slab_dst[start..start + w],
                offset,
                table,
                all_in_range,
                lo,
                hi,
                &mut in_range,
                &mut crc,
                &mut crc_buf,
            );
        })?;
        if crc != entry.samples_crc {
            return Err(Error::Checksum(format!("samples of tile {tile_idx}")));
        }
        if !in_range {
            return Err(Error::Corrupt("decoded values outside the declared format"));
        }
        Ok(())
    }

    /// Decodes the tiles of slabs `slabs` directly into a 16-bit `Vec<S>` with
    /// zero intermediate full-volume allocations or extra unmap/validation passes.
    fn decode_slabs_typed<S: Sample>(
        &self,
        slabs: std::ops::Range<usize>,
        threads: Option<usize>,
    ) -> Result<(usize, Vec<S>), Error> {
        let (h, w) = (self.header.height as usize, self.header.width as usize);
        let stripes = self.header.stripes();
        let slab = usize::from(self.header.slab);
        let stripe = usize::from(self.header.stripe);
        let first = slabs.start * stripes;
        let z_first = slabs.start * slab;
        let z_end = (slabs.end * slab).min(self.header.depth as usize);
        let total_slices = z_end - z_first;
        let n = total_slices.checked_mul(h).and_then(|v| v.checked_mul(w)).ok_or(Error::TooLarge(usize::MAX))?;
        let mut samples = Vec::new();
        samples.try_reserve_exact(n).map_err(|_| Error::TooLarge(n))?;
        samples.resize(n, S::default());
        if stripes == 1 {
            try_for_each_chunk(&mut samples, slab * h * w, threads, |k, dst| {
                self.decode_tile_contiguous(first + k, dst)
            })?;
        } else if total_slices == 1 {
            try_for_each_chunk(&mut samples, stripe * w, threads, |k, dst| {
                self.decode_tile_contiguous(first + k, dst)
            })?;
        } else if slabs.len() > 1 {
            try_for_each_chunk(&mut samples, slab * h * w, threads, |s, slab_dst| {
                for st in 0..stripes {
                    self.decode_tile_strided(first + s * stripes + st, slab_dst)?;
                }
                Ok(())
            })?;
        } else {
            let decoded = map_tiles(stripes, threads, |st| -> Result<Vec<S>, Error> {
                let tile_idx = first + st;
                let (_, _, depth, height) = self.layout[tile_idx];
                let mut buf = Vec::new();
                let len = depth * height * w;
                buf.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
                buf.resize(len, S::default());
                self.decode_tile_contiguous(tile_idx, &mut buf)?;
                Ok(buf)
            });
            for (st, tile) in decoded.into_iter().enumerate() {
                let tile = tile?;
                let (_, y0, _, height) = self.layout[first + st];
                for (j, row) in tile.chunks_exact(w).enumerate() {
                    let (z, y) = (j / height, y0 + j % height);
                    let start = (z * h + y) * w;
                    samples[start..start + w].copy_from_slice(row);
                }
            }
        }
        Ok((z_first, samples))
    }

    fn decode_slabs(&self, slabs: std::ops::Range<usize>, threads: Option<usize>) -> Result<(usize, Storage), Error> {
        if self.header.signed {
            let (z, s) = self.decode_slabs_typed::<i16>(slabs, threads)?;
            Ok((z, Storage::Signed(s)))
        } else {
            let (z, s) = self.decode_slabs_typed::<u16>(slabs, threads)?;
            Ok((z, Storage::Unsigned(s)))
        }
    }

    fn volume(&self, depth: usize, storage: Storage) -> Volume {
        let h = &self.header;
        Volume::new_verified(depth, h.height as usize, h.width as usize, h.bits, storage)
    }
}

/// Decompresses a volume.
///
/// # Errors
///
/// [`Error::UnknownModel`] if the registry lacks a model, [`Error::Checksum`]
/// if a checksum fails, and the errors of [`Header::parse`].
pub fn decode(bytes: &[u8], options: &DecodeOptions<'_>) -> Result<Volume, Error> {
    let p = prepare(bytes, options)?;
    let (_, storage) = p.decode_slabs(0..p.header.slabs(), options.threads)?;
    let volume = p.volume(p.header.depth as usize, storage);
    if options.verify_sha256 && volume.sha256() != p.header.sha256 {
        return Err(Error::Checksum("volume SHA-256".into()));
    }
    Ok(volume)
}

/// Decompresses slices `slices` of a volume, decoding only the tiles that
/// contain them. Tile checksums are verified; the SHA-256 of the whole volume
/// cannot be.
///
/// # Errors
///
/// [`Error::InvalidVolume`] for an empty or out-of-range slice range, and the
/// errors of [`decode`].
pub fn decode_slices(
    bytes: &[u8],
    options: &DecodeOptions<'_>,
    slices: std::ops::Range<usize>,
) -> Result<Volume, Error> {
    let p = prepare(bytes, options)?;
    if slices.start >= slices.end || slices.end > p.header.depth as usize {
        return Err(Error::InvalidVolume(format!("slices {slices:?} outside 0..{}", p.header.depth)));
    }
    let slab = usize::from(p.header.slab);
    let (z_first, mut storage) = p.decode_slabs(slices.start / slab..slices.end.div_ceil(slab), options.threads)?;
    let plane = p.header.height as usize * p.header.width as usize;
    let lo = (slices.start - z_first) * plane;
    let hi = (slices.end - z_first) * plane;
    match &mut storage {
        Storage::Unsigned(s) => {
            if lo > 0 {
                s.copy_within(lo..hi, 0);
            }
            s.truncate(hi - lo);
            s.shrink_to_fit();
        }
        Storage::Signed(s) => {
            if lo > 0 {
                s.copy_within(lo..hi, 0);
            }
            s.truncate(hi - lo);
            s.shrink_to_fit();
        }
    }
    Ok(p.volume(slices.len(), storage))
}

impl ModelSet {
    /// The default built-in models ([`Profile::Balanced`], TZ1 `48×48` in
    /// `models/`): trained on public CT, MR, PET and radiography collections
    /// disjoint from the evaluation data (see `models/README.md`).
    #[must_use]
    pub fn builtin() -> Self {
        Self::for_profile(Profile::Balanced)
    }

    /// The built-in model pair for `profile` (`fast`, `balanced` or `max`).
    #[must_use]
    pub fn for_profile(profile: Profile) -> Self {
        static FAST: std::sync::OnceLock<ModelSet> = std::sync::OnceLock::new();
        static BALANCED: std::sync::OnceLock<ModelSet> = std::sync::OnceLock::new();
        static MAX: std::sync::OnceLock<ModelSet> = std::sync::OnceLock::new();
        match profile {
            Profile::Fast => FAST.get_or_init(|| Self {
                two_d: Model::from_bytes(include_bytes!("../models/tz1-fast-2d.tzm"))
                    .expect("the built-in fast 2-D model is valid"),
                three_d: Model::from_bytes(include_bytes!("../models/tz1-fast-3d.tzm"))
                    .expect("the built-in fast 3-D model is valid"),
            }),
            Profile::Balanced => BALANCED.get_or_init(|| Self {
                two_d: Model::from_bytes(include_bytes!("../models/tz1-2d.tzm"))
                    .expect("the built-in 2-D model is valid"),
                three_d: Model::from_bytes(include_bytes!("../models/tz1-3d.tzm"))
                    .expect("the built-in 3-D model is valid"),
            }),
            Profile::Max => MAX.get_or_init(|| Self {
                two_d: Model::from_bytes(include_bytes!("../models/tz1-max-2d.tzm"))
                    .expect("the built-in max 2-D model is valid"),
                three_d: Model::from_bytes(include_bytes!("../models/tz1-max-3d.tzm"))
                    .expect("the built-in max 3-D model is valid"),
            }),
        }
        .clone()
    }

    /// A registry holding every built-in model across all [`Profile`]s so a
    /// decoder handles `fast`, `balanced` and `max` containers transparently.
    #[must_use]
    pub fn builtin_registry() -> Vec<Model> {
        let mut out = Vec::with_capacity(Profile::ALL.len() * 2);
        for p in Profile::ALL {
            let set = Self::for_profile(p);
            out.push(set.two_d);
            out.push(set.three_d);
        }
        out
    }

    /// Models whose networks output zeros: every sample is predicted by the
    /// reference predictor with the local activity as scale. Useful for
    /// tests and as a baseline; real data should use trained models.
    #[must_use]
    pub fn untrained() -> Self {
        let make = |kind: ModelKind, name: &str| {
            let layers = vec![
                tomoz_nn::Layer {
                    inputs: kind.inputs(),
                    outputs: 16,
                    weights: vec![0; kind.inputs() * 16],
                    bias: vec![0; 16],
                    shift: 0,
                    activation: tomoz_nn::Activation::ClippedRelu,
                },
                tomoz_nn::Layer {
                    inputs: 16,
                    outputs: OUTPUTS,
                    weights: vec![0; 16 * OUTPUTS],
                    bias: vec![0; OUTPUTS],
                    shift: 0,
                    activation: tomoz_nn::Activation::Linear,
                },
            ];
            let net = tomoz_nn::Network::new(layers).expect("valid untrained network");
            Model::new(kind, name, 12, &net, &Priors::default()).expect("valid untrained model")
        };
        Self { two_d: make(ModelKind::TwoD, "untrained-2d"), three_d: make(ModelKind::ThreeD, "untrained-3d") }
    }
}
