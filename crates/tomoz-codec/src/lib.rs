//! Learned, deterministic lossless compression of medical image volumes.
//!
//! Tomoz supports three container versions under the same `.tmz` magic:
//!
//! * **`TMZ3` (version 3, default of `fast`, `balanced` and `max` since 0.6):**
//!   networks that also see how wrong the predictions around a sample were, and
//!   that the encoder adapts to every tile.
//! * **`TMZ2` (version 2, always written by `turbo`, the others with
//!   [`FormatVersion::V2`]):** 4-strip column-parallel prediction with 4-way
//!   interleaved static-histogram rANS and 64-bit raw bypass buffers. Like
//!   `TMZ3`, it supports lossless 3-channel RGB via reversible `YCoCg-R`
//!   lifting.
//! * **`TMZ1` (version 1, legacy opt-in via [`FormatVersion::V1`]):** codes
//!   grayscale volumes with a small integer neural network (`fast`, `balanced`
//!   or `max`) and an adaptive byte-oriented range coder. Containers are
//!   bit-identical to Tomoz 0.1–0.4 and always decode transparently.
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

mod color;
mod container;
mod context;
mod math;
mod model;
mod plane;
mod residual;
mod source;
mod stream;
mod tile;
mod tile_v2;
mod v3;
mod volume;

pub use color::ColorTransform;
pub use container::{DEFAULT_MAX_SAMPLES, FormatVersion, Header, TRUSTED_MAX_SAMPLES};
pub use model::{
    Directions, FLAT_CONTEXTS, Family, INPUTS_2D, INPUTS_3D, Model, ModelId, ModelKind, ModelRegistry, ModelSet,
    OUTPUTS, Priors, Profile, SIGN_CONTEXTS, TOKEN_CONTEXTS, TOKENS,
};
pub use stream::{ReadBytes, ReadVolume, Shared, VolumeInfo, WriteVolume, decode_into, encode_from, load, read_header};
pub use tile_v2::Predictor;
pub use volume::{MAX_BITS, Volume, value_range};

use container::{PlaneHeader, TileEntry};
use plane::Plane;
use source::{EncodedTile, InMemory};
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
    /// Reading or writing a file failed ([`encode_from`], [`decode_into`]).
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

/// Encoder settings. None of them affects the decoded samples; the tiling
/// trades compression for parallelism and random access.
#[derive(Clone, Debug)]
pub struct EncodeOptions {
    /// Models to code with (ignored when `predictor == Predictor::Turbo`).
    pub models: ModelSet,
    /// Slices per tile.
    pub slab: u16,
    /// Rows per tile.
    pub stripe: u16,
    /// Allow histogram packing of sparse value sets.
    pub packing: bool,
    /// Worker threads (`None`: one per core; `Some(1)`: the calling thread).
    pub threads: Option<usize>,
    /// Container version. [`Predictor::Turbo`] always writes `V2`, and so do
    /// RGB volumes if this is `V1`. If the built-in models of a profile do
    /// not code this version, those of the same profile that do are used.
    pub version: FormatVersion,
    /// Predictor family (`Neural` or `Turbo`).
    pub predictor: Predictor,
}

impl EncodeOptions {
    /// Default tiling (32 slices × 512 rows) with the given models, in the
    /// newest container version they code.
    #[must_use]
    pub fn with_models(models: ModelSet) -> Self {
        let version = if models.family() == Some(Family::Tz1) { FormatVersion::V2 } else { FormatVersion::V3 };
        Self { models, slab: 32, stripe: 512, packing: true, threads: None, version, predictor: Predictor::Neural }
    }

    /// Default tiling (32 slices × 512 rows) with a built-in predictor [`Profile`].
    ///
    /// `Fast`, `Balanced` and `Max` write `TMZ3` and `Turbo` `TMZ2`; set
    /// `version` to write older containers.
    #[must_use]
    pub fn with_profile(profile: Profile) -> Self {
        let options = Self::with_models(ModelSet::for_profile(profile));
        if profile.is_turbo() {
            Self { version: FormatVersion::V2, predictor: Predictor::Turbo, ..options }
        } else {
            options
        }
    }

    /// The version of the container of a volume with `channels` channels and
    /// the models that code it (none for [`Predictor::Turbo`]).
    fn coding(&self, channels: u8) -> Result<(FormatVersion, Option<ModelSet>), Error> {
        if self.predictor == Predictor::Turbo {
            return Ok((FormatVersion::V2, None));
        }
        let version = if channels == 1 { self.version } else { self.version.max(FormatVersion::V2) };
        if self.models.family() == Some(version.family()) {
            return Ok((version, Some(self.models.clone())));
        }
        // Built-in models of another generation?
        let other = if version == FormatVersion::V3 { FormatVersion::V2 } else { FormatVersion::V3 };
        let same = |p: &Profile| self.models.ids() == ModelSet::for_version(*p, other).ids();
        let profile = Profile::ALL.into_iter().find(same);
        let models = profile.map(|p| ModelSet::for_version(p, version));
        let models = models.ok_or_else(|| Error::Model(format!("the models do not code TMZ{}", version.as_u16())))?;
        Ok((version, Some(models)))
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
        Some(0) | None => (0..n).into_par_iter().map(f).collect(),
        Some(t) => match thread_pool(t) {
            Some(pool) => pool.install(|| (0..n).into_par_iter().map(&f).collect()),
            None => (0..n).map(f).collect(),
        },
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
        Some(0) | None => slice.par_chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c)),
        Some(t) => match thread_pool(t) {
            Some(pool) => pool.install(|| slice.par_chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c))),
            None => slice.chunks_mut(chunk_len).enumerate().try_for_each(|(i, c)| f(i, c)),
        },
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

type EncodedTilesAndSha = (Vec<EncodedTile>, [u8; 32]);

#[cfg(feature = "parallel")]
fn run_encode_and_sha<F>(
    n: usize,
    threads: Option<usize>,
    encode_one: F,
    volume: &Volume,
) -> Result<EncodedTilesAndSha, Error>
where
    F: Fn(usize) -> Result<EncodedTile, Error> + Sync + Send,
{
    use rayon::prelude::*;
    match threads {
        Some(1) => Ok(((0..n).map(&encode_one).collect::<Result<Vec<_>, _>>()?, volume.sha256())),
        Some(0) | None => {
            let (s, digest) = rayon::join(
                || (0..n).into_par_iter().map(&encode_one).collect::<Result<Vec<_>, _>>(),
                || volume.sha256(),
            );
            Ok((s?, digest))
        }
        Some(t) => match thread_pool(t) {
            Some(pool) => {
                let (s, digest) = pool.install(|| {
                    rayon::join(
                        || (0..n).into_par_iter().map(&encode_one).collect::<Result<Vec<_>, _>>(),
                        || volume.sha256(),
                    )
                });
                Ok((s?, digest))
            }
            None => Ok(((0..n).map(&encode_one).collect::<Result<Vec<_>, _>>()?, volume.sha256())),
        },
    }
}

#[cfg(not(feature = "parallel"))]
fn run_encode_and_sha<F>(
    n: usize,
    _threads: Option<usize>,
    encode_one: F,
    volume: &Volume,
) -> Result<EncodedTilesAndSha, Error>
where
    F: Fn(usize) -> Result<EncodedTile, Error>,
{
    Ok(((0..n).map(&encode_one).collect::<Result<Vec<_>, _>>()?, volume.sha256()))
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
    let info = VolumeInfo {
        depth: volume.depth(),
        height: volume.height(),
        width: volume.width(),
        channels: volume.channels() as u8,
        bits: volume.bits(),
        signed: volume.signed(),
    };
    check_encoding(&info, metadata, options)?;
    let (h, w) = (info.height, info.width);
    let layout = tiles(info.depth, h, usize::from(options.slab), usize::from(options.stripe));
    let color;
    let (color_transform, storages) = if volume.is_rgb() {
        let rgb = volume.as_u16().ok_or_else(|| Error::InvalidVolume("RGB volumes must be unsigned".into()))?;
        color = color_planes(rgb, info.bits)?;
        (color.0, &color.1[..])
    } else {
        (ColorTransform::None, std::slice::from_ref(volume.storage()))
    };
    let (version, models) = options.coding(info.channels)?;
    let plane = |s: &Storage| -> Result<Plane, Error> {
        Plane::new(Mapping::analyze_storage(s, options.packing), version, models.as_ref(), true)
    };
    let planes = storages.iter().map(plane).collect::<Result<Vec<_>, _>>()?;
    let encode_one = |i: usize| -> Result<EncodedTile, Error> {
        let (z0, y0, depth, height) = layout[i / planes.len()];
        let geom = TileGeom { z0, y0, depth, height, width: w };
        let ch = i % planes.len();
        match &storages[ch] {
            Storage::Unsigned(s) => planes[ch].encode_in_memory(s, h, geom),
            Storage::Signed(s) => planes[ch].encode_in_memory(s, h, geom),
        }
    };
    let (streams, sha256) = run_encode_and_sha(layout.len() * planes.len(), options.threads, encode_one, volume)?;
    let header = header_for(&info, options, version, models.as_ref(), &planes, metadata);
    assemble(Header { color_transform, sha256, ..header }, streams)
}

/// The planes an RGB volume is coded as.
fn color_planes(rgb: &[u16], bits: u8) -> Result<(ColorTransform, [Storage; 3]), Error> {
    if bits <= 15 {
        let (y, co, cg) = color::rgb_to_ycocgr_planes(rgb)?;
        Ok((ColorTransform::YCoCgR, [Storage::Unsigned(y), Storage::Signed(co), Storage::Signed(cg)]))
    } else {
        Ok((ColorTransform::None, color::rgb_to_direct_planes(rgb)?.map(Storage::Unsigned)))
    }
}

/// Checks what does not depend on the samples.
fn check_encoding(info: &VolumeInfo, metadata: &[u8], options: &EncodeOptions) -> Result<(), Error> {
    if metadata.len() > 1 << 24 {
        return Err(Error::InvalidVolume("metadata larger than 16 MiB".into()));
    }
    if options.slab == 0 || options.stripe == 0 {
        return Err(Error::InvalidVolume("tile dimensions must be positive".into()));
    }
    if [info.depth, info.height, info.width].into_iter().any(|n| u32::try_from(n).is_err()) {
        return Err(Error::InvalidVolume("dimension exceeds 2^32 - 1".into()));
    }
    Ok(())
}

/// Header of a container, still without SHA-256, color transform and tiles.
fn header_for(
    info: &VolumeInfo,
    options: &EncodeOptions,
    version: FormatVersion,
    models: Option<&ModelSet>,
    planes: &[Plane],
    metadata: &[u8],
) -> Header {
    let [model_2d, model_3d] = models.map_or([ModelId([0; 16]); 2], ModelSet::ids);
    let plane = |p: &Plane| PlaneHeader {
        offset: p.mapping.offset,
        max_mapped: p.mapping.max_mapped,
        packing: p.mapping.encode_table(),
    };
    let first = plane(&planes[0]);
    Header {
        version: version.as_u16(),
        depth: info.depth as u32,
        height: info.height as u32,
        width: info.width as u32,
        channels: info.channels,
        predictor: options.predictor,
        color_transform: ColorTransform::None,
        enhanced_v2: version == FormatVersion::V2,
        bits: info.bits,
        signed: info.signed,
        offset: first.offset,
        max_mapped: first.max_mapped,
        slab: options.slab,
        stripe: options.stripe,
        model_2d,
        model_3d,
        sha256: [0; 32],
        packing: first.packing,
        extra_planes: planes[1..].iter().map(plane).collect(),
        metadata: metadata.to_vec(),
        tiles: Vec::new(),
        header_len: 0,
    }
}

/// The container of `header` and `tiles`, whose streams are freed as they
/// are appended.
fn assemble(mut header: Header, tiles: Vec<EncodedTile>) -> Result<Vec<u8>, Error> {
    let mut offset = 0u64;
    for tile in &tiles {
        let entry = TileEntry::new(offset, tile)?;
        offset += u64::from(entry.length);
        header.tiles.push(entry);
    }
    let mut out = header.write();
    out.reserve_exact(offset as usize);
    for tile in tiles {
        out.extend_from_slice(&tile.stream);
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

/// How every sample of a volume, coded as a single `TMZ3` tile with the
/// networks of `models` moved to `points`, is coded and predicted:
/// `[how, mean16, log_scale8]`, where `how` is 0 for samples that the flat
/// flag codes (without a prediction), 1 for those the zero flag codes and 2
/// for the others. For tests against the reference implementation.
///
/// # Errors
///
/// [`Error::Model`] and [`Error::Corrupt`] if the models or the points are not
/// valid.
#[doc(hidden)]
pub fn trace_tmz3(volume: &Volume, models: &ModelSet, points: [&[i8]; 2]) -> Result<Vec<[i32; 3]>, Error> {
    let mapping = Mapping::analyze_storage(volume.storage(), false);
    let values = v3::Values { offset: mapping.offset, rank: None, max: mapping.max_mapped };
    let evaluators = v3::Evaluators::new(models)?;
    let (depth, height, width) = (volume.depth(), volume.height(), volume.width());
    let geom = TileGeom { z0: 0, y0: 0, depth, height, width };
    match volume.storage() {
        Storage::Unsigned(s) => v3::trace(&mut InMemory::new(s, height, geom), geom, values, &evaluators, points),
        Storage::Signed(s) => v3::trace(&mut InMemory::new(s, height, geom), geom, values, &evaluators, points),
    }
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
struct Prepared {
    header: Header,
    planes: Vec<Plane>,
    layout: Vec<(usize, usize, usize, usize)>,
}

/// Parses the header of `bytes` and returns the tile data after it.
fn prepare<'a>(bytes: &'a [u8], options: &DecodeOptions<'_>) -> Result<(Prepared, &'a [u8]), Error> {
    let p = prepare_header(Header::parse(bytes, options.max_samples)?, options)?;
    let data = &bytes[p.header.header_len..];
    if (data.len() as u64) < p.header.data_len() {
        return Err(Error::Truncated);
    }
    Ok((p, data))
}

fn prepare_header(header: Header, options: &DecodeOptions<'_>) -> Result<Prepared, Error> {
    let version = match header.version {
        1 => FormatVersion::V1,
        2 => FormatVersion::V2,
        _ => FormatVersion::V3,
    };
    let model = |id: &ModelId| options.registry.get(id).ok_or(Error::UnknownModel(*id));
    let models = match header.predictor {
        Predictor::Turbo => None,
        Predictor::Neural => Some(ModelSet { two_d: model(&header.model_2d)?, three_d: model(&header.model_3d)? }),
    };
    let plane = |offset: i32, max_mapped: i32, packing: &[u8]| {
        let mapping = if packing.is_empty() {
            Mapping { offset, max_mapped, table: None }
        } else {
            Mapping::decode_table(packing, offset, max_mapped)?
        };
        Plane::new(mapping, version, models.as_ref(), header.enhanced_v2)
    };
    let mut planes = Vec::with_capacity(usize::from(header.channels));
    planes.push(plane(header.offset, header.max_mapped, &header.packing)?);
    for p in &header.extra_planes {
        planes.push(plane(p.offset, p.max_mapped, &p.packing)?);
    }
    let layout =
        tiles(header.depth as usize, header.height as usize, usize::from(header.slab), usize::from(header.stripe));
    Ok(Prepared { header, planes, layout })
}

impl Prepared {
    fn plane_range(&self, ch: usize) -> (i32, i32) {
        if ch == 0 {
            value_range(self.header.bits, self.header.signed)
        } else if self.header.color_transform == ColorTransform::YCoCgR {
            let hi = (1i32 << u32::from(self.header.bits)) - 1;
            (-hi, hi)
        } else {
            value_range(self.header.bits, false)
        }
    }

    fn all_in_range(&self, ch: usize, lo: i32, hi: i32) -> bool {
        let m = &self.planes[ch].mapping;
        let off = i64::from(m.offset);
        let (lo, hi) = (i64::from(lo), i64::from(hi));
        match &m.table {
            None => off >= lo && off + i64::from(m.max_mapped) <= hi,
            Some(t) => {
                t.first().is_none_or(|&f| off + i64::from(f) >= lo)
                    && t.last().is_none_or(|&l| off + i64::from(l) <= hi)
            }
        }
    }

    /// Decodes tile `tile_idx`, plane `ch` of the tile geometry `geom_idx`,
    /// from its bytes: unmaps the samples, checks their range and their
    /// checksum row by row while they are in the L1 cache.
    ///
    /// Row `y` of slice `z` of the tile goes to `dst[row_start(z, y)..]`;
    /// `slice_done` is called with `dst` after the last row of every slice.
    fn decode_tile<S: Sample>(
        &self,
        (geom_idx, ch, tile_idx): (usize, usize, usize),
        stream: &[u8],
        dst: &mut [S],
        row_start: impl Fn(usize, usize) -> usize,
        mut slice_done: impl FnMut(usize, &[S]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let entry = self.header.tiles[tile_idx];
        if crc32c::crc32c(stream) != entry.stream_crc {
            return Err(Error::Checksum(format!("stream of tile {tile_idx}")));
        }
        let (z0, y0, depth, height) = self.layout[geom_idx];
        let w = self.header.width as usize;
        let geom = TileGeom { z0, y0, depth, height, width: w };
        let mapping = &self.planes[ch].mapping;
        let (lo, hi) = self.plane_range(ch);
        let all_in_range = self.all_in_range(ch, lo, hi);
        let offset = mapping.offset;
        let table = mapping.table.as_deref();
        let mut crc = 0u32;
        let mut crc_buf = [0u8; 8192];
        let mut in_range = true;
        let mut slices = Ok(());
        self.planes[ch].decode(stream, geom, |z, y, row| {
            let start = row_start(z, y);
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
            if y + 1 == height && slices.is_ok() {
                slices = slice_done(z, dst);
            }
        })?;
        slices?;
        if crc != entry.samples_crc {
            return Err(Error::Checksum(format!("samples of tile {tile_idx}")));
        }
        if !in_range {
            return Err(Error::Corrupt("decoded values outside the declared format"));
        }
        Ok(())
    }

    /// Decodes a tile into `dst`, its samples and nothing else.
    fn decode_tile_contiguous<S: Sample>(
        &self,
        data: &[u8],
        at: (usize, usize, usize),
        dst: &mut [S],
    ) -> Result<(), Error> {
        let (height, w) = (self.layout[at.0].3, self.header.width as usize);
        self.decode_tile(at, self.stream(data, at.2), dst, |z, y| (z * height + y) * w, |_, _| Ok(()))
    }

    /// Bytes of tile `tile_idx`, where `data` follows the header.
    fn stream<'a>(&self, data: &'a [u8], tile_idx: usize) -> &'a [u8] {
        let entry = self.header.tiles[tile_idx];
        &data[entry.offset as usize..(entry.offset + u64::from(entry.length)) as usize]
    }

    /// Decodes the tiles of slabs `slabs` for grayscale (`channels == 1`)
    /// directly into a 16-bit `Vec<S>` with zero intermediate allocations.
    fn decode_slabs_typed<S: Sample>(
        &self,
        data: &[u8],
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
                self.decode_tile_contiguous(data, (first + k, 0, first + k), dst)
            })?;
        } else if total_slices == 1 {
            try_for_each_chunk(&mut samples, stripe * w, threads, |k, dst| {
                self.decode_tile_contiguous(data, (first + k, 0, first + k), dst)
            })?;
        } else if slabs.len() > 1 {
            try_for_each_chunk(&mut samples, slab * h * w, threads, |s, slab_dst| {
                for st in 0..stripes {
                    let idx = first + s * stripes + st;
                    let y0 = self.layout[idx].1;
                    let row_start = |z: usize, y: usize| (z * h + y0 + y) * w;
                    self.decode_tile((idx, 0, idx), self.stream(data, idx), slab_dst, row_start, |_, _| Ok(()))?;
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
                self.decode_tile_contiguous(data, (tile_idx, 0, tile_idx), &mut buf)?;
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

    /// Decodes RGB slabs `slabs` across all 3 planes in parallel and applies
    /// the inverse color transform to produce interleaved `Vec<u16>`.
    fn decode_slabs_rgb(
        &self,
        data: &[u8],
        slabs: std::ops::Range<usize>,
        threads: Option<usize>,
    ) -> Result<(usize, Vec<u16>), Error> {
        let (h, w) = (self.header.height as usize, self.header.width as usize);
        let stripes = self.header.stripes();
        let slab = usize::from(self.header.slab);
        let first_geom = slabs.start * stripes;
        let geom_count = slabs.len() * stripes;
        let z_first = slabs.start * slab;
        let z_end = (slabs.end * slab).min(self.header.depth as usize);
        let total_slices = z_end - z_first;
        let plane_len =
            total_slices.checked_mul(h).and_then(|v| v.checked_mul(w)).ok_or(Error::TooLarge(usize::MAX))?;

        let ycocgr = self.header.color_transform == ColorTransform::YCoCgR;
        let total_jobs = geom_count * 3;
        enum DecodedTile {
            U16(Vec<u16>),
            I16(Vec<i16>),
        }
        let decoded = map_tiles(total_jobs, threads, |job| -> Result<DecodedTile, Error> {
            let geom_idx = first_geom + job / 3;
            let ch = job % 3;
            let tile_idx = geom_idx * 3 + ch;
            let (_, _, depth, height) = self.layout[geom_idx];
            let len = depth * height * w;
            if ycocgr && ch > 0 {
                let mut buf = Vec::new();
                buf.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
                buf.resize(len, 0i16);
                self.decode_tile_contiguous(data, (geom_idx, ch, tile_idx), &mut buf)?;
                Ok(DecodedTile::I16(buf))
            } else {
                let mut buf = Vec::new();
                buf.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
                buf.resize(len, 0u16);
                self.decode_tile_contiguous(data, (geom_idx, ch, tile_idx), &mut buf)?;
                Ok(DecodedTile::U16(buf))
            }
        });

        if ycocgr {
            let mut y_plane = Vec::new();
            let mut co_plane = Vec::new();
            let mut cg_plane = Vec::new();
            y_plane.try_reserve_exact(plane_len).map_err(|_| Error::TooLarge(plane_len))?;
            co_plane.try_reserve_exact(plane_len).map_err(|_| Error::TooLarge(plane_len))?;
            cg_plane.try_reserve_exact(plane_len).map_err(|_| Error::TooLarge(plane_len))?;
            y_plane.resize(plane_len, 0u16);
            co_plane.resize(plane_len, 0i16);
            cg_plane.resize(plane_len, 0i16);
            for (job, res) in decoded.into_iter().enumerate() {
                let geom_idx = first_geom + job / 3;
                let ch = job % 3;
                let (z0, y0, _, height) = self.layout[geom_idx];
                let z_rel = z0 - z_first;
                match (ch, res?) {
                    (0, DecodedTile::U16(tile)) => {
                        for (j, row) in tile.chunks_exact(w).enumerate() {
                            let (z, y) = (z_rel + j / height, y0 + j % height);
                            let start = (z * h + y) * w;
                            y_plane[start..start + w].copy_from_slice(row);
                        }
                    }
                    (1, DecodedTile::I16(tile)) => {
                        for (j, row) in tile.chunks_exact(w).enumerate() {
                            let (z, y) = (z_rel + j / height, y0 + j % height);
                            let start = (z * h + y) * w;
                            co_plane[start..start + w].copy_from_slice(row);
                        }
                    }
                    (2, DecodedTile::I16(tile)) => {
                        for (j, row) in tile.chunks_exact(w).enumerate() {
                            let (z, y) = (z_rel + j / height, y0 + j % height);
                            let start = (z * h + y) * w;
                            cg_plane[start..start + w].copy_from_slice(row);
                        }
                    }
                    _ => unreachable!("channel type mismatch"),
                }
            }
            let rgb = color::ycocgr_planes_to_rgb(&y_plane, &co_plane, &cg_plane, self.header.bits)?;
            Ok((z_first, rgb))
        } else {
            let mut r_plane = Vec::new();
            let mut g_plane = Vec::new();
            let mut b_plane = Vec::new();
            r_plane.try_reserve_exact(plane_len).map_err(|_| Error::TooLarge(plane_len))?;
            g_plane.try_reserve_exact(plane_len).map_err(|_| Error::TooLarge(plane_len))?;
            b_plane.try_reserve_exact(plane_len).map_err(|_| Error::TooLarge(plane_len))?;
            r_plane.resize(plane_len, 0u16);
            g_plane.resize(plane_len, 0u16);
            b_plane.resize(plane_len, 0u16);
            for (job, res) in decoded.into_iter().enumerate() {
                let geom_idx = first_geom + job / 3;
                let ch = job % 3;
                let (z0, y0, _, height) = self.layout[geom_idx];
                let z_rel = z0 - z_first;
                let DecodedTile::U16(tile) = res? else { unreachable!("u16 direct plane") };
                let dst = match ch {
                    0 => &mut r_plane,
                    1 => &mut g_plane,
                    _ => &mut b_plane,
                };
                for (j, row) in tile.chunks_exact(w).enumerate() {
                    let (z, y) = (z_rel + j / height, y0 + j % height);
                    let start = (z * h + y) * w;
                    dst[start..start + w].copy_from_slice(row);
                }
            }
            let rgb = color::direct_planes_to_rgb(&r_plane, &g_plane, &b_plane)?;
            Ok((z_first, rgb))
        }
    }

    fn decode_slabs(
        &self,
        data: &[u8],
        slabs: std::ops::Range<usize>,
        threads: Option<usize>,
    ) -> Result<(usize, Storage), Error> {
        if self.header.channels == 3 {
            let (z, rgb) = self.decode_slabs_rgb(data, slabs, threads)?;
            return Ok((z, Storage::Unsigned(rgb)));
        }
        if self.header.signed {
            let (z, s) = self.decode_slabs_typed::<i16>(data, slabs, threads)?;
            Ok((z, Storage::Signed(s)))
        } else {
            let (z, s) = self.decode_slabs_typed::<u16>(data, slabs, threads)?;
            Ok((z, Storage::Unsigned(s)))
        }
    }

    fn volume(&self, depth: usize, storage: Storage) -> Volume {
        let h = &self.header;
        Volume::new_verified(depth, h.height as usize, h.width as usize, h.channels, h.bits, storage)
    }
}

/// Decompresses a volume.
///
/// # Errors
///
/// [`Error::UnknownModel`] if the registry lacks a model, [`Error::Checksum`]
/// if a checksum fails, and the errors of [`Header::parse`].
pub fn decode(bytes: &[u8], options: &DecodeOptions<'_>) -> Result<Volume, Error> {
    let (p, data) = prepare(bytes, options)?;
    let (_, storage) = p.decode_slabs(data, 0..p.header.slabs(), options.threads)?;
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
    let (p, data) = prepare(bytes, options)?;
    if slices.start >= slices.end || slices.end > p.header.depth as usize {
        return Err(Error::InvalidVolume(format!("slices {slices:?} outside 0..{}", p.header.depth)));
    }
    let slab = usize::from(p.header.slab);
    let (z_first, mut storage) =
        p.decode_slabs(data, slices.start / slab..slices.end.div_ceil(slab), options.threads)?;
    let plane = p.header.height as usize * p.header.width as usize * usize::from(p.header.channels);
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
    /// The default built-in models ([`Profile::Balanced`]): trained on public
    /// CT, MR, PET and radiography collections disjoint from the evaluation
    /// data (see `models/README.md`).
    #[must_use]
    pub fn builtin() -> Self {
        Self::for_profile(Profile::Balanced)
    }

    /// The built-in models of `profile` (`fast`, `balanced` or `max`) for the
    /// newest container version. For [`Profile::Turbo`], returns the default
    /// models (unused by `Turbo`).
    #[must_use]
    pub fn for_profile(profile: Profile) -> Self {
        Self::for_version(profile, FormatVersion::V3)
    }

    /// The built-in models of `profile` that code containers of `version`.
    #[must_use]
    pub fn for_version(profile: Profile, version: FormatVersion) -> Self {
        static MODELS: [std::sync::OnceLock<ModelSet>; 6] = [const { std::sync::OnceLock::new() }; 6];
        macro_rules! files {
            ($name:literal) => {
                [
                    &include_bytes!(concat!("../models/", $name, "-2d.tzm"))[..],
                    &include_bytes!(concat!("../models/", $name, "-3d.tzm"))[..],
                ]
            };
        }
        let (slot, files) = match (version.family(), profile) {
            (Family::Tz1, Profile::Fast) => (0, files!("tz1-fast")),
            (Family::Tz1, Profile::Turbo | Profile::Balanced) => (1, files!("tz1")),
            (Family::Tz1, Profile::Max) => (2, files!("tz1-max")),
            (Family::Tz2, Profile::Fast) => (3, files!("tz2-fast")),
            (Family::Tz2, Profile::Turbo | Profile::Balanced) => (4, files!("tz2")),
            (Family::Tz2, Profile::Max) => (5, files!("tz2-max")),
        };
        let load = |bytes: &[u8]| Model::from_bytes(bytes).expect("built-in models are valid");
        MODELS[slot].get_or_init(|| Self { two_d: load(files[0]), three_d: load(files[1]) }).clone()
    }

    /// Generation of both models, `None` if they differ.
    #[must_use]
    pub fn family(&self) -> Option<Family> {
        (self.two_d.family() == self.three_d.family()).then_some(self.two_d.family())
    }

    /// Identifiers of the 2-D and the 3-D model.
    fn ids(&self) -> [ModelId; 2] {
        [self.two_d.id(), self.three_d.id()]
    }

    /// A registry holding every built-in model, of all [`Profile`]s and
    /// container versions, so that a decoder handles all of them.
    #[must_use]
    pub fn builtin_registry() -> Vec<Model> {
        let versions = [FormatVersion::V2, FormatVersion::V3].into_iter();
        let sets = versions.flat_map(|v| Profile::ALL.map(|p| Self::for_version(p, v)));
        sets.flat_map(|set| [set.two_d, set.three_d]).collect()
    }

    /// Models whose networks output zeros: every sample is predicted by the
    /// reference predictor with the local activity as scale. Useful for
    /// tests and as a baseline; real data should use trained models.
    #[must_use]
    pub fn untrained() -> Self {
        let make = |kind: ModelKind, name: &str| {
            let layer = |inputs: usize, outputs: usize, activation: tomoz_nn::Activation| tomoz_nn::Layer {
                inputs,
                outputs,
                weights: vec![0; inputs * outputs],
                bias: vec![0; outputs],
                shift: 0,
                activation,
            };
            let layers = vec![
                layer(model::TZ2_INPUTS, 16, tomoz_nn::Activation::ClippedRelu),
                layer(16 + model::TZ2_INPUTS, model::TZ2_OUTPUTS, tomoz_nn::Activation::Linear),
            ];
            let net = tomoz_nn::Network::new(layers).expect("valid untrained network");
            Model::new_tz2(kind, name, [0; 8], &net, &Directions::default()).expect("valid untrained model")
        };
        Self { two_d: make(ModelKind::TwoD, "untrained-2d"), three_d: make(ModelKind::ThreeD, "untrained-3d") }
    }
}

#[cfg(test)]
mod legacy_v2_tests {
    use super::*;

    /// Encodes a `TMZ2` container as Tomoz 0.4 did (`enhanced_v2 = false`,
    /// header byte 23 bit 2 = 0), which has to stay decodable.
    fn encode_legacy_tmz2(volume: &Volume, options: &EncodeOptions) -> Vec<u8> {
        let info = VolumeInfo {
            depth: volume.depth(),
            height: volume.height(),
            width: volume.width(),
            channels: 1,
            bits: volume.bits(),
            signed: volume.signed(),
        };
        let (version, models) = options.coding(1).expect("models of TMZ2");
        assert_eq!(version, FormatVersion::V2);
        let mapping = Mapping::analyze_storage(volume.storage(), options.packing);
        let plane = Plane::new(mapping, version, models.as_ref(), false).expect("valid models");
        let layout = tiles(info.depth, info.height, usize::from(options.slab), usize::from(options.stripe));
        let tile = |&(z0, y0, depth, height): &(usize, usize, usize, usize)| {
            let geom = TileGeom { z0, y0, depth, height, width: info.width };
            match volume.storage() {
                Storage::Unsigned(s) => plane.encode_in_memory(s, info.height, geom),
                Storage::Signed(s) => plane.encode_in_memory(s, info.height, geom),
            }
        };
        let streams = layout.iter().map(tile).collect::<Result<Vec<_>, _>>().expect("legacy v2 encode");
        let header = header_for(&info, options, version, models.as_ref(), &[plane], &[]);
        assemble(Header { sha256: volume.sha256(), enhanced_v2: false, ..header }, streams).expect("small volume")
    }

    #[test]
    fn decodes_legacy_v04_tmz2_turbo_and_neural() {
        let samples: Vec<i32> = (0..5 * 24 * 40).map(|i| ((i * 53 + (i / 40) * 19) % 1000) - 500).collect();
        let vol = Volume::new(5, 24, 40, 12, true, samples).expect("valid volume");
        let registry = ModelSet::builtin_registry();
        for profile in [Profile::Turbo, Profile::Fast, Profile::Balanced] {
            let version = FormatVersion::V2;
            let opts = EncodeOptions { slab: 2, stripe: 16, version, ..EncodeOptions::with_profile(profile) };
            let legacy = encode_legacy_tmz2(&vol, &opts);
            let h = inspect(&legacy).expect("inspect legacy TMZ2");
            assert_eq!(h.version, 2);
            assert!(!h.enhanced_v2);
            assert_eq!(legacy[23] & container::MODE_ENHANCED_V2, 0);
            let dec = decode(&legacy, &DecodeOptions::with_registry(&registry)).expect("decode legacy TMZ2");
            assert_eq!(dec, vol, "legacy v0.4 TMZ2 roundtrip failed for {profile}");
            let sub =
                decode_slices(&legacy, &DecodeOptions::with_registry(&registry), 1..4).expect("decode_slices legacy");
            assert_eq!(sub, vol.slice_range(1..4).expect("slice_range"));
        }
    }
}
