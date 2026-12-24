//! Coding volumes that stay in a file.
//!
//! [`encode_from`] and [`decode_into`] produce exactly the bytes and samples
//! of [`encode_with_metadata`](crate::encode_with_metadata) and
//! [`decode`](crate::decode), but hold only a few slices per worker in memory
//! instead of the volume and its container: tiles are independent and every
//! tile is coded slice after slice.
//!
//! Samples are exchanged as 16-bit words; those of signed volumes are the
//! two's complement of their values.

use std::collections::BTreeMap;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use sha2::{Digest, Sha256};

use crate::container::{FIXED, FormatVersion, Header, TileEntry};
use crate::plane::Plane;
use crate::source::{EncodedTile, TileSource};
use crate::tile::TileGeom;
use crate::volume::{Sample, ValueSet, Volume};
use crate::{
    DecodeOptions, EncodeOptions, Error, Prepared, check_encoding, encode_with_metadata, header_for, prepare_header,
    tiles,
};

/// Samples read, analysed, hashed or written at once.
const CHUNK: usize = 1 << 16;

/// Shape and sample format of a volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeInfo {
    /// Number of slices.
    pub depth: usize,
    /// Rows per slice.
    pub height: usize,
    /// Columns per row.
    pub width: usize,
    /// Samples per voxel: 1 (grayscale) or 3 (interleaved RGB).
    pub channels: u8,
    /// Bits per sample.
    pub bits: u8,
    /// Whether samples are signed.
    pub signed: bool,
}

impl VolumeInfo {
    /// Number of samples, `None` if it overflows.
    #[must_use]
    pub fn samples(&self) -> Option<usize> {
        self.depth.checked_mul(self.height)?.checked_mul(self.width)?.checked_mul(usize::from(self.channels))
    }
}

impl From<&Header> for VolumeInfo {
    fn from(h: &Header) -> Self {
        Self {
            depth: h.depth as usize,
            height: h.height as usize,
            width: h.width as usize,
            channels: h.channels,
            bits: h.bits,
            signed: h.signed,
        }
    }
}

/// Random access to the samples of a volume, in raster order (slice, row,
/// column, channel). Several workers read at the same time.
pub trait ReadVolume: Sync {
    /// Shape and sample format.
    fn info(&self) -> VolumeInfo;

    /// Fills `out` with the samples from index `first` on.
    ///
    /// # Errors
    ///
    /// Any I/O error; it aborts the operation in progress.
    fn read_samples(&self, first: usize, out: &mut [u16]) -> io::Result<()>;
}

/// A volume being written. Samples are read back to verify the SHA-256.
pub trait WriteVolume: ReadVolume {
    /// Stores `samples` from index `first` on. Workers write disjoint ranges
    /// in no particular order.
    ///
    /// # Errors
    ///
    /// Any I/O error; it aborts the operation in progress.
    fn write_samples(&self, first: usize, samples: &[u16]) -> io::Result<()>;
}

/// Random access to the bytes of a container.
pub trait ReadBytes: Sync {
    /// Length in bytes.
    ///
    /// # Errors
    ///
    /// Any I/O error.
    fn len(&self) -> io::Result<u64>;

    /// Whether there are no bytes at all.
    ///
    /// # Errors
    ///
    /// Any I/O error.
    fn is_empty(&self) -> io::Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Fills `out` with the bytes from `offset` on.
    ///
    /// # Errors
    ///
    /// Any I/O error; [`io::ErrorKind::UnexpectedEof`] past the end.
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> io::Result<()>;
}

impl ReadBytes for [u8] {
    fn len(&self) -> io::Result<u64> {
        Ok(<[u8]>::len(self) as u64)
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let bytes = usize::try_from(offset)
            .ok()
            .and_then(|start| self.get(start..start.checked_add(out.len())?))
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        out.copy_from_slice(bytes);
        Ok(())
    }
}

/// A seekable file (or anything like it) shared by several workers.
#[derive(Debug)]
pub struct Shared<F>(Mutex<F>);

impl<F: Seek> Shared<F> {
    /// Wraps `file`.
    pub fn new(file: F) -> Self {
        Self(Mutex::new(file))
    }

    fn at(&self, offset: u64) -> io::Result<MutexGuard<'_, F>> {
        let mut file = lock(&self.0);
        file.seek(SeekFrom::Start(offset))?;
        Ok(file)
    }

    /// Writes `bytes` from `offset` on.
    ///
    /// # Errors
    ///
    /// Any I/O error.
    pub fn write_bytes(&self, offset: u64, bytes: &[u8]) -> io::Result<()>
    where
        F: Write,
    {
        self.at(offset)?.write_all(bytes)
    }

    /// The wrapped file.
    pub fn into_inner(self) -> F {
        self.0.into_inner().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<F: Read + Seek + Send> ReadBytes for Shared<F> {
    fn len(&self) -> io::Result<u64> {
        lock(&self.0).seek(SeekFrom::End(0))
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        self.at(offset)?.read_exact(out)
    }
}

/// Locks `m` even if another worker panicked while holding it: the panic
/// itself is propagated when the workers are joined.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn try_buffer<T: Clone + Default>(len: usize) -> Result<Vec<T>, Error> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| Error::TooLarge(len))?;
    buf.resize(len, T::default());
    Ok(buf)
}

/// Number of workers for `jobs` jobs.
fn workers(threads: Option<usize>, jobs: usize) -> usize {
    let wanted = match threads {
        Some(t) if t > 0 => t,
        _ => std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
    };
    if cfg!(feature = "parallel") { wanted.min(jobs).max(1) } else { 1 }
}

/// Runs `job` on `n` workers, the calling thread being one of them, and
/// returns the first error in worker order.
fn run<F: Fn() -> Result<(), Error> + Sync>(n: usize, job: F) -> Result<(), Error> {
    if n <= 1 {
        return job();
    }
    std::thread::scope(|scope| {
        let others: Vec<_> = (1..n).map(|_| scope.spawn(&job)).collect();
        let mut result = job();
        for w in others {
            match w.join() {
                Ok(r) => result = result.and(r),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        result
    })
}

/// Hands out the parts of a job in order and lets workers wait for parts that
/// others finish.
struct Progress<T> {
    claimed: AtomicUsize,
    state: Mutex<T>,
    changed: Condvar,
    failed: std::sync::atomic::AtomicBool,
}

impl<T> Progress<T> {
    fn new(state: T) -> Self {
        Self {
            claimed: AtomicUsize::new(0),
            state: Mutex::new(state),
            changed: Condvar::new(),
            failed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn claim(&self, jobs: usize) -> Option<usize> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let i = self.claimed.fetch_add(1, Ordering::Relaxed);
        (i < jobs).then_some(i)
    }

    /// Waits until `ready` holds. `None` if a worker failed in the meantime.
    fn wait(&self, ready: impl Fn(&T) -> bool) -> Option<MutexGuard<'_, T>> {
        let mut state = lock(&self.state);
        loop {
            if self.failed.load(Ordering::Relaxed) {
                return None;
            }
            if ready(&state) {
                return Some(state);
            }
            state = self.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Runs `f`; if it fails or panics every waiting worker gives up.
    fn guard<R>(&self, f: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
        struct Fail<'a, T>(&'a Progress<T>, bool);
        impl<T> Drop for Fail<'_, T> {
            fn drop(&mut self) {
                if self.1 {
                    // Under the lock, so that no worker checks the flag and
                    // starts waiting between the store and the wake-up.
                    let _state = lock(&self.0.state);
                    self.0.failed.store(true, Ordering::Relaxed);
                    self.0.changed.notify_all();
                }
            }
        }
        let mut fail = Fail(self, true);
        let result = f();
        fail.1 = result.is_err();
        result
    }
}

/// Reads a volume into memory.
///
/// # Errors
///
/// [`Error::Io`] and [`Error::InvalidVolume`].
pub fn load(volume: &dyn ReadVolume) -> Result<Volume, Error> {
    let i = volume.info();
    let n = i.samples().ok_or(Error::TooLarge(usize::MAX))?;
    let mut samples = try_buffer::<u16>(n)?;
    for (k, chunk) in samples.chunks_mut(CHUNK).enumerate() {
        volume.read_samples(k * CHUNK, chunk)?;
    }
    if i.signed {
        let samples = samples.into_iter().map(u16::cast_signed).collect();
        Volume::from_i16_vec(i.depth, i.height, i.width, i.bits, samples)
    } else if i.channels == 3 {
        Volume::from_u16_rgb(i.depth, i.height, i.width, i.bits, samples)
    } else {
        Volume::from_u16_vec(i.depth, i.height, i.width, i.bits, samples)
    }
}

/// The volume is read more than once: a container is only written if every
/// pass saw the same samples.
fn changed() -> Error {
    Error::InvalidVolume("the samples changed while they were being read".into())
}

/// A tile read from a volume one slice at a time.
struct FileTile<'a, S> {
    volume: &'a dyn ReadVolume,
    /// The values the volume had when it was analysed.
    values: &'a ValueSet,
    vol_height: usize,
    geom: TileGeom,
    words: Vec<u16>,
    samples: Vec<S>,
    /// Slice held in `samples`.
    current: Option<usize>,
}

impl<'a, S: Sample> FileTile<'a, S> {
    fn new(volume: &'a dyn ReadVolume, values: &'a ValueSet, geom: TileGeom) -> Result<Self, Error> {
        let len = geom.height * geom.width;
        let vol_height = volume.info().height;
        Ok(Self { volume, values, vol_height, geom, words: try_buffer(len)?, samples: try_buffer(len)?, current: None })
    }
}

impl<S: Sample> TileSource<S> for FileTile<'_, S> {
    fn slice(&mut self, z: usize) -> Result<&[S], Error> {
        if self.current != Some(z) {
            let g = self.geom;
            self.volume.read_samples(((g.z0 + z) * self.vol_height + g.y0) * g.width, &mut self.words)?;
            if !self.values.contains(&self.words) {
                return Err(changed());
            }
            for (dst, &w) in self.samples.iter_mut().zip(&self.words) {
                *dst = S::from_bits(w);
            }
            self.current = Some(z);
        }
        Ok(&self.samples)
    }

    fn read(&self, [z, y, x]: [usize; 3], out: &mut [S]) -> Result<(), Error> {
        let g = self.geom;
        let mut first = ((g.z0 + z) * self.vol_height + g.y0 + y) * g.width + x;
        let mut words = [0; 64];
        for out in out.chunks_mut(words.len()) {
            let words = &mut words[..out.len()];
            self.volume.read_samples(first, words)?;
            if !self.values.contains(words) {
                return Err(changed());
            }
            out.iter_mut().zip(&*words).for_each(|(v, &w)| *v = S::from_bits(w));
            first += out.len();
        }
        Ok(())
    }
}

/// Finds the values a volume uses, in parallel.
fn analyze<S: Sample>(volume: &dyn ReadVolume, n: usize, options: &EncodeOptions) -> Result<ValueSet, Error> {
    let chunks = n.div_ceil(CHUNK);
    let progress = Progress::new(ValueSet::new());
    run(workers(options.threads, chunks), || {
        progress.guard(|| {
            let mut words = try_buffer::<u16>(CHUNK.min(n))?;
            let mut values = ValueSet::new();
            while let Some(i) = progress.claim(chunks) {
                let first = i * CHUNK;
                let words = &mut words[..CHUNK.min(n - first)];
                volume.read_samples(first, words)?;
                values.add(words);
            }
            lock(&progress.state).merge(&values);
            Ok(())
        })
    })?;
    let values = progress.state.into_inner().unwrap_or_else(PoisonError::into_inner);
    let info = volume.info();
    let (lo, hi) = crate::value_range(info.bits, info.signed);
    if let Some((first, last)) = values.range::<S>()
        && (first < lo || last > hi)
    {
        let v = if first < lo { first } else { last };
        return Err(Error::InvalidVolume(format!("value {v} outside [{lo}, {hi}]")));
    }
    Ok(values)
}

/// Passes `range` of the samples of `volume` to `update` as 16-bit little
/// endian, using `words` as a buffer.
fn hash(
    volume: &dyn ReadVolume,
    range: Range<usize>,
    words: &mut [u16],
    mut update: impl FnMut(&[u8]),
) -> Result<(), Error> {
    let mut bytes = [0u8; 8192];
    for first in range.clone().step_by(words.len()) {
        let len = words.len().min(range.end - first);
        let words = &mut words[..len];
        volume.read_samples(first, words)?;
        for part in words.chunks(bytes.len() / 2) {
            for (dst, w) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(part) {
                *dst = w.to_le_bytes();
            }
            update(&bytes[..part.len() * 2]);
        }
    }
    Ok(())
}

/// Container under construction: tiles are written in order as soon as every
/// tile before them is.
struct Output<'a, W> {
    out: &'a mut W,
    entries: Vec<TileEntry>,
    offset: u64,
    waiting: BTreeMap<usize, EncodedTile>,
}

impl<W: Write> Output<'_, W> {
    fn push(&mut self, index: usize, tile: EncodedTile) -> Result<(), Error> {
        self.waiting.insert(index, tile);
        while let Some(tile) = self.waiting.remove(&self.entries.len()) {
            let entry = TileEntry::new(self.offset, &tile)?;
            self.out.write_all(&tile.stream)?;
            self.offset += u64::from(entry.length);
            self.entries.push(entry);
        }
        Ok(())
    }
}

/// Compresses `volume` into `out`, starting at its current position: the
/// same bytes as [`encode_with_metadata`], with only a few slices of the
/// volume per worker in memory.
///
/// The header is written last: until then its place holds zeros, so an
/// interrupted file is not mistaken for a container. RGB volumes and
/// [`FormatVersion::V1`] containers are coded in memory.
///
/// # Errors
///
/// As [`encode_with_metadata`], plus [`Error::Io`].
pub fn encode_from<W: Write + Seek + Send>(
    volume: &dyn ReadVolume,
    metadata: &[u8],
    options: &EncodeOptions,
    out: &mut W,
) -> Result<Header, Error> {
    let info = volume.info();
    if info.channels != 1 || options.coding(info.channels)?.0 == FormatVersion::V1 {
        let bytes = encode_with_metadata(&load(volume)?, metadata, options)?;
        out.write_all(&bytes)?;
        return Header::parse(&bytes, u64::MAX);
    }
    let n = info.samples().ok_or(Error::TooLarge(usize::MAX))?;
    check_encoding(&info, metadata, options)?;
    if info.signed {
        encode_plane::<i16, W>(volume, n, metadata, options, out)
    } else {
        encode_plane::<u16, W>(volume, n, metadata, options, out)
    }
}

fn encode_plane<S: Sample, W: Write + Seek + Send>(
    volume: &dyn ReadVolume,
    n: usize,
    metadata: &[u8],
    options: &EncodeOptions,
    out: &mut W,
) -> Result<Header, Error> {
    let info = volume.info();
    let values = analyze::<S>(volume, n, options)?;
    let (version, models) = options.coding(info.channels)?;
    let plane = [Plane::new(values.mapping::<S>(options.packing), version, models.as_ref(), true)?];
    let layout = tiles(info.depth, info.height, usize::from(options.slab), usize::from(options.stripe));
    let mut header = header_for(&info, options, version, models.as_ref(), &plane, metadata);
    let start = out.stream_position()?;
    out.write_all(&vec![0; header.written_len(layout.len())])?;

    let workers = workers(options.threads, layout.len());
    let progress =
        Progress::new(Output { out, entries: Vec::with_capacity(layout.len()), offset: 0, waiting: BTreeMap::new() });
    let encode_tiles = || {
        progress.guard(|| {
            while let Some(i) = progress.claim(layout.len()) {
                // Finished tiles wait in memory for the ones before them:
                // stay close to the oldest one in progress.
                if progress.wait(|o| i < o.entries.len() + 2 * workers).is_none() {
                    break;
                }
                let (z0, y0, depth, height) = layout[i];
                let geom = TileGeom { z0, y0, depth, height, width: info.width };
                let mut source = FileTile::<S>::new(volume, &values, geom)?;
                let tile = plane[0].encode(&mut source, geom)?;
                lock(&progress.state).push(i, tile)?;
                progress.changed.notify_all();
            }
            Ok(())
        })
    };
    // Besides the SHA-256 of the volume this computes the checksum of every
    // tile again, to compare it with what the encoder saw.
    let digest = || -> Result<([u8; 32], Vec<u32>), Error> {
        let (mut sha, mut words) = (Sha256::new(), try_buffer(CHUNK.min(n))?);
        let mut crcs = vec![0u32; layout.len()];
        let stripes = info.height.div_ceil(usize::from(options.stripe));
        for z in 0..info.depth {
            let slab = z / usize::from(options.slab);
            for (&(_, y0, _, height), crc) in layout[..stripes].iter().zip(&mut crcs[slab * stripes..]) {
                let first = (z * info.height + y0) * info.width;
                hash(volume, first..first + height * info.width, &mut words, |bytes| {
                    sha.update(bytes);
                    *crc = crc32c::crc32c_append(*crc, bytes);
                })?;
            }
        }
        Ok((sha.finalize().into(), crcs))
    };
    let (sha256, crcs) = if workers == 1 {
        encode_tiles()?;
        digest()?
    } else {
        std::thread::scope(|scope| {
            let sha = scope.spawn(digest);
            run(workers, encode_tiles)?;
            sha.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })?
    };
    let Output { out, entries, offset, .. } = progress.state.into_inner().unwrap_or_else(PoisonError::into_inner);
    if entries.iter().zip(&crcs).any(|(e, &crc)| e.samples_crc != crc) {
        return Err(changed());
    }
    header.sha256 = sha256;
    header.tiles = entries;
    let bytes = header.write();
    header.header_len = bytes.len();
    out.seek(SeekFrom::Start(start))?;
    out.write_all(&bytes)?;
    out.seek(SeekFrom::Start(start + bytes.len() as u64 + offset))?;
    out.flush()?;
    Ok(header)
}

/// Reads and checks the header of a container.
///
/// # Errors
///
/// [`Error::Io`] and the errors of [`Header::parse`].
pub fn read_header(container: &(impl ReadBytes + ?Sized), max_samples: u64) -> Result<Header, Error> {
    let len = container.len()?;
    let mut head = vec![0; FIXED.min(usize::try_from(len).unwrap_or(FIXED))];
    container.read_bytes(0, &mut head)?;
    if head.len() == FIXED && head[..4] == crate::container::MAGIC {
        let variable = u32::from_le_bytes([head[40], head[41], head[42], head[43]]);
        let total = FIXED as u64 + u64::from(variable);
        if total > len {
            return Err(Error::Truncated);
        }
        let total = usize::try_from(total).map_err(|_| Error::Truncated)?;
        head.try_reserve_exact(total - FIXED).map_err(|_| Error::TooLarge(total))?;
        head.resize(total, 0);
        container.read_bytes(FIXED as u64, &mut head[FIXED..])?;
    }
    Header::parse(&head, max_samples)
}

/// Decompresses `container` into the volume that `create` makes for its
/// header, holding only one compressed tile and a few slices per worker in
/// memory.
///
/// The volume is written before all of it has been verified: callers must
/// discard it if this function fails. RGB volumes are decoded in memory.
///
/// # Errors
///
/// As [`decode`](crate::decode), plus [`Error::Io`].
pub fn decode_into<V: WriteVolume>(
    container: &(impl ReadBytes + ?Sized),
    options: &DecodeOptions<'_>,
    create: impl FnOnce(&Header) -> io::Result<V>,
) -> Result<(Header, V), Error> {
    let header = read_header(container, options.max_samples)?;
    let data_len = header.data_len();
    if container.len()? < header.header_len as u64 + data_len {
        return Err(Error::Truncated);
    }
    let p = prepare_header(header, options)?;
    if p.header.channels != 1 {
        let len = usize::try_from(p.header.header_len as u64 + data_len).map_err(|_| Error::TooLarge(usize::MAX))?;
        let mut bytes = try_buffer(len)?;
        container.read_bytes(0, &mut bytes)?;
        let volume = crate::decode(&bytes, options)?;
        let out = create(&p.header)?;
        let samples = volume.as_u16().ok_or(Error::Corrupt("signed RGB volumes are not supported"))?;
        out.write_samples(0, samples)?;
        return Ok((p.header, out));
    }
    let out = create(&p.header)?;
    if p.header.signed {
        decode_plane::<i16, V>(container, &p, options, &out)?;
    } else {
        decode_plane::<u16, V>(container, &p, options, &out)?;
    }
    Ok((p.header, out))
}

fn decode_plane<S: Sample, V: WriteVolume>(
    container: &(impl ReadBytes + ?Sized),
    p: &Prepared,
    options: &DecodeOptions<'_>,
    out: &V,
) -> Result<(), Error> {
    let (h, w) = (p.header.height as usize, p.header.width as usize);
    let n = p.header.depth as usize * h * w;
    let count = p.layout.len();
    let stripes = p.header.stripes();
    let progress = Progress::new(vec![false; count]);
    let decode_tile = |i: usize, stream: &mut Vec<u8>, rows: &mut Vec<S>, words: &mut Vec<u16>| -> Result<(), Error> {
        let entry = p.header.tiles[i];
        let (z0, y0, _, height) = p.layout[i];
        stream.clear();
        stream.try_reserve_exact(entry.length as usize).map_err(|_| Error::TooLarge(entry.length as usize))?;
        stream.resize(entry.length as usize, 0);
        container.read_bytes(p.header.header_len as u64 + entry.offset, stream)?;
        if rows.len() != height * w {
            (*rows, *words) = (try_buffer(height * w)?, try_buffer(height * w)?);
        }
        let store = |z: usize, rows: &[S]| {
            for (dst, &v) in words.iter_mut().zip(rows) {
                *dst = v.to_bits();
            }
            Ok(out.write_samples(((z0 + z) * h + y0) * w, words)?)
        };
        p.decode_tile((i, 0, i), stream, rows, |_, y| y * w, store)
    };
    let decode_tiles = || {
        progress.guard(|| {
            let (mut stream, mut rows, mut words) = (Vec::new(), Vec::new(), Vec::new());
            while let Some(i) = progress.claim(count) {
                decode_tile(i, &mut stream, &mut rows, &mut words)?;
                lock(&progress.state)[i] = true;
                progress.changed.notify_all();
            }
            Ok(())
        })
    };
    // The samples are hashed in order, slab by slab, while later slabs are
    // still being decoded.
    let verify = || -> Result<(), Error> {
        let slab = usize::from(p.header.slab) * h * w;
        let mut words = try_buffer(CHUNK.min(n))?;
        let mut sha = Sha256::new();
        for (s, first) in (0..n).step_by(slab).enumerate() {
            let Some(done) = progress.wait(|done| done[s * stripes..(s + 1) * stripes].iter().all(|&d| d)) else {
                // The worker that failed reports why.
                return Ok(());
            };
            drop(done);
            hash(out, first..n.min(first + slab), &mut words, |bytes| sha.update(bytes))?;
        }
        if <[u8; 32]>::from(sha.finalize()) == p.header.sha256 {
            Ok(())
        } else {
            Err(Error::Checksum("volume SHA-256".into()))
        }
    };
    let workers = workers(options.threads, count);
    if workers == 1 || !options.verify_sha256 {
        run(workers, decode_tiles)?;
        return if options.verify_sha256 { verify() } else { Ok(()) };
    }
    std::thread::scope(|scope| {
        let sha = scope.spawn(verify);
        run(workers, decode_tiles)?;
        sha.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}
