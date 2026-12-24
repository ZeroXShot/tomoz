//! Compression and decompression of files.
//!
//! Volumes in `.npy` and uncompressed `.nii` files are coded without loading
//! them, or their container, in memory. Everything else (`.nii.gz`, pipes and
//! devices) goes through memory.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use flate2::Compression;
use flate2::write::GzEncoder;
use tomoz_codec::{DecodeOptions, EncodeOptions, Header, Shared, Volume, VolumeInfo};

use crate::io::samples::{Layout, SampleFile};
use crate::io::{nifti, npy, samples};

/// Format of a volume file, given by its extension.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Npy,
    Nii,
    NiiGz,
}

impl Format {
    fn of(path: &Path) -> Option<Self> {
        let name = path.to_string_lossy().to_lowercase();
        [(".npy", Self::Npy), (".nii", Self::Nii), (".nii.gz", Self::NiiGz)]
            .into_iter()
            .find_map(|(extension, format)| name.ends_with(extension).then_some(format))
    }
}

/// Sizes of a compression.
pub struct Summary {
    pub samples: usize,
    pub raw_bytes: usize,
    pub container_bytes: u64,
}

fn open(path: &Path) -> Result<File> {
    File::open(path).with_context(|| format!("reading {}", path.display()))
}

/// Whether `path` can be read at any position, and more than once. Asked
/// before opening it: opening a pipe already takes it from its writer.
fn is_regular(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file())
}

/// Reads a volume and the metadata that restores its original file, streaming
/// from disk so the raw input file is never buffered alongside `Volume`.
pub fn read_volume(path: &Path) -> Result<(Volume, Vec<u8>)> {
    match Format::of(path) {
        Some(Format::Npy) => Ok((npy::read_reader(BufReader::new(open(path)?))?, Vec::new())),
        Some(Format::Nii | Format::NiiGz) => {
            let n = nifti::read_file(path)?;
            let meta = n.metadata();
            Ok((n.volume, meta))
        }
        None => bail!("unknown input format for {} (expected .npy, .nii or .nii.gz)", path.display()),
    }
}

/// The samples of `path` where they are, and the metadata that restores the
/// file. `None` if the file has to be read from start to end.
fn open_samples(path: &Path) -> Result<Option<(SampleFile, Vec<u8>)>> {
    let Some(format) = Format::of(path).filter(|_| is_regular(path)) else { return Ok(None) };
    let mut file = open(path)?;
    let (layout, metadata) = if format == Format::Npy {
        (npy::read_header(BufReader::new(&file))?, Vec::new())
    } else {
        let mut magic = [0u8; 2];
        if file.read_exact(&mut magic).is_ok() && magic == [0x1f, 0x8b] {
            return Ok(None);
        }
        file.seek(SeekFrom::Start(0))?;
        let (header, layout) = nifti::read_header(BufReader::new(&file))?;
        (layout, nifti::metadata(&header, layout.big_endian))
    };
    let volume = SampleFile::new(file, layout);
    let excess = volume.excess()?;
    if excess < 0 {
        bail!("the sample data are truncated");
    }
    if excess > 0 && format != Format::Npy {
        bail!("trailing bytes after the voxel data are not supported");
    }
    Ok(Some((volume, metadata)))
}

/// A file that takes the place of `target` once it is complete, so that a
/// failure neither leaves a partial file nor damages an existing one.
struct Replacement {
    target: PathBuf,
    temporary: PathBuf,
    complete: bool,
}

impl Replacement {
    /// Creates the file next to `target`. `None` if it could not replace it:
    /// `target` is a pipe or a device, or its directory is not writable.
    fn create(target: &Path) -> Option<(File, Self)> {
        // Follow links: what they point to is replaced, not the link.
        let target = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
        let existing = fs::metadata(&target).ok();
        if existing.as_ref().is_some_and(|m| !m.is_file() || m.permissions().readonly()) {
            return None;
        }
        let name = target.file_name()?.to_string_lossy().into_owned();
        let temporary = target.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
        let file = OpenOptions::new().read(true).write(true).create_new(true).open(&temporary).ok()?;
        let this = Self { target, temporary, complete: false };
        if let Some(m) = existing {
            file.set_permissions(m.permissions()).ok()?;
        }
        Some((file, this))
    }

    /// Puts the file, which must be closed, in place.
    fn finish(mut self) -> Result<()> {
        fs::rename(&self.temporary, &self.target).with_context(|| format!("writing {}", self.target.display()))?;
        self.complete = true;
        Ok(())
    }
}

impl Drop for Replacement {
    fn drop(&mut self) {
        if !self.complete {
            let _ = fs::remove_file(&self.temporary);
        }
    }
}

/// Compresses the volume in `input` into the container `output`.
pub fn encode(input: &Path, output: &Path, options: &EncodeOptions) -> Result<Summary> {
    if let Some((samples, metadata)) = open_samples(input)?
        && let Some((mut file, replacement)) = Replacement::create(output)
    {
        let header = tomoz_codec::encode_from(&samples, &metadata, options, &mut file)?;
        let container_bytes = file.seek(SeekFrom::End(0))?;
        drop(file);
        replacement.finish()?;
        let info = VolumeInfo::from(&header);
        let samples = info.samples().context("volume too large")?;
        let sample_bytes = if info.bits <= 8 { 1 } else { 2 };
        return Ok(Summary { samples, raw_bytes: samples * sample_bytes, container_bytes });
    }
    let (volume, metadata) = read_volume(input)?;
    let bytes = tomoz_codec::encode_with_metadata(&volume, &metadata, options)?;
    let (samples, raw_bytes) = (volume.len(), volume.raw_bytes());
    drop(volume);
    fs::write(output, &bytes).with_context(|| format!("writing {}", output.display()))?;
    Ok(Summary { samples, raw_bytes, container_bytes: bytes.len() as u64 })
}

/// What precedes the samples in a file of `format`, and their layout.
fn file_header(format: Format, header: &Header) -> Result<(Vec<u8>, Layout)> {
    let info = VolumeInfo::from(header);
    let (bytes, big_endian) = if format == Format::Npy {
        (npy::header(&info), false)
    } else {
        let (bytes, big_endian) =
            nifti::split_metadata(&header.metadata).context("the container does not hold a NIfTI header")?;
        (bytes.to_vec(), big_endian)
    };
    let layout = Layout { info, offset: bytes.len() as u64, big_endian };
    Ok((bytes, layout))
}

/// Decompresses the container `input` into the volume file `output`.
pub fn decode(input: &Path, output: &Path, options: &DecodeOptions<'_>) -> Result<()> {
    let Some(format) = Format::of(output) else {
        bail!("unknown output format for {} (expected .npy, .nii or .nii.gz)", output.display());
    };
    if format != Format::NiiGz && is_regular(input) {
        let container = Shared::new(open(input)?);
        let (start, layout) = file_header(format, &tomoz_codec::read_header(&container, options.max_samples)?)?;
        if let Some((mut file, replacement)) = Replacement::create(output) {
            let (_, samples) = tomoz_codec::decode_into(&container, options, |_| {
                file.write_all(&start)?;
                Ok(SampleFile::new(file, layout))
            })?;
            drop(samples);
            return replacement.finish();
        }
    }
    let bytes = fs::read(input).with_context(|| format!("reading {}", input.display()))?;
    let (start, layout) = file_header(format, &tomoz_codec::inspect(&bytes)?)?;
    let volume = tomoz_codec::decode(&bytes, options)?;
    drop(bytes);
    let writing = || format!("writing {}", output.display());
    let mut writer = BufWriter::new(File::create(output).with_context(writing)?);
    if format == Format::NiiGz {
        let mut gz = GzEncoder::new(&mut writer, Compression::default());
        write_volume(&start, &volume, &layout, &mut gz).with_context(writing)?;
        gz.finish().with_context(writing)?;
    } else {
        write_volume(&start, &volume, &layout, &mut writer).with_context(writing)?;
    }
    writer.flush().with_context(writing)
}

fn write_volume(start: &[u8], volume: &Volume, layout: &Layout, mut to: impl Write) -> Result<()> {
    to.write_all(start)?;
    samples::write_volume(volume, layout, to)
}
