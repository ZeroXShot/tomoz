//! `tomoz`: compress, decompress and inspect medical image volumes.

mod files;
mod io;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use tomoz_codec::{
    DecodeOptions, EncodeOptions, Family, FormatVersion, Model, ModelKind, ModelSet, Predictor, Profile,
};

#[derive(Parser)]
#[command(name = "tomoz", version, about = "Learned lossless compression for medical image volumes")]
struct Cli {
    /// Built-in predictor profile (turbo, fast, balanced, max).
    #[arg(long, global = true, value_name = "PROFILE")]
    profile: Option<String>,
    /// Write TMZ1 containers, which every version of Tomoz reads (grayscale
    /// neural profiles only).
    #[arg(long, global = true, conflicts_with = "v2")]
    v1: bool,
    /// Write TMZ2 containers, which Tomoz reads since 0.5 (the default is
    /// TMZ3; --profile turbo always writes TMZ2).
    #[arg(long, global = true)]
    v2: bool,
    /// Model files (.tzm): each replaces the profile's model of the same kind
    /// (2-D or 3-D) for encoding, and is added to the models available for
    /// decoding. TZM1 files code TMZ1 and TMZ2 containers, TZM2 files TMZ3.
    #[arg(long, global = true, value_name = "FILE")]
    model: Vec<PathBuf>,
    /// Largest volume (or DICOM stack), in samples, decoded [default: 2^34,
    /// 32 GiB of 16-bit samples]. Lower it when reading untrusted files: a
    /// small file can describe a large constant volume.
    #[arg(long, global = true, value_name = "SAMPLES")]
    max_samples: Option<u64>,
    /// Log level (error, warn, info, debug, trace); `serve` defaults to info.
    #[arg(long, global = true)]
    log: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compress a volume (.npy, .nii, .nii.gz).
    Encode {
        input: PathBuf,
        /// Output file (default: input with .tmz appended).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Slices per tile.
        #[arg(long, default_value_t = 32)]
        slab: u16,
        /// Rows per tile.
        #[arg(long, default_value_t = 512)]
        stripe: u16,
        /// Disable histogram packing.
        #[arg(long)]
        no_packing: bool,
    },
    /// Decompress a .tmz file to .npy, or to .nii when it came from NIfTI.
    Decode {
        input: PathBuf,
        /// Output file; the extension selects the format (.npy, .nii, .nii.gz).
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Show the header of a .tmz file.
    Info {
        input: PathBuf,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Decode a .tmz file and check every checksum.
    Verify { input: PathBuf },
    /// Byte-exact DICOM archives.
    #[command(subcommand)]
    Dicom(DicomCommand),
    /// Run the S3-compatible storage gateway.
    Serve {
        /// Configuration file (TOML); `TOMOZ__SECTION__KEY` variables override it.
        #[arg(short, long)]
        config: Option<PathBuf>,
        /// Print the effective configuration and exit.
        #[arg(long)]
        print_config: bool,
    },
    /// Measure compression ratio and speed on a volume.
    Bench {
        input: PathBuf,
        /// Repetitions of encode and decode.
        #[arg(long, default_value_t = 3)]
        repeat: usize,
        /// Worker threads (default: one per core).
        #[arg(long)]
        threads: Option<usize>,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum DicomCommand {
    /// Pack DICOM files (or directories of them) into one archive.
    Pack {
        /// Files and directories (searched recursively).
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output archive (.tmzd).
        #[arg(short, long)]
        output: PathBuf,
        /// zstd level for headers and stored files.
        #[arg(long, default_value_t = 19)]
        zstd_level: i32,
    },
    /// Restore every file of an archive into a directory.
    Unpack {
        archive: PathBuf,
        /// Output directory.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// List the instances of an archive.
    Ls { archive: PathBuf },
    /// Restore every instance and check its SHA-256 (nothing is written).
    Verify { archive: PathBuf },
}

fn main() {
    let cli = Cli::parse();
    let default = if matches!(cli.command, Command::Serve { .. }) { "info" } else { "warn" };
    let level = cli.log.clone().unwrap_or_else(|| default.to_owned());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_new(&level).unwrap_or_else(|_| default.into()))
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .init();
    #[allow(clippy::print_stderr)] // Errors are reported on stderr, not through the logger.
    if let Err(e) = run(cli) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

/// Models used for encoding, selected profile, and the registry used for decoding.
fn models(
    profile: Option<&str>,
    paths: &[PathBuf],
    version: Option<FormatVersion>,
) -> Result<(Profile, ModelSet, Vec<Model>)> {
    let profile = match profile {
        Some(name) => name.parse::<Profile>().map_err(anyhow::Error::msg)?,
        None => Profile::Balanced,
    };
    let load = |p: &PathBuf| -> Result<Model> {
        Model::from_bytes(&fs::read(p).with_context(|| format!("reading {}", p.display()))?)
            .with_context(|| format!("loading model {}", p.display()))
    };
    let given = paths.iter().map(load).collect::<Result<Vec<_>>>()?;
    // A model needs a companion of its own generation.
    let old = given.iter().any(|m| m.family() == Family::Tz1);
    let version = version.unwrap_or(if old { FormatVersion::V2 } else { FormatVersion::V3 });
    let mut set = ModelSet::for_version(profile, version);
    let mut registry = ModelSet::builtin_registry();
    for m in given {
        match m.kind() {
            ModelKind::TwoD => set.two_d = m.clone(),
            ModelKind::ThreeD => set.three_d = m.clone(),
        }
        registry.push(m);
    }
    Ok((profile, set, registry))
}

fn encode_options_for(
    profile: Profile,
    set: ModelSet,
    explicit_model: bool,
    version: Option<FormatVersion>,
) -> Result<EncodeOptions> {
    if profile.is_turbo() && !explicit_model {
        if version == Some(FormatVersion::V1) {
            bail!("--v1 cannot be used with --profile turbo (Turbo requires TMZ2)");
        }
        return Ok(EncodeOptions::with_profile(Profile::Turbo));
    }
    let options = EncodeOptions::with_models(set);
    Ok(EncodeOptions { version: version.unwrap_or(options.version), ..options })
}

#[allow(clippy::print_stdout)]
fn run(cli: Cli) -> Result<()> {
    let explicit_models = cli.profile.is_some() || !cli.model.is_empty();
    let version = match (cli.v1, cli.v2) {
        (true, _) => Some(FormatVersion::V1),
        (_, true) => Some(FormatVersion::V2),
        _ => None,
    };
    let (profile, set, registry) = models(cli.profile.as_deref(), &cli.model, version)?;
    let base_encode = encode_options_for(profile, set.clone(), !cli.model.is_empty(), version)?;
    // Files named on the command line are trusted like the user's own: the
    // limit is that of Tomoz 0.1 and 0.2, which therefore decodes every
    // container they wrote.
    let max_samples = cli.max_samples.unwrap_or(tomoz_codec::TRUSTED_MAX_SAMPLES);
    let decode_options = DecodeOptions { max_samples, ..DecodeOptions::with_registry(&registry) };
    match cli.command {
        Command::Encode { input, output, slab, stripe, no_packing } => {
            let options = EncodeOptions { slab, stripe, packing: !no_packing, ..base_encode };
            let output = output.unwrap_or_else(|| PathBuf::from(format!("{}.tmz", input.display())));
            let t = Instant::now();
            let done = files::encode(&input, &output, &options)?;
            println!(
                "{} → {}: {:.3} bits/sample, ratio {:.2} (vs 16-bit), {:.1} MB/s",
                input.display(),
                output.display(),
                done.container_bytes as f64 * 8.0 / done.samples as f64,
                done.raw_bytes as f64 / done.container_bytes as f64,
                done.raw_bytes as f64 / 1e6 / t.elapsed().as_secs_f64()
            );
        }
        Command::Decode { input, output } => files::decode(&input, &output, &decode_options)?,
        Command::Info { input, json } => {
            let bytes = fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let h = tomoz_codec::inspect(&bytes)?;
            let samples = u64::from(h.depth) * u64::from(h.height) * u64::from(h.width) * u64::from(h.channels);
            let info = serde_json::json!({
                "version": h.version,
                "shape": if h.channels == 1 {
                    serde_json::json!([h.depth, h.height, h.width])
                } else {
                    serde_json::json!([h.depth, h.height, h.width, h.channels])
                },
                "channels": h.channels,
                "predictor": h.predictor.as_str(),
                "color_transform": h.color_transform.as_str(),
                "bits": h.bits,
                "signed": h.signed,
                "value_offset": h.offset,
                "max_mapped": h.max_mapped,
                "histogram_packing": h.packed(),
                "tiles": {"slab": h.slab, "stripe": h.stripe, "count": h.tile_count()},
                "models": {"2d": h.model_2d.to_string(), "3d": h.model_3d.to_string()},
                "sha256": h.sha256.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                "metadata_bytes": h.metadata.len(),
                "compressed_bytes": bytes.len(),
                "bits_per_sample": bytes.len() as f64 * 8.0 / samples as f64,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&info)?);
            } else {
                for (k, v) in info.as_object().into_iter().flatten() {
                    println!("{k:>18}: {v}");
                }
            }
        }
        Command::Verify { input } => {
            let bytes = fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let t = Instant::now();
            let volume = tomoz_codec::decode(&bytes, &decode_options)?;
            println!(
                "{}: ok ({} samples, decoded at {:.1} MB/s)",
                input.display(),
                volume.len(),
                volume.raw_bytes() as f64 / 1e6 / t.elapsed().as_secs_f64()
            );
        }
        Command::Dicom(cmd) => dicom(cmd, base_encode, &registry, max_samples)?,
        Command::Serve { config, print_config } => {
            let config = tomoz_gateway::Config::load(config.as_deref(), std::env::vars())?;
            if print_config {
                print!("{}", config.to_toml());
                return Ok(());
            }
            let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
            runtime.block_on(async {
                let shutdown = async {
                    let ctrl_c = tokio::signal::ctrl_c();
                    #[cfg(unix)]
                    {
                        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
                        let terminate = async {
                            match term.as_mut() {
                                Some(t) => {
                                    t.recv().await;
                                }
                                None => std::future::pending::<()>().await,
                            }
                        };
                        tokio::select! { _ = ctrl_c => {}, () = terminate => {} }
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = ctrl_c.await;
                    }
                };
                let serve_models =
                    if explicit_models { set } else { ModelSet::for_profile(config.compaction.profile.into()) };
                tomoz_gateway::run(config, serve_models, shutdown).await
            })?;
        }
        Command::Bench { input, repeat, threads, json } => {
            let (volume, _) = files::read_volume(&input)?;
            let kernel = if base_encode.predictor == Predictor::Turbo {
                "turbo-rans4"
            } else {
                base_encode.models.three_d.network().kernel().name()
            };
            let options = EncodeOptions { threads, ..base_encode };
            let decode_options = DecodeOptions { threads, ..decode_options };
            let mut best_enc = f64::MAX;
            let mut best_dec = f64::MAX;
            let mut bytes = Vec::new();
            for _ in 0..repeat.max(1) {
                let t = Instant::now();
                bytes = tomoz_codec::encode(&volume, &options)?;
                best_enc = best_enc.min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                let back = tomoz_codec::decode(&bytes, &decode_options)?;
                best_dec = best_dec.min(t.elapsed().as_secs_f64());
                if back != volume {
                    bail!("round trip mismatch");
                }
            }
            let mb = volume.raw_bytes() as f64 / 1e6;
            let bps = bytes.len() as f64 * 8.0 / volume.len() as f64;
            if json {
                let out = serde_json::json!({
                    "input": input.display().to_string(),
                    "shape": [volume.depth(), volume.height(), volume.width()],
                    "bytes": bytes.len(),
                    "bits_per_sample": bps,
                    "encode_seconds": best_enc,
                    "decode_seconds": best_dec,
                    "encode_mb_per_s": mb / best_enc,
                    "decode_mb_per_s": mb / best_dec,
                    "kernel": kernel,
                    "threads": threads,
                });
                println!("{out}");
            } else {
                println!(
                    "{}: {bps:.3} bits/sample, encode {:.1} MB/s, decode {:.1} MB/s ({kernel} kernel)",
                    input.display(),
                    mb / best_enc,
                    mb / best_dec
                );
            }
        }
    }
    Ok(())
}

/// Files under `inputs`, directories searched recursively, with names
/// relative to the input they were found under (prefixed with the directory
/// name when several inputs are given so files from different directories do
/// not collide).
fn collect_files(inputs: &[PathBuf]) -> Result<Vec<(String, PathBuf)>> {
    let multi = inputs.len() > 1;
    let mut out = Vec::new();
    for input in inputs {
        if input.is_dir() {
            let root_prefix = multi.then(|| input.file_name().map(|n| n.to_string_lossy().into_owned())).flatten();
            let mut stack = vec![input.clone()];
            while let Some(dir) = stack.pop() {
                let mut entries: Vec<_> = fs::read_dir(&dir)?.collect::<std::io::Result<_>>()?;
                entries.sort_by_key(fs::DirEntry::path);
                for e in entries {
                    let path = e.path();
                    let ft = e.file_type()?;
                    if ft.is_dir() {
                        stack.push(path);
                    } else if ft.is_file() || (ft.is_symlink() && path.is_file()) {
                        let rel = path.strip_prefix(input).unwrap_or(&path).to_string_lossy().replace('\\', "/");
                        let name = match &root_prefix {
                            Some(p) => format!("{p}/{rel}"),
                            None => rel,
                        };
                        out.push((name, path));
                    }
                }
            }
        } else {
            let name = input.file_name().map_or_else(|| "file".into(), |n| n.to_string_lossy().into_owned());
            out.push((name, input.clone()));
        }
    }
    Ok(out)
}

/// A relative path that stays inside the output directory, or `None`.
fn safe_relative(name: &str) -> Option<PathBuf> {
    let mut p = PathBuf::new();
    for part in name.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => return None,
            s if s.contains(':') => return None,
            s => p.push(s),
        }
    }
    (!p.as_os_str().is_empty()).then_some(p)
}

/// Paths for the instances of an archive, in instance order: the stored name
/// when it is a safe relative path, and a unique fallback when it is not or
/// when it repeats an earlier name.
fn unpack_paths(names: &[&str]) -> Vec<PathBuf> {
    let mut taken = std::collections::HashSet::with_capacity(names.len());
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let mut rel = safe_relative(name).unwrap_or_else(|| PathBuf::from(format!("instance-{i:06}.dcm")));
            if taken.contains(&rel) {
                let file_name = rel.file_name().map_or_else(|| "file".into(), |n| n.to_string_lossy().into_owned());
                rel.set_file_name(format!("instance-{i:06}-{file_name}"));
                let mut n = 1;
                while taken.contains(&rel) {
                    rel.set_file_name(format!("instance-{i:06}-{n}-{file_name}"));
                    n += 1;
                }
            }
            taken.insert(rel.clone());
            rel
        })
        .collect()
}

#[allow(clippy::print_stdout)]
fn dicom(cmd: DicomCommand, base_encode: EncodeOptions, registry: &[Model], max_samples: u64) -> Result<()> {
    let registry: Vec<Model> = registry.to_vec();
    match cmd {
        DicomCommand::Pack { inputs, output, zstd_level } => {
            let files = collect_files(&inputs)?;
            let data: Vec<(String, Vec<u8>)> = files
                .iter()
                .map(|(n, p)| Ok((n.clone(), fs::read(p).with_context(|| format!("reading {}", p.display()))?)))
                .collect::<Result<_>>()?;
            let refs: Vec<(String, &[u8])> = data.iter().map(|(n, b)| (n.clone(), b.as_slice())).collect();
            let options = tomoz_archive::PackOptions { zstd_level, ..tomoz_archive::PackOptions::new(base_encode) };
            let t = Instant::now();
            let (bytes, report) = tomoz_archive::pack(&refs, &options)?;
            let secs = t.elapsed().as_secs_f64();
            // Check before writing: an archive is only useful if it restores.
            drop(refs);
            drop(data);
            let archive = tomoz_archive::Archive::open(&bytes)?.with_max_samples(max_samples);
            archive.verify(&registry).context("verification of the new archive failed")?;
            fs::write(&output, &bytes).with_context(|| format!("writing {}", output.display()))?;
            println!(
                "{} files, {:.1} MB → {:.1} MB (ratio {:.2}) in {:.1} s: {} coded in {} stacks, {} stored{}",
                report.instances,
                report.input_bytes as f64 / 1e6,
                report.output_bytes as f64 / 1e6,
                report.input_bytes as f64 / report.output_bytes.max(1) as f64,
                secs,
                report.coded,
                report.stacks,
                report.instances - report.coded,
                if report.stored.is_empty() { String::new() } else { format!(" ({:?})", report.stored) }
            );
        }
        DicomCommand::Unpack { archive, output } => {
            let bytes = fs::read(&archive).with_context(|| format!("reading {}", archive.display()))?;
            let a = tomoz_archive::Archive::open(&bytes)?.with_max_samples(max_samples);
            let names: Vec<&str> = a.instances().iter().map(|e| e.name.as_str()).collect();
            let paths = unpack_paths(&names);
            // Files are written as they are restored: one decoded stack and
            // a few files in memory at a time, whatever the archive holds.
            a.restore_each(&registry, |i, data| -> Result<()> {
                let path = output.join(&paths[i]);
                if let Some(dir) = path.parent() {
                    fs::create_dir_all(dir)?;
                }
                fs::write(&path, data).with_context(|| format!("writing {}", path.display()))
            })?;
            println!("restored {} files into {}", a.instances().len(), output.display());
        }
        DicomCommand::Ls { archive } => {
            let bytes = fs::read(&archive).with_context(|| format!("reading {}", archive.display()))?;
            let a = tomoz_archive::Archive::open(&bytes)?;
            for e in a.instances() {
                let how = match &e.kind {
                    tomoz_archive::InstanceKind::Stored { .. } => "stored".to_owned(),
                    tomoz_archive::InstanceKind::Coded { stack, first_slice, layout, .. } => {
                        format!(
                            "stack {stack} slice {first_slice} ({}x{}x{})",
                            layout.frames, layout.rows, layout.columns
                        )
                    }
                };
                println!("{:>12}  {}  {}", e.size, how, e.name);
            }
        }
        DicomCommand::Verify { archive } => {
            let bytes = fs::read(&archive).with_context(|| format!("reading {}", archive.display()))?;
            let a = tomoz_archive::Archive::open(&bytes)?.with_max_samples(max_samples);
            let t = Instant::now();
            let total = a.verify(&registry)?;
            println!(
                "{}: {} files ok ({:.1} MB restored in {:.2} s)",
                archive.display(),
                a.instances().len(),
                total as f64 / 1e6,
                t.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{safe_relative, unpack_paths};
    use std::path::PathBuf;

    #[test]
    fn unpack_paths_are_unique() {
        let names = ["a/x.dcm", "a/x.dcm", "../evil", "instance-000001-x.dcm", "a/x.dcm", "a/instance-000001-x.dcm"];
        let paths = unpack_paths(&names);
        let unique: std::collections::HashSet<_> = paths.iter().collect();
        assert_eq!(unique.len(), paths.len(), "{paths:?}");
        assert_eq!(paths[0], PathBuf::from("a/x.dcm"));
        assert_eq!(paths[1], PathBuf::from("a/instance-000001-x.dcm"));
        assert_eq!(paths[2], PathBuf::from("instance-000002.dcm"));
        assert_eq!(paths[4], PathBuf::from("a/instance-000004-x.dcm"));
        assert_eq!(paths[5], PathBuf::from("a/instance-000005-instance-000001-x.dcm"));
    }

    #[test]
    fn archive_names_cannot_escape() {
        assert_eq!(safe_relative("a/b.dcm"), Some(PathBuf::from("a/b.dcm")));
        assert_eq!(safe_relative("./a//b.dcm"), Some(PathBuf::from("a/b.dcm")));
        assert_eq!(safe_relative("/etc/passwd"), Some(PathBuf::from("etc/passwd")));
        assert_eq!(safe_relative("../x"), None);
        assert_eq!(safe_relative("a/../../x"), None);
        assert_eq!(safe_relative("C:\\x"), None);
        assert_eq!(safe_relative(""), None);
    }
}
