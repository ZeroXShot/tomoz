# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/). The container, archive and
model formats are versioned separately (see [docs/format.md](docs/format.md)).

## [Unreleased]

## [0.3.0] - 2026-12-13

### Added

- Built-in predictor profiles (`fast`, `balanced`, `max`) across `tomoz-codec`
  (`Profile`, `EncodeOptions::with_profile`, `ModelSet::for_profile`,
  `ModelSet::builtin_registry`), `tomoz` CLI (`--profile`), `tomoz-gateway`
  (`compaction.profile`), Python (`profile=` on `encode`, `pack_dicom`,
  `builtin_models`) and WebAssembly/JS (`tomoz_encode_with_profile`,
  `encode(..., { profile })`). All profiles write standard `TMZ1` v1
  containers decoded automatically by every decoder; `balanced` remains the
  default and stays 100 % bit-identical to v0.1/v0.2.
- First-class nnU-Net v2 integration (`tomoz.nifti`, `tomoz.nnunet`,
  `tomoz-nnunet` CLI, `docs/nnunet.md`, `examples/nnunet/`): byte-exact
  NIfTI-1 bridge interoperable with the Rust CLI's `b"nifti1\0\0"` metadata
  envelope, `TomozIO` (`BaseReaderWriter`) for `nnUNet_raw`, dataset converter
  and verifier, and `nnunetv2.imageio` shim installer.
- Lab (`tomoz-lab`): multi-spacing slice-stride augmentation
  (`--thick-strides`, `--thick-ratio`), outlier-aware QAT weight scaling
  (`--weight-quantile`), flexible hidden topologies (including single-layer
  and linear models), and fast `slice_flat` flat-region statistics.

### Changed

- Codec (`tomoz-codec`): store `Volume` samples natively in 16 bits
  (`Vec<u16>` for unsigned volumes, `Vec<i16>` for signed volumes) instead of
  `Vec<i32>`, halving volume memory across the codec, CLI, DICOM archiver,
  gateway slab cache (2× cache capacity), Python bindings (zero-copy 16-bit
  NumPy decode) and WebAssembly heap. Added zero-copy constructors and
  accessors (`from_u16_vec`, `from_i16_vec`, `as_u16`, `as_i16`, `into_u16`,
  `into_i16`, `len`, `is_empty`, `sample`, `to_i32_vec`, `slice_range`) in
  place of `samples()`/`into_samples()` (`Volume::new`, `from_u16` and
  `from_i16` remain supported).

### Security

- Gateway (`tomoz-gateway`): verify AWS SigV4 request headers and
  `Content-Length` before buffering any request body; add HTTP header read
  timeouts (30 s) and per-frame body idle timeouts (30 s) against Slowloris;
  enforce `max_object_bytes` when assembling multipart uploads; require
  `x-amz-trailer-signature` in `STREAMING-AWS4-HMAC-SHA256-PAYLOAD-TRAILER`.
- WebAssembly (`tomoz-wasm`): fix allocation layout mismatch in
  `tomoz_alloc`/`give`/`tomoz_free` by handing out exact `Box<[u8]>` buffers;
  cap default WebAssembly decode budget to 128 M samples.
- Archive (`tomoz-archive`): check all layout and metadata length arithmetic
  for overflow on untrusted `.tmzd` headers and replace unchecked `split_at`
  with fallible slicing; extend `archive_open` fuzz target to repair `.tmzd`
  CRCs so mutations exercise header and instance-table validation.
- Codec (`tomoz-codec`): make tile plane and row-context allocations fallible,
  pre-reserve output buffers before spawning tile workers, and lower default
  `DecodeOptions::max_samples` to 2³⁰.
- CLI (`tomoz-cli`): guard `.npy` shape/header bounds and cap `.nii.gz`
  decompression size against bombs; prevent silent path collisions when
  packing multiple directories or unpacking archives with duplicate names.
- Dependencies: update `rusqlite` to 0.41 (`libsqlite3-sys` 0.39.1 / SQLite
  3.54.1), `zstd` to 0.14.5 (`zstd-safe` 8.4.0, `zstd-sys` 2.2.0), `serde_json`
  to 1.0.157, `tokio` to 1.54.2, `ctutils` to 0.4.9, `serde` to 1.0.230 and
  `pin-project-lite` to 0.2.19 to resolve all RustSec advisories and yanked
  crates.

### Performance

- Codec (`tomoz-codec`): skip feature quantisation and neural network
  evaluation on candidate-flat background rows and margins (100 % bit-identical
  output); tile feature packing in 16-pixel strips with SIMD 16×16 transpose,
  a reciprocal LUT for `2²² / a4`, branch-free `ilog2_8_u32` (cached per row
  to avoid recomputing in the linear head), shortened decode critical path in
  the linear head, per-row L1-hot unmapping and CRC-32C (`decode_rows_with`
  instead of per-sample callbacks), `u16` tile planes (halving per-thread cache
  working set), and register-carried left neighbours; eliminate full-volume
  intermediate copies on both encode and decode (halving peak RSS on large
  volumes), run volume SHA-256 alongside tile encoding, and reuse stack buffers
  for hashing.
- Neural runtime (`tomoz-nn`): 8×8 `NeonDot` kernel with linear weight layout
  and paired requantisation, 3× faster baseline `Neon` widening-multiply
  kernel, 4-sample batched `Avx2` kernel with vectorised widening/narrowing and
  zero per-call heap allocations, zero-alloc `Wasm128` kernel, L1-cache batch
  tiling (`BATCH_TILE = 64`, 6 KiB fixed scratch per thread), and SIMD
  `transpose_16x16_into` across AArch64 NEON, x86-64 SSE2 and WASM SIMD128.
- Entropy coder (`tomoz-entropy`): 16-bit vectorised `Cdf::update`,
  multiplication-free `N = 16` boundary arithmetic, reduced critical-path
  multiplies in `Decoder::decode_symbol`, loop-free fast paths in
  `Encoder::shift_low`, and specialised `encode_bit` and `encode_bypass`.
- Archive & CLI (`tomoz-archive`, `tomoz-cli`): extract DICOM stack samples
  lazily per stack (avoiding holding all stacks' `Vec<i32>` in memory at once),
  cap zstd level for already-compressed (`Encapsulated`/`Deflated`) instances,
  and stream `.npy`/`.nii`/`.nii.gz` file I/O instead of buffering whole files.

### Fixed

- Gateway (`tomoz-gateway`): add exponential backoff for failed compactions,
  graceful shutdown waiting for in-flight compactions, single-flight
  coalescing for concurrent archive/slab cache misses, concurrent SQLite WAL
  reader pool, periodic reaping of abandoned multipart uploads, bucket deletion
  check for pending uploads, delimiter pagination on final common prefixes,
  attribute/namespace-tolerant S3 XML parsing with numeric entity decoding, and
  index liveness check in `/_tomoz/health`.
- DICOM (`tomoz-dicom`, `tomoz-archive`): support 64-bit `SV` and `UV` explicit
  VRs; partition archive stacks by acquisition, echo, temporal position and
  whether slice position is known so one unpositioned instance cannot disable
  3-D coding for a whole series.
- Python (`tomoz-python`): expose `decode_slices` and `max_samples`, and
  validate 2-D/3-D model roles in `Models`.
- Lab and docs: use actual 1-byte sample width for ≤ 8-bit images in throughput
  summaries, omit bootstrap intervals for `n < 6`, select the best validation
  checkpoint during training, clarify `QIN-BREAST` parametric MRI series and
  include extended paper benchmarks in `docs/evaluation.md`.

## [0.2.0] - 2026-10-02

### Changed

- Version bump and multi-registry release (`crates.io`, PyPI, npm
  `@zeroxshot/tomoz`, GitHub Container Registry and release binaries) with
  idempotent publishing and `CITATION.cff` metadata.

## [0.1.1] - 2026-10-02

### Changed

- The JavaScript package is published as `@zeroxshot/tomoz` on npm.
- Dependencies updated: `lru` 0.18 (fixes RUSTSEC-2026-0253), `rusqlite`
  0.38, `zstd` 0.14, `toml`, and the GitHub Actions used by CI.

### Added

- Releases publish to crates.io, PyPI and npm automatically
  (`scripts/release.sh`); Dependabot proposes weekly updates.

## [0.1.0] - 2026-10-02

### Added

- Volume codec: integer TZ1 predictor (12/30-48-48-6 MLP) with a linear head
  over the left neighbours, adaptive range coding, flat-region flags,
  histogram packing, independent tiles for parallelism and random access,
  container format version 1 with CRC-32C per tile and SHA-256 per volume.
- SIMD kernels for AArch64 (NEON, dot product), x86-64 (AVX2) and
  WebAssembly, bit-identical to the scalar reference; `TOMOZ_KERNEL` to
  force one.
- Built-in models trained on 17 public TCIA collections (CC BY).
- Byte-exact DICOM archives (`.tmzd`), with projection images coded
  slice-independently.
- S3-compatible gateway with SigV4, aws-chunked uploads, multipart uploads,
  background series compaction, LRU cache and Prometheus metrics.
- `tomoz` command line, Python bindings (NumPy), WebAssembly build with a
  JavaScript API and a browser viewer.
- Lab: reproducible TCIA datasets, quantisation-aware training, golden
  vectors, evaluation against JPEG-LS, JPEG 2000, HTJ2K, JPEG-XL and zstd.
- Conformance vectors, fuzz targets for every parser of untrusted input,
  CI on Linux (x86-64, AArch64), macOS, Windows and WebAssembly.
