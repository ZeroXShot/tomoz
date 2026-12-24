# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/). The container, archive and
model formats are versioned separately (see [docs/format.md](docs/format.md)).

## [Unreleased]

## [0.6.0] - 2026-12-24

### Added

- **`TMZ3` containers and the TZ2 family of models**, the default of the `fast`,
  `balanced` and `max` profiles. The networks also see the errors of the
  predictions around, their output layer sees the inputs, and encoders move that
  layer in 16 learned directions to suit each tile (about 18 bytes per tile; no
  cost for decoders). Statistics have more contexts, merged where that saves
  bits, and zeros have a flag. Over `TMZ2`, on the 37 test series:
  - `fast` −4.6 %, `balanced` −3.9 % and `max` −3.5 % on average, and smaller on
    37/37 series with each. The new `balanced` is smaller than the former
    `max` on 37/37.
  - All three are smaller than JPEG-XL e7 on 37/37 series, 2-D images included
    (`balanced` −8.2 %).
  - On two further CT benchmarks, CHAOS and MosMedData, `balanced` files shrink
    by 5.0 % and 3.3 % and are smaller than those of JPEG-XL e9 on 65/65 series,
    including the thick slices of MosMedData, where `TMZ1` lost to it.
- Models in `TZM2` files; `tomoz-lab train-tz2`, `golden --family tz2` and
  `profiles --version`.
- `--v2` (CLI), `version=2` (Python) and `{ version: 2 }` (JavaScript) write the
  `TMZ2` containers that Tomoz 0.5 reads.

### Changed

- **Tomoz 0.5 and earlier cannot read `TMZ3`.** Archives, the gateway and the
  bindings write it by default too, except with `turbo`. Every earlier container
  still decodes.
- **The CLI encodes and decodes files piece by piece**: on an 83.9 MB CT the peak
  memory goes from 98–106 to 30–36 MiB encoding and from 95–100 to 22–24 MiB
  decoding.
- **Faster, with the same bytes** (all 148 `TMZ2` containers of
  `eval/tz1/profiles-v2.csv`): on one Neoverse-N1 core `turbo` encodes 4 % and
  decodes 7 % faster, `fast` 24 / 28 %, `balanced` 21 / 23 % and `max` 16 / 16 %.
  In WebAssembly `fast` gains a third, `balanced` 80 % and `max` is twice as fast.
- With `TMZ3` the neural profiles are 14–32 % faster than 0.5.0 encoding and
  16–37 % decoding, on average on one core. One case is slower: `fast` decodes
  8-bit mammograms with a large flat background 7 % slower; `--v2` avoids it.


## [0.5.0] - 2026-12-18

### Changed

- **`TMZ2` (v2) is now the default container format across all profiles**
  (`turbo`, `fast`, `balanced` and `max`) in `tomoz-codec`, `tomoz-cli`,
  `tomoz-archive`, `tomoz-gateway`, `tomoz-python` (including `tomoz.nnunet`)
  and `tomoz-wasm` / the web viewer.
  - Legacy `TMZ1` (v0.1–v0.4) and legacy v0.4 `TMZ2` containers decode
    transparently with 100 % bit-exact backward compatibility.
  - Explicit `TMZ1` encoding remains available via `FormatVersion::V1`,
    CLI `--v1`, Python `version=1` and JS `{ version: 1 }` (all 21 `TMZ1`
    conformance vectors remain byte-identical, plus 6 new `TMZ2` conformance
    vectors covering all profiles and 8-/16-bit inputs).
- **Enhanced `TMZ2` entropy and prediction coding (`MODE_ENHANCED_V2`, header
  byte 23 bit 2):**
  - Neural `TMZ2` (`fast`, `balanced`, `max`): sub-pixel mean skew
    (`frac = mu16 − 16·predicted`) is folded into ZigZag parity across all 32
    token contexts (`12 scale × 2 skew` for `k = 0`, `8` full sub-octave
    buckets for `k ≥ 1`), with causal strip-boundary seeding from the row
    reference `r`. Eliminates the v0.4 PET regression completely and strictly
    beats `TMZ1` on **every** cohort and modality:
    - **`balanced` (TMZ2, default):** CT `4.143` (−0.023 vs v1), MR `5.035`
      (−0.018), PET `3.213` (−0.006), 2-D `4.758` (−0.014), CHAOS `4.136`
      (−0.021), MosMedData `4.735` (−0.024), smaller than `balanced` v1 on
      93/102 series while decoding 19 % faster (`20.5 / 52.8 MB/s` 1T/4T).
    - **`max` (TMZ2):** breaks under **4.10 bps** on TCIA CT (`4.097`) and
      CHAOS (`4.097`, −10.0 % vs JPEG-XL e7, 20/20), breaks under **5.00 bps**
      on MR (`4.995`), hits `3.200` on PET, `4.749` on 2-D and **`4.680`** on
      8 mm MosMedData (beating JPEG-XL e7 on **43/45** studies and **95/102**
      clinical series overall, and beating JPEG-XL e9 on **71/102** series at
      33× faster 4T encode) while decoding 11 % faster (`11.7 / 30.5 MB/s`).
    - **`fast` (TMZ2):** beats `fast` v1 on every cohort (90/102 series) at
      `33.7 / 85.6 MB/s` decode (faster than JPEG-XL e7 even on 1 core).
  - `Turbo` `TMZ2`: noise-reduced NE-blended MED on 2-D slices drops TCIA 2-D
    rate by **−0.056 bps** (`4.879 → 4.823`, beating JPEG-LS `4.829` on 6/10)
    and 8-bit RGB histopathology by **−0.092 bps** (`4.911 → 4.819`), keeping
    `90.0 / 207.9 MB/s` (1T/4T) decode and 102/102 wins over HTJ2K.
  - `tomoz-entropy`: zero-reallocation `BitWriter` reuse, encode-only
    `RansTable::fill_encode_freqs` (skipping the 4 KiB decode LUT during
    encoding), and direct `RansEncoder::append_to` block streaming.

### Added

- **Batched WebAssembly SIMD128 kernel (`tomoz-nn`):** 4-sample × 8-output
  batched `i32x4_dot_i16x8` GEMM with SIMD clamping speeds up browser/Node.js
  neural coding by **+28 % (`fast`), +60 % (`balanced`) and +64 % (`max`)**,
  bit-identical to native kernels.
- **Zero-copy pinned `Container` handle (`@zeroxshot/tomoz`):** `tomoz.open(bytes)`
  pins a container once in WASM linear memory (`handle.info()`,
  `handle.decode({ slices })`, `handle.bytes()`, `handle.close()`) with
  `FinalizationRegistry` cleanup so repeated interactive slice/slab decodes
  never re-copy the full container across the JS/WASM boundary.
- **Interactive Web Viewer responsiveness & loading UX (`crates/tomoz-wasm/js/demo/`):**
  - 3-worker pipeline (`encodeWorker`, interactive `decodeWorker`, and a
    second-core `prefetchWorker` pre-decoding adjacent slabs `±1, ±2`) paired
    with a 128 MiB main-thread LRU slab cache, 75 ms uncached scrub debounce,
    reused `ImageData` canvas buffer, one-time initial auto-windowing, and
    adaptive interactive browser slab sizing (`slab 4` neural / `slab 8` turbo
    on 512×512 CT, cutting cold-slab latency 4×–14×).
  - Clear loading and re-compression UI: animated determinate/indeterminate
    progress bars, moving `...` indicator, elapsed timer, translucent canvas
    overlay with a working **Cancel** button (terminates and respawns the
    encoder worker while preserving the active container), determinate DICOM
    series stacking progress, and a corner decoding badge for cold slabs.

### Fixed

- **Gateway (`tomoz-gateway`):** start SQLite index write transactions with
  `BEGIN IMMEDIATE` (`TransactionBehavior::Immediate`) instead of `DEFERRED` so
  concurrent WAL readers transiently inspecting the WAL header can never trigger
  an immediate `SQLITE_BUSY` error that bypasses `busy_timeout`.

## [0.4.0] - 2026-12-18

### Added

- **Container v2 (`TMZ2`) with 4-way interleaved rANS & `Turbo` predictor:**
  - `tomoz-entropy`: division-free 4-way interleaved 10-bit rANS coder
    (`RansTable`, `RansEncoder`, `RansDecoder`) and 64-bit little-endian raw
    bypass `BitWriter`/`BitReader` (`no_std`, 100 % safe Rust).
  - `tomoz-codec`: `FormatVersion::V2`, `Predictor::Turbo` (analytical 3-D
    gradient-blended MED/planar predictor), `Profile::Turbo` (`--profile turbo`
    and `--v2` across CLI, gateway, Python and WebAssembly) with 4-strip column
    parallelism. Reaches **64.1 / 90.5 MB/s** (1T) and **123.0 / 208.2 MB/s**
    (4T, up to 265–275 MB/s on PET/2-D) while staying 8.0 % smaller than JPEG-LS
    and 14.8 % smaller than HTJ2K on TCIA volumes; `fast` v2 reaches 34.2 /
    87.3 MB/s decode (faster than JPEG-XL e7 even on 1 core), and `balanced` v2
    is both slightly smaller and 20 % faster to decode than `balanced` v1.
    `TMZ1` v1 containers stay 100 % bit-identical to v0.1–v0.3.5.
- **Native lossless RGB medical imaging (`YCoCg-R`):**
  - `tomoz-codec`: `Volume::new_rgb`, `Volume::from_u16_rgb`,
    `ColorTransform::YCoCgR` exact reversible integer lifting for unsigned
    1..=15-bit RGB (and direct planes for 16-bit RGB).
  - `tomoz-dicom` & `tomoz-archive`: native 3-sample `RGB` extraction and
    byte-exact reconstruction for both `PlanarConfiguration` 0 (interleaved)
    and 1 (planar), stored in `TMZD` v2 (grayscale-only archives remain 100 %
    `TMZD` v1 bit-identical).
  - `tomoz-cli` (4-D `(Z, H, W, 3)` `.npy`), `tomoz-python` (`rgb=True` or 4-D
    NumPy), and `tomoz-wasm` / web viewer true-color RGB rendering.
- **Direct S3 / `tomoz-gateway` streaming for `nnU-Net v2` (`tomoz.s3`):**
  - Pure-stdlib AWS SigV4 client (`S3Client`), bounded LRU disk cache
    (`S3DiskCache`), and lightweight `TMZS3` pointer stubs (`upload-s3` and
    `link-s3` CLI subcommands) so `TomozIO` and `nnUNetv2_plan_and_preprocess`
    read directly from `s3://`, `http(s)://` or stub `.tmz` trees without
    duplicating raw datasets on GPU worker disks.
- **WebAssembly viewer: `.dcm`, `.nii`/`.nii.gz`, RGB & profile selector:**
  - `tomoz-wasm`: exposes `tomoz_parse_dicom` (powered by `tomoz-dicom`),
    `tomoz_decode_ex`, `tomoz_encode_ex` (RGB, `TMZ2`, profiles, opaque
    metadata), and extended `tomoz_info`.
  - Browser demo viewer: open or drag-and-drop single/multiple `.dcm` files or
    entire DICOM folders (sorted anatomically by `ImagePositionPatient` /
    `InstanceNumber`), `.nii` and `.nii.gz` (in-browser `DecompressionStream`,
    preserving CLI-compatible `b"nifti1\0\0"` headers), `.npy` (grayscale & RGB)
    and `.tmz`, with true-color RGB display and live `Turbo v2` / `Fast v2` /
    `Balanced` / `Max` profile switching.

### Fixed

- **Gateway (`tomoz-gateway`, audit of 0.3.5):**
  - Cap eager request-body `try_reserve_exact` to 16 MiB so a forged multi-GiB
    `Content-Length` cannot force immediate physical allocation before payload
    bytes arrive; ignore empty 0-byte frames when refreshing `BODY_IDLE_TIMEOUT`.
  - Use monotonic `Instant` instead of wall-clock `SystemTime` in `Gateway::healthy()`.
  - Check for existing stored files before creating `index.sqlite` so a refused
    startup on a missing index never leaves an empty database behind, and gate
    crash-leftover cleanup on empty buckets too; avoid double SHA-256 hashing
    during compaction verification.
- **Codec (`tomoz-codec`, audit of 0.3.5):** normalize `threads: Some(0)` to
  `None` so `thread_pool(0)` never allocates a duplicate global Rayon pool.

## [0.3.5] - 2026-12-14

### Fixed

- Codec: 0.3.0 lowered the default sample limit of every decoder from 2³⁴ to
  2³⁰, so the CLI, the DICOM archiver and the gateway could no longer decode
  volumes of more than 2³⁰ samples that they had just encoded (and that 0.2
  decodes). The library default stays 2³⁰ for untrusted input; the CLI
  (`--max-samples`) and the gateway (`limits.max_samples`) use 2³⁴ again
  (`TRUSTED_MAX_SAMPLES`). A volume over the limit is now reported as
  `Error::LimitExceeded` ("exceeds the decoder limit"), not as a corrupt
  container.
- Gateway: when `index.sqlite` was missing (or empty) at startup, every stored
  object and archive was deleted as an orphan. The gateway now refuses to
  start and deletes nothing when the index refers to none of the files
  present.
- Gateway: an `x-amz-checksum-*` value of an unsupported algorithm was
  silently ignored. `crc64nvme` and `sha1` are now verified like `crc32`,
  `crc32c` and `sha256`, and any other algorithm is refused with
  `400 InvalidRequest`.
- `tomoz-nnunet convert`: a dataset with unsupported voxels (int32 as well as
  floating point) was partly converted and reported as "floating-point". All
  headers are now checked first, every file that cannot be converted is
  listed with its reason, and nothing is written (`UnsupportedDatasetError`).
- `tomoz.nifti`: a header whose `bitpix` contradicts its `datatype` is
  rejected.
- `tomoz dicom unpack`: the path given to a duplicate name
  (`instance-NNNNNN-<name>`) could itself be the name of another instance,
  which was then overwritten; every instance now gets a distinct path.
  Instance names longer than 64 KiB are cut on a character boundary; they
  could be cut inside a multi-byte character, which came back as U+FFFD.

### Changed

- Gateway: request bodies share a memory budget
  (`limits.max_request_buffer_bytes`, 8 GiB); a request waits for its
  declared length to be available before its body is read. Compaction frees
  the raw objects once packed and verifies the archive one stack and a few
  objects at a time, instead of holding the raw objects and a restored copy of
  all of them together (peak memory 28 % lower than 0.3.0, 71 % lower than
  0.2, on a 200-slice 512×512 series).
- `tomoz dicom unpack` and `verify`, and the verification of `dicom pack`,
  hold one decoded stack and a few restored files at a time
  (`Archive::restore_each`, `Archive::verify`), and rebuild the files of a
  stack in parallel: on three 200-slice 512×512 CT series, `verify` and
  `unpack` use 73 % less memory and run 8–9 % faster than in 0.3.0, and
  `pack` uses half the memory.
- Builds for Arm align loops to 32 bytes (`.cargo/config.toml`), so that the
  speed of the network kernels no longer moves by about 1 % with the
  placement of unrelated code. The binary is 1.7 % larger.
- The worker thread pools of the codec are created once per thread count and
  reused, instead of once per call.
- Gateway health checks reuse a success for one second.
- Lab: `train` selects the checkpoint and estimates the priors on one half of
  the held-out samples and reports the validation figure on the other half.
  `tomoz-lab profiles` writes `eval/tz1/profiles.csv`, which reproduces the
  TCIA figures of every profile byte for byte.

### Added

- Conformance cases and golden prediction vectors for the `fast` and `max`
  profiles, and kernel tests at the widths and batch sizes of the shipped
  networks (up to 256 units, batches across the 64-sample tile).

## [0.3.0] - 2026-12-13

### Added

- Built-in predictor profiles (`fast`, `balanced`, `max`) across `tomoz-codec`
  (`Profile`, `EncodeOptions::with_profile`, `ModelSet::for_profile`,
  `ModelSet::builtin_registry`), `tomoz` CLI (`--profile`), `tomoz-gateway`
  (`compaction.profile`), Python (`profile=` on `encode`, `pack_dicom`,
  `builtin_models`) and WebAssembly/JS (`tomoz_encode_with_profile`,
  `encode(..., { profile })`). All profiles write standard `TMZ1` v1
  containers decoded automatically by every decoder since 0.3 (0.1 and 0.2
  ship only the `balanced` models, so they read only `balanced` containers);
  `balanced` remains the default and stays 100 % bit-identical to v0.1/v0.2.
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
