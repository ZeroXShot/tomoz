<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/wordmark-carbon.svg">
    <img src="docs/images/wordmark-paper.svg" alt="Tomoz" width="280">
  </picture>
</p>

<p align="center">
  <b>Learned, deterministic lossless compression for medical image volumes.</b><br>
  Byte-exact DICOM archives · an S3 gateway that compacts PACS storage in the background ·
  nnU-Net v2 integration · Rust, Python and WebAssembly
</p>

<p align="center">
  <a href="https://github.com/ZeroXShot/tomoz/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ZeroXShot/tomoz/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1d1b16"></a>
</p>

---

Medical images must be kept losslessly for years, and CT, MR and PET series
are volumes whose slices are strongly correlated. The lossless codecs used in
DICOM (JPEG-LS, JPEG 2000, HTJ2K, JPEG-XL) code each slice on its own.
Learned codecs do much better in papers, but are built around GPUs and floating
point, so their output depends on the hardware — unusable for an archive that
must decode identically in ten years.

Tomoz predicts every voxel from its 3-D neighbourhood with a small **integer**
neural network and codes the residual with adaptive range coding. It runs on
CPUs (SIMD on x86-64, AArch64 and WebAssembly), decodes any slice without the
rest of the series, and produces **the same bytes on every platform** —
pinned by conformance hashes in CI.

<p align="center"><img src="docs/images/architecture.svg" alt="Tomoz architecture: S3 clients write through the gateway, which compacts quiet series into archives coded by the codec stack; Python, CLI and WebAssembly use the codec directly; the lab trains the built-in models on public data." width="100%"></p>

## Results

On 37 held-out series from 12 public collections that the models never saw
in training — other sites, and vendors (Philips, Fujifilm) and a PET tracer
absent from the training data — every codec verified lossless on every
series. Mean bits per voxel, and how much smaller Tomoz is (mean over
series, 95 % bootstrap interval):

| | CT · 12 series | MR · 9 | PET · 6 | 2-D · 10 | Encode / Decode (1T · 4T) |
|---|---|---|---|---|---|
| **Tomoz `max`** *(TMZ1)* | **4.12** | **5.01** | **3.21** | **4.76** | 10.5 / 10.6 · 26.1 / 27.4 MB/s |
| **Tomoz `balanced`** *(TMZ1, default)* | **4.17** | **5.05** | **3.22** | 4.77 | 17.0 / 17.2 · 41.0 / 44.6 MB/s |
| **Tomoz `balanced`** *(TMZ2)* | **4.15** | **5.05** | 3.23 | **4.76** | 19.0 / 20.8 · 44.4 / 53.7 MB/s |
| **Tomoz `fast`** *(TMZ2)* | 4.29 | 5.15 | 3.30 | 4.80 | 29.3 / 34.2 · 67.2 / 87.3 MB/s |
| **Tomoz `turbo`** *(TMZ2)* | 4.41 | 5.31 | 3.40 | 4.88 | **64.1 / 90.5 · 123 / 208 MB/s** |
| JPEG-XL, effort 7 | 4.37 · −4.6 % (`max` −5.6 %) | 5.20 · −3.5 % (−4.3 %) | 3.60 · −10.8 % (−11.4 %) | 4.79 | 3.4 / 25.7 MB/s (1T) |
| JPEG-LS | 4.59 · −9.4 % (`turbo` −3.9 %) | 5.60 · −11.5 % (−5.2 %) | 4.07 · −23.2 % (−16.5 %) | 4.83 | 136 / 162 MB/s (1T) |
| JPEG 2000 (reversible) | 4.74 · −12.1 % (−13.1 %) | 5.64 · −11.8 % (−12.6 %) | 4.21 · −25.0 % (−25.5 %) | 4.88 | 22.3 / 25.2 MB/s (1T) |
| HTJ2K | 5.06 · −17.9 % (−18.8 %) | 5.93 · −16.2 % (−17.0 %) | 4.40 · −28.2 % (−28.6 %) | 5.08 | 142 / 292 MB/s (1T) |

Four built-in profiles span archival density to interactive viewing:
`fast`, `balanced` and `max` write standard `TMZ1` v1 containers (with
`balanced` 100 % bit-identical to v0.1–v0.3), while `TMZ2` v2 (`--v2` or
`--profile turbo`) replaces serial adaptive range coding with 4-way interleaved
10-bit rANS + 64-bit bypass bitbuffer + 4-strip column parallelism. On Arm
Neoverse-N1 (6-volume speed subset), `balanced` v1 reaches 17.0 / 17.2 MB/s per
core (41–45 MB/s on 4 cores; up to 49–54 MB/s on CT), `fast` v2 decodes at
34.2 MB/s on 1 core (faster than JPEG-XL e7's 25.7 MB/s) and 87.3 MB/s on 4
cores, and `turbo` v2 reaches **90.5 MB/s (1T) / 208.2 MB/s (4T)** decode
(51 ms per 8-slice CT slab, **123 / 208 MB/s** 4T; up to **265 MB/s** on PET
and **275 MB/s** on 2-D) while staying 8.0 % smaller than JPEG-LS and 14.8 %
smaller than HTJ2K across the 27 TCIA volumes — and even smaller than JPEG-XL
e7/e9 on PET and CHAOS. `TMZ2` also adds native lossless RGB coding via
reversible integer **YCoCg-R** lifting (1–15 bit; direct planes for 16-bit) across
the codec, DICOM archives (`TMZD` v2), gateway, Python and WebAssembly. Peak
CLI memory is near 1× raw volume size (94.5–95.2 MiB on an 83.9 MB CT). The
TCIA figures of `fast`/`balanced`/`max` (v1) are reproduced byte for byte by
`eval/tz1/profiles.csv`; the CHAOS, MosMedData and JPEG-XL e9 figures come
from the paper's extended evaluation. Real DICOM series held out from training,
packed as archives: LIDC-IDRI CT, 107.9 MB → 46.1 MB and 107.4 MB → 41.3 MB,
every file restored byte for byte. [Full results and protocol](docs/evaluation.md).

## What is in the box

| | |
|---|---|
| **Codec** (`tomoz-codec`) | `.tmz` volume container: tiles for parallelism and random access, CRC-32C per tile, SHA-256 per volume, models named by content hash |
| **DICOM archives** (`tomoz-archive`) | A series in one `.tmzd` file, every DICOM file restored byte for byte (headers, padding, private tags, odd bit layouts) |
| **S3 gateway** (`tomoz serve`) | Point Orthanc, dcm4chee or any S3 client at it; it stores uploads, compacts quiet series into archives after verifying them, and serves the original bytes |
| **CLI** (`tomoz`) | Encode/decode `.npy` and NIfTI, pack/unpack DICOM, benchmark |
| **Python** (`pip install tomoz`) | NumPy in, NumPy out; DICOM archives; NIfTI-1 bridge and `TomozIO` reader/writer for [nnU-Net v2](docs/nnunet.md); abi3 wheels for Linux, macOS and Windows |
| **JavaScript** (`npm install @zeroxshot/tomoz`) | WebAssembly build for browsers and Node.js, and a [viewer](crates/tomoz-wasm/js/demo/) that opens `.tmz`, `.dcm` (files or folders), `.nii`/`.nii.gz` and `.npy` (grayscale & RGB) directly in the page |
| **Lab** (`lab/`) | Public TCIA datasets pinned by hash, quantisation-aware training, golden vectors, the benchmark |

## Quick start

**Command line** (Rust 1.98+, or a binary from the [releases](https://github.com/ZeroXShot/tomoz/releases)):

```sh
cargo install tomoz-cli
tomoz encode ct.npy                            # → ct.npy.tmz (balanced TMZ1)
tomoz --profile turbo encode ct.npy            # → TMZ2, 200+ MB/s decode on 4 cores
tomoz --profile fast --v2 encode ct.npy        # → TMZ2 neural, ~87 MB/s decode
tomoz --profile max encode ct.npy              # → maximum compression
tomoz decode ct.npy.tmz -o back.npy
tomoz dicom pack series/ -o series.tmzd        # grayscale & lossless RGB (YCoCg-R)
tomoz dicom unpack series.tmzd -o restored/    # identical files
```

**Python** (`pip install tomoz`):

```python
import numpy as np, tomoz

volume = np.load("ct.npy")                  # (slices, rows, columns), int16/uint16/uint8/int8
data = tomoz.encode(volume)
assert np.array_equal(tomoz.decode(data), volume)
slab = tomoz.decode_slices(data, 40, 42)    # random access without decoding the rest
print(tomoz.info(data)["bits_per_sample"])
```

**Browser / Node.js** (`npm install @zeroxshot/tomoz`):

```js
import { load } from "@zeroxshot/tomoz";
const tomoz = await load();
const { depth, height, width, data } = tomoz.decode(bytes, { slices: [40, 42] });
```

**S3 gateway** with Orthanc storing through it:

```sh
cd examples/orthanc
./init.sh                  # random credentials, never committed
docker compose up -d --build
```

See [examples/orthanc](examples/orthanc/README.md) and the
[gateway documentation](docs/gateway.md).

**nnU-Net v2** replacing `.nii.gz` in `nnUNet_raw` (while keeping Blosc2
`.b2nd` for preprocessed GPU training):

```sh
pip install tomoz
python -m tomoz.nnunet install
python -m tomoz.nnunet convert "$nnUNet_raw/Dataset001_Task" \
  --out "$nnUNet_raw/Dataset002_Task_TMZ"
nnUNetv2_plan_and_preprocess -d 2 --verify_dataset_integrity
```

See [examples/nnunet](examples/nnunet/README.md) and the
[nnU-Net v2 integration guide](docs/nnunet.md).

## How it works

```text
 neighbours ──▶ reference r, activity a ──▶ (v − r)/a, companded to 8 bits
 (rows above, 2 previous slices)                    │
                                                    ▼
                        integer MLP 30-48-48-6 (12 inputs for 2-D)
                                                    │
 left neighbours W, WW, WWW ──▶ exact linear head ◀─┘
                                     │
                     mean (1/16 units), log-scale
                                     │
 flat region? ─ yes ▶ 1 adaptive bit │ no ▶ token (adaptive, 16 symbols, context = scale)
                                     ▼      + bypass low bits + adaptive sign
                          range coder, per tile
```

- **Integer network, exact everywhere.** 8-bit weights and activations,
  32-bit accumulators; the model loader proves no accumulator can overflow,
  so NEON, dot-product, AVX2 and WebAssembly SIMD kernels compute exactly the
  scalar result. Quantisation costs about 1 % ([ADR 0001](docs/decisions/0001-integer-network.md)).
- **Relative context.** The network sees neighbours relative to a reference
  prediction and scaled by local activity, never absolute intensities, so
  one pair of models covers CT, MR, PET and radiography from scanners it has
  never seen ([ADR 0003](docs/decisions/0003-relative-inputs.md)).
- **Hybrid coding.** The network predicts a mean and a scale; adaptive
  classical models code the residual and absorb distribution shift
  ([ADR 0004](docs/decisions/0004-hybrid-coding.md)).
- **Tiles.** Independent slabs × stripes give parallelism and random access
  for ≤ 0.2 % of size; inter-slice prediction is worth 3.5–9 %
  ([ADR 0002](docs/decisions/0002-tiles.md)).

The complete bitstream is specified in [docs/format.md](docs/format.md).

## Correctness and robustness

- **Conformance:** fixed inputs must produce exactly the pinned container
  bytes — natively with every SIMD kernel and the scalar one, in WebAssembly
  with and without SIMD, on Linux, macOS and Windows.
- **Golden vectors:** the Rust codec and the Python training code predict the
  same integers for every sample.
- **Integrity:** CRC-32C per tile and header, SHA-256 per volume and per DICOM
  file, verified on every decode; the gateway restores and checks every
  object before it drops a raw copy.
- **Fuzzing:** every parser of untrusted input (containers, archives, DICOM,
  models, S3 requests) and the pack/restore round trip have fuzz targets;
  they found and fixed an integer overflow in header validation and a lax
  token parser before release.
- **Concurrency:** the gateway's index is the single source of truth with
  atomic file writes; stress tests race readers against overwrites and
  compaction.

## Reproducing the results

Everything comes from public data and the code in this repository:

```sh
cd lab
uv sync --extra train --extra baselines
uv run tomoz-lab fetch --manifest manifests/tz1.json --out ../data/tz1   # ~1 h, 2.7 GB
uv run tomoz-lab train --data ../data/tz1 --out models --threads 3       # ~35 min on 3 cores
uv run tomoz-lab eval --data ../data/tz1 --out ../eval/tz1               # built-in models
```

Methodology and full results: [docs/evaluation.md](docs/evaluation.md).

## Repository

```text
crates/
  tomoz-entropy   range coder and adaptive models (no_std)
  tomoz-nn        integer MLP runtime and SIMD kernels
  tomoz-codec     volume codec, container, built-in models
  tomoz-dicom     DICOM parser and pixel layouts
  tomoz-archive   byte-exact DICOM archives
  tomoz-gateway   S3-compatible server with compaction
  tomoz-cli       the `tomoz` command
  tomoz-python    Python bindings (PyO3)
  tomoz-wasm      WebAssembly build, JavaScript API and viewer
lab/              datasets, training, evaluation (Python)
fuzz/             fuzz targets (cargo fuzz)
docs/             architecture, format, gateway, nnunet, evaluation, decisions
examples/         Orthanc + Tomoz (Docker Compose), nnU-Net v2 dataset workflow
eval/             published evaluation results
```

## Documentation

[Architecture](docs/architecture.md) ·
[Format specification](docs/format.md) ·
[S3 gateway](docs/gateway.md) ·
[nnU-Net v2](docs/nnunet.md) ·
[Evaluation](docs/evaluation.md) ·
[Design decisions](docs/decisions/README.md) ·
[Security](SECURITY.md) ·
[Contributing](CONTRIBUTING.md)

## Limitations

- Lossless only, and for native (uncompressed) 1–16-bit grayscale or unsigned
  RGB pixel data; already-compressed DICOM transfer syntaxes (e.g. JPEG-LS,
  JPEG 2000) and non-RGB colour spaces are stored verbatim with zstd.
- On single 2-D images (radiographs, mammograms) Tomoz is closely matched with
  JPEG-XL (`balanced` v2 / `max` v1 average 4.76 vs 4.79 bps); its largest
  advantage is on 3-D volumes.
- Maximum-compression neural profiles (`balanced` 17–21 MB/s 1T / 45–54 MB/s
  4T, `max` 11 / 27 MB/s) decode slower than HTJ2K; use `--profile fast --v2`
  (34 / 87 MB/s) or `--profile turbo` (90 / 208 MB/s) when interactive viewing
  or fast preprocessing dominates, and keep Blosc2 `.b2nd` for random `float32`
  GPU training patches.
- The gateway is a single node; it is not a distributed object store.

## Licence and data

Apache-2.0. The built-in models were trained on public collections of The
Cancer Imaging Archive under CC BY licences; see [NOTICE](NOTICE) for
attribution. No image data is distributed with Tomoz.
