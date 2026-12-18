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
| **Tomoz `max`** *(TMZ2)* | **4.10** | **5.00** | **3.20** | **4.75** | 11.1 / 11.7 · 27.4 / 30.5 MB/s |
| **Tomoz `balanced`** *(TMZ2, default)* | **4.14** | **5.03** | **3.21** | **4.76** | 18.6 / 20.5 · 43.8 / 52.8 MB/s |
| **Tomoz `fast`** *(TMZ2)* | 4.28 | 5.14 | 3.29 | 4.80 | 28.5 / 33.7 · 65.7 / 85.6 MB/s |
| **Tomoz `turbo`** *(TMZ2)* | 4.41 | 5.31 | 3.40 | 4.82 | **61.2 / 90.0 · 120 / 208 MB/s** |
| JPEG-XL, effort 7 | 4.37 · −5.1 % (`max` −6.2 %) | 5.20 · −3.7 % (−4.5 %) | 3.60 · −10.9 % (−11.4 %) | 4.79 · −0.3 % | 3.4 / 25.7 MB/s (1T) |
| JPEG-LS | 4.59 · −9.9 % (`turbo` −3.9 %) | 5.60 · −11.8 % (−6.7 %) | 4.07 · −23.2 % (−18.3 %) | 4.83 · −1.8 % (`turbo` −0.2 %) | 136 / 162 MB/s (1T) |
| JPEG 2000 (reversible) | 4.74 · −12.6 % (−13.6 %) | 5.64 · −12.0 % (−12.8 %) | 4.21 · −25.1 % (−25.5 %) | 4.88 · −2.2 % | 22.3 / 25.2 MB/s (1T) |
| HTJ2K | 5.06 · −18.3 % (−19.2 %) | 5.93 · −16.4 % (−17.2 %) | 4.40 · −28.3 % (−28.7 %) | 5.08 · −7.0 % | 142 / 292 MB/s (1T) |

Since Tomoz 0.5, all four built-in profiles (`turbo`, `fast`, `balanced` and
`max`) write enhanced **`TMZ2`** containers by default (4-way interleaved
10-bit rANS + 64-bit raw bypass bitbuffer + 4-strip column parallelism with
causal strip-boundary seeding and 32-context sub-pixel ZigZag sign folding),
strictly beating legacy `TMZ1` on **every** modality and cohort while decoding
11–32 % faster (`--v1` / `version=1` remains supported for 100 % bit-identical
`TMZ1` v0.1–v0.4 containers, and decoders read `TMZ1`, v0.4 `TMZ2` and v0.5
`TMZ2` transparently). On Arm Neoverse-N1 (6-volume speed subset), default
`balanced` reaches 18.6 / 20.5 MB/s per core (43.8 / 52.8 MB/s on 4 cores),
`fast` decodes at 33.7 MB/s on 1 core (faster than JPEG-XL e7's 25.7 MB/s) and
85.6 MB/s on 4 cores, `max` breaks under **4.10 bps** on CT and CHAOS and under
**5.00 bps** on MR while beating JPEG-XL e7 on **95/102** clinical series
(including 43/45 on 8 mm MosMedData), and `turbo` reaches **90.0 MB/s (1T) /
207.9 MB/s (4T)** decode (51 ms per 8-slice CT slab; up to 247 MB/s on PET and
267 MB/s on 2-D) while staying 8.0 % smaller than JPEG-LS on TCIA volumes,
0.2 % smaller than JPEG-LS on 2-D images (6/10) and 14.8 % smaller than HTJ2K
(102/102). `TMZ2` also provides native lossless RGB coding via reversible
integer **YCoCg-R** lifting (1–15 bit; direct planes for 16-bit) across the
codec, DICOM archives (`TMZD` v2), gateway, Python and WebAssembly. Peak CLI
memory is near 1× raw volume size (95.2–99.0 MiB on an 83.9 MB CT). The TCIA
figures of all four profiles are reproduced byte for byte by
`eval/tz1/profiles.csv`; the CHAOS, MosMedData and JPEG-XL e9 figures come from
the paper's extended evaluation. Real DICOM series held out from training,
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
tomoz encode ct.npy                            # → ct.npy.tmz (balanced TMZ2)
tomoz --profile turbo encode ct.npy            # → TMZ2, 200+ MB/s decode on 4 cores
tomoz --profile fast encode ct.npy             # → TMZ2 neural, ~86 MB/s decode
tomoz --profile max encode ct.npy              # → maximum compression (TMZ2)
tomoz --v1 encode ct.npy                       # → legacy TMZ1 (v0.1–v0.4 compatible)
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
  JPEG-XL (`max` averages 4.75 and `balanced` 4.76 vs JPEG-XL e7's 4.79 bps);
  its largest advantage is on 3-D volumes.
- Maximum-compression neural profiles (`balanced` 19–21 MB/s 1T / 44–53 MB/s
  4T, `max` 11–12 / 27–30 MB/s) decode slower than HTJ2K; use `--profile fast`
  (34 / 86 MB/s) or `--profile turbo` (90 / 208 MB/s) when interactive viewing
  or fast preprocessing dominates, and keep Blosc2 `.b2nd` for random `float32`
  GPU training patches.
- The gateway is a single node; it is not a distributed object store.

## Licence and data

Apache-2.0. The built-in models were trained on public collections of The
Cancer Imaging Archive under CC BY licences; see [NOTICE](NOTICE) for
attribution. No image data is distributed with Tomoz.
