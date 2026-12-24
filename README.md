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
| **Tomoz `max`** *(TMZ3)* | **3.97** | **4.75** | **3.09** | **4.65** | 11.9 / 12.5 · 35.3 / 35.7 MB/s |
| **Tomoz `balanced`** *(TMZ3, default)* | **4.00** | **4.77** | **3.10** | **4.64** | 22.0 / 23.7 · 64.3 / 66.0 MB/s |
| **Tomoz `fast`** *(TMZ3)* | 4.08 | 4.83 | 3.14 | 4.66 | 38.3 / 43.3 · 105 / 113 MB/s |
| **Tomoz `turbo`** *(TMZ2)* | 4.41 | 5.31 | 3.40 | 4.82 | **70.8 / 88.9 · 184 / 211 MB/s** |
| JPEG-XL, effort 7 | 4.37 · −8.5 % (`max` −9.1 %) | 5.20 · −8.9 % (−9.3 %) | 3.60 · −14.7 % (−14.7 %) | 4.79 · −3.1 % | 3.4 / 25.7 MB/s (1T) |
| JPEG-LS | 4.59 · −13.2 % (`turbo` −3.9 %) | 5.60 · −16.5 % (−6.7 %) | 4.07 · −26.4 % (−18.3 %) | 4.83 · −4.6 % (`turbo` −0.2 %) | 136 / 162 MB/s (1T) |
| JPEG 2000 (reversible) | 4.74 · −15.8 % (−16.3 %) | 5.64 · −16.7 % (−17.0 %) | 4.21 · −28.2 % (−28.3 %) | 4.88 · −4.9 % | 22.3 / 25.2 MB/s (1T) |
| HTJ2K | 5.06 · −21.2 % (−21.7 %) | 5.93 · −20.9 % (−21.2 %) | 4.40 · −31.2 % (−31.3 %) | 5.08 · −9.6 % | 142 / 292 MB/s (1T) |

Percentages are how much smaller `balanced` is (in brackets, the profile named
in the first column of the row). The speeds of Tomoz are means of six series on
an Arm Neoverse-N1; those of the other codecs were measured before on another
six.

Since Tomoz 0.6 the neural profiles write **`TMZ3`** containers: the network sees
where its own predictions have been failing, and the encoder moves its output
layer to suit each tile, which costs decoders nothing
([ADR 0007](docs/decisions/0007-adapted-networks.md)). Over 0.5 every one of the 37
series shrinks with each of the three profiles, by 3.5–4.6 % on average, while
they encode and decode 14–37 % faster on one core. All three are smaller than
JPEG-XL e7 on all 37 series, and also on the 65 of two public CT benchmarks (CHAOS
and MosMedData), where `balanced` beats JPEG-XL e9 on every one. `turbo` still writes `TMZ2`, with the same bytes as
0.5. The command line tool no longer holds the volume in memory: at most 36 MiB to
encode and 24 MiB to decode an 83.9 MB CT, 56 and 34 MiB for one of 180 MB. `TMZ1` and `TMZ2` can still be
written (`--v1`, `--v2`), bit for bit as before, and every earlier container
decodes; **versions before 0.6 cannot read `TMZ3`**. `TMZ2` and `TMZ3` also code
lossless RGB through reversible integer **YCoCg-R** lifting. The sizes are
reproduced byte for byte by `eval/tz1/profiles.csv`. Real DICOM series held out
from training, packed as archives by Tomoz 0.5: LIDC-IDRI CT, 107.9 MB → 46.1 MB and 107.4 MB → 41.3 MB,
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
tomoz encode ct.npy                            # → ct.npy.tmz (balanced TMZ3)
tomoz --profile turbo encode ct.npy            # → TMZ2, 200+ MB/s decode on 4 cores
tomoz --profile fast encode ct.npy             # → TMZ3, ~110 MB/s decode on 4 cores
tomoz --profile max encode ct.npy              # → maximum compression (TMZ3)
tomoz --v2 encode ct.npy                       # → TMZ2, which Tomoz 0.5 reads
tomoz --v1 encode ct.npy                       # → TMZ1, which every version reads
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
                        integer MLP 32-48-48-8, moved per tile    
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
uv run tomoz-lab train-tz2 --data ../data/tz1 --out models --threads 2   # 48-48; see the models' README
uv run tomoz-lab profiles --data ../data/tz1 --out ../eval/tz1/profiles.csv   # every built-in profile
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
  JPEG-XL (`balanced` averages 4.64 bps vs 4.79 for JPEG-XL e7, 3.1 % less); its
  largest advantage is on 3-D volumes.
- Maximum-compression neural profiles (`balanced` 24 MB/s 1T / 66 MB/s
  4T, `max` 13 / 36 MB/s) decode slower than HTJ2K; use `--profile fast`
  (43 / 113 MB/s) or `--profile turbo` (89 / 211 MB/s) when interactive viewing
  or fast preprocessing dominates, and keep Blosc2 `.b2nd` for random `float32`
  GPU training patches.
- The gateway is a single node; it is not a distributed object store.

## Licence and data

Apache-2.0. The built-in models were trained on public collections of The
Cancer Imaging Archive under CC BY licences; see [NOTICE](NOTICE) for
attribution. No image data is distributed with Tomoz.
