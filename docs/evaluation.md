# Evaluation

How much smaller does Tomoz make real medical images than the lossless codecs
already used with DICOM, on data its models have never seen, and at what
speed? This page describes the protocol and the results; the raw numbers are
in [`eval/tz1/`](../eval/tz1/) (`results.csv` per volume and codec,
`summary.json`, `summary.md`; `profiles.csv` and `profiles-v2.csv` per volume
and profile).

## Data

The TZ1 manifest ([`lab/manifests/tz1.json`](../lab/manifests/tz1.json))
pins 118 series from public collections of The Cancer Imaging Archive, all
under CC BY licences. Training and test collections are disjoint — different
sites, scanners and protocols ([ADR 0006](decisions/0006-data.md)):

| | Training | Test |
|---|---|---|
| Volumes | 81 (585 M voxels; 40 central slices per volume) | 37 (850 M voxels; whole series) |
| CT | 38 from 10 collections; GE, Siemens, Toshiba | 12 from 6 collections (CPTAC-PDA, Colorectal-Liver-Metastases, LIDC-IDRI, PSMA-PET-CT-Lesions, Spine-Mets-CT-SEG, StageII-Colorectal-CT); GE, **Philips**, Siemens; 94–344 slices, 1.25–5 mm |
| MR | 21 from 6 collections; GE, Siemens | 9 from 3 collections (Prostate-MRI-US-Biopsy, QIN-BREAST, Vestibular-Schwannoma-SEG); **Philips**, Siemens; 20–200 slices |
| PET | 8 from 2 FDG collections; Siemens | 6 from 2 collections (ACRIN-NSCLC-FDG-PET, PSMA-PET-CT-Lesions: **another tracer**); CPS, GE, Siemens; 128–452 slices |
| Radiography | 8 (CR, DX; Carestream) | 6 (COVID-19-AR; **Fujifilm** CR, **Philips** DX, 10–15 bits) |
| Mammography | 6 (CBIS-DDSM, digitised film, 16 bits) | 4 (CMMD, digital, 8 bits; 2–4 views per series) |

Vendors in bold never appear in training. Samples are the stored values
(no rescale), so every codec sees exactly the bytes a DICOM file holds.

## Protocol

- **Codecs.** Tomoz with its built-in models, single-threaded (`tomoz`) and
  on all cores (`tomoz-mt`, same bytes). Baselines through
  [imagecodecs](https://github.com/cgohlke/imagecodecs) 2026.8.16:
  JPEG-LS (CharLS, lossless), JPEG 2000 (OpenJPEG, reversible 5/3), HTJ2K
  (reversible), JPEG-XL (libjxl, lossless, efforts 3 and 7) and zstd level 19
  on the raw samples. The 2-D codecs code each slice as an image; their sizes
  are summed over slices.
- **Projection images.** A radiography or mammography "volume" is a stack of
  different views, so Tomoz codes it one tile per image (no inter-image
  prediction), exactly as its DICOM archives do.
- **Losslessness.** Every decoded volume is compared with the original; any
  mismatch is recorded. There were none, for any codec.
- **Size.** Bits per sample = 8 × compressed bytes / samples, per volume.
  Group values are means over volumes.
- **Savings.** For each volume, `1 − tomoz_bytes / baseline_bytes`; the
  table reports the mean over volumes (each volume counts once, whatever its
  size), a 95 % bootstrap confidence interval (10,000 resamples of volumes)
  and on how many volumes Tomoz was smaller.
- **Speed.** Raw megabytes (1 byte per sample for ≤ 8-bit images, 2 bytes
  for 9–16-bit images) per second of wall time, on an Arm Neoverse-N1 server
  (4 cores, shared with other services, run at low priority), one thread per
  codec unless stated. (The archived `eval/tz1/summary.md` snapshot from v0.1
  counted 8-bit CMMD mammograms at 2 bytes/sample; `evaluate.py` now uses
  actual sample width.) Tomoz uses the AArch64 dot-product kernel. Baselines
  see the samples shifted to start at zero, as Tomoz does; Tomoz additionally
  applies histogram packing when fewer than 75 % of the shifted span is used.

## Results of `TMZ3`

The `fast`, `balanced` and `max` profiles write `TMZ3` containers since Tomoz
0.6, with networks of the TZ2 family trained on the same 81 volumes as before.
These are the 37 test series, coded once with the final networks; none of them
took part in a choice. Every container was decoded and compared. Mean bits per
sample, with `TMZ2` (0.5) before the arrow:

| Profile | CT (12) | MR (9) | PET (6) | 2-D (10) | All (37) | Mean change | Series that shrink | Least and most |
|---|---|---|---|---|---|---|---|---|
| `fast` | 4.278 → **4.083** | 5.135 → **4.829** | 3.286 → **3.138** | 4.800 → **4.664** | 4.467 → **4.268** | −4.6 % [−5.3, −3.9] | 37/37 | −2.2 % … −9.6 % |
| `balanced` | 4.143 → **3.997** | 5.034 → **4.767** | 3.213 → **3.099** | 4.758 → **4.644** | 4.375 → **4.214** | −3.9 % [−4.6, −3.3] | 37/37 | −1.8 % … −9.5 % |
| `max` | 4.097 → **3.974** | 4.995 → **4.753** | 3.200 → **3.092** | 4.749 → **4.651** | 4.346 → **4.203** | −3.5 % [−4.1, −3.0] | 37/37 | −1.5 % … −8.9 % |
| `turbo` | 4.411 | 5.309 | 3.399 | 4.823 | – | same bytes | – | – |

The new `balanced` is smaller than the former `max` on all 37 series (−3.2 %),
and the new `fast` than the former `balanced` on 36 (−2.5 %). On 2-D images
`max` gains nothing over `balanced`.

Mean saving over the classical codecs, its 95 % interval and on how many series
Tomoz is smaller:

| | CT (12) | MR (9) | PET (6) | 2-D (10) | All (37) |
|---|---|---|---|---|---|
| `fast` over JPEG-XL e7 | 6.6 % [5.0, 8.4] · 12 | 7.7 % [5.0, 10.3] · 9 | 13.3 % [10.0, 17.2] · 6 | 2.3 % [1.7, 3.0] · 10 | 6.8 % [5.3, 8.4] · 37 |
| `balanced` over JPEG-XL e7 | 8.5 % [6.9, 10.4] · 12 | 8.9 % [6.4, 11.6] · 9 | 14.7 % [11.1, 19.3] · 6 | 3.1 % [2.6, 3.6] · 10 | 8.2 % [6.6, 9.8] · 37 |
| `max` over JPEG-XL e7 | 9.1 % [7.5, 10.9] · 12 | 9.3 % [6.7, 12.1] · 9 | 14.7 % [11.3, 19.1] · 6 | 3.0 % [2.5, 3.5] · 10 | 8.4 % [6.9, 10.2] · 37 |
| `balanced` over JPEG-LS | 13.2 % [11.2, 15.3] · 12 | 16.5 % [11.1, 22.6] · 9 | 26.4 % [21.7, 32.3] · 6 | 4.6 % [3.4, 5.8] · 10 | 13.8 % [11.0, 16.8] · 37 |
| `balanced` over JPEG 2000 | 15.8 % [13.5, 18.3] · 12 | 16.7 % [12.7, 20.7] · 9 | 28.2 % [24.2, 33.7] · 6 | 4.9 % [4.2, 6.1] · 10 | 15.1 % [12.3, 18.0] · 37 |
| `balanced` over HTJ2K | 21.2 % [18.9, 23.7] · 12 | 20.9 % [16.9, 24.9] · 9 | 31.2 % [27.1, 36.5] · 6 | 9.6 % [8.3, 11.2] · 10 | 19.6 % [16.9, 22.4] · 37 |

**Speed**, encoding / decoding in MB/s (2 bytes per sample), 0.5.0 before the
arrow. Means of six test series (`ct-stageii-colorectal-ct-0ee4c387`,
`mr-prostate-mri-us-biopsy-0012f287`, `mr-qin-breast-00c21a2d`,
`pt-psma-pet-ct-lesions-00dbf2c2`, `dx-covid-19-ar-00544d3d` and
`mg-cmmd-00548254`), medians of 3 runs (5 with four threads) in which both
versions took turns, on a Neoverse-N1 with 4 cores. They are not the series of
the table of 0.5 further down.

| Profile | 1 thread | Gain | 4 threads | Gain |
|---|---|---|---|---|
| `turbo` (`TMZ2`) | 67.9 / 83.6 → 70.8 / 88.9 | +4 % / +7 % | 169 / 201 → 184 / 211 | +9 % / +5 % |
| `fast` (`TMZ3`) | 30.0 / 33.1 → 38.3 / 43.3 | +32 % / +37 % | 77.8 / 89.4 → 105 / 113 | +37 % / +34 % |
| `balanced` (`TMZ3`) | 18.4 / 19.6 → 22.0 / 23.7 | +23 % / +25 % | 52.6 / 55.3 → 64.3 / 66.0 | +24 % / +25 % |
| `max` (`TMZ3`) | 10.6 / 11.0 → 11.9 / 12.5 | +14 % / +16 % | 29.5 / 31.5 → 35.3 / 35.7 | +18 % / +16 % |

Gains are geometric means over the series. The same version measured twice
differs in these means by 0.2 % at most with one thread and 2.6 % with four. Writing `TMZ2`
(`--v2`), whose bytes are those of 0.5.0, gains 21–28 % with `fast` and
`balanced` and 16 % with `max` on one thread.

- **The exception:** `fast` decodes the mammogram, two thirds of which are a flat
  background, 7 % slower than 0.5.0 (4 % with four threads). With `--v2` it
  is 14 % faster, for 2.7 % more bytes.
- **WebAssembly** (Node.js, a CT and an MR series): `fast` ×1.32 / ×1.38,
  `balanced` ×1.77 / ×1.83, `max` ×2.04 / ×2.08.
- **x86-64** was not timed, for lack of a machine. Instructions per sample,
  counted in an emulator with AVX2, encoding / decoding: `fast` 1100 / 1057 →
  756 / 769, `balanced` 2073 / 2029 → 1729 / 1739, `max` 4119 / 4075 → 3773 /
  3785. `turbo` executes more, 322 / 270 → 342 / 299: it computes what it used
  to guess with branches, which is faster on the Neoverse-N1 and remains to
  be checked on x86-64.
- **Peak memory** of the command line tool on an 83.9 MB CT
  (`ct-cptac-pda-00d2a916`), which now reads and writes files piece by piece:
  `turbo` 98.4 / 94.7 → **30.3 / 21.9 MiB** with one thread and 103.9 / 98.0 →
  30.3 / 22.0 with four; `balanced` 98.3 / 94.6 → **35.8 / 23.5 MiB** and 106.1 /
  99.9 → 35.2 / 23.4. It still grows somewhat with the volume: 56 / 34 MiB for a
  CT of 180 MB with `balanced` and four threads.
- **Random access:** 8 slices of a 139-slice CT coded in slabs of 8 take 48 ms
  with `turbo`, 95 ms with `fast`, 188 ms with `balanced` and 373 ms with `max`
  on one core.

**Other cohorts.** The 20 CT series of the CHAOS test set and the 45 studies of
MosMedData CT-3 (8 mm between slices), which played no part in the design
either. Mean bits per sample with `TMZ2` → `TMZ3`, and mean saving of `TMZ3`,
with its 95 % interval and the number of series that are smaller:

| | CHAOS | over `TMZ2` | over JPEG-XL e7 | over JPEG-XL e9 |
|---|---|---|---|---|
| `fast` | 4.309 → **4.056** | 6.0 % · 20/20 | 11.0 % [9.7, 12.2] · 20/20 | 9.6 % [8.4, 10.7] · 20/20 |
| `balanced` | 4.136 → **3.931** | 5.0 % · 20/20 | 13.6 % [11.9, 15.3] · 20/20 | 12.2 % [10.7, 13.7] · 20/20 |
| `max` | 4.097 → **3.955** | 3.6 % · 19/20 | 13.2 % [11.7, 14.6] · 20/20 | 11.8 % [10.5, 13.1] · 20/20 |

| | MosMedData | over `TMZ2` | over JPEG-XL e7 | over JPEG-XL e9 |
|---|---|---|---|---|
| `fast` | 4.837 → **4.642** | 4.1 % · 45/45 | 1.5 % [1.4, 1.7] · 45/45 | 0.6 % [0.5, 0.8] · 42/45 |
| `balanced` | 4.735 → **4.579** | 3.3 % · 45/45 | 2.9 % [2.7, 3.0] · 45/45 | 2.0 % [1.9, 2.1] · 45/45 |
| `max` | 4.680 → **4.558** | 2.7 % · 45/45 | 3.3 % [3.2, 3.5] · 45/45 | 2.5 % [2.4, 2.6] · 45/45 |

One of these 195 files grows: a CHAOS series with `max`, by 0.2 %. On CHAOS `max`
is behind `balanced`, as on 2-D images.

**What adapting the network contributes.** Moving the output layer to suit each
tile saves 1.9 % (`fast`) and 1.3 % (`balanced`, `max`) on the 37 TCIA series,
measured with the same networks and coder; the rest of the gain comes from the new
inputs and statistics. With `balanced` it saves up to 6.3 % (a PET series), does
nothing on two series whose tiles are too small to be adapted, and costs 0.005 %
on one.

**RGB.** On the two synthetic images described below, `balanced` goes from 4.71 to
4.42 and from 2.86 to 2.70 bits per sample (JPEG-XL e7: 4.68 and 2.76; JPEG-LS:
4.70 and 2.82).

## Results of 0.1–0.5 (`TMZ1` and `TMZ2`)

Mean bits per sample (lower is better), Tomoz's mean saving and its 95 %
confidence interval:

### Volumes

| Codec | CT (12) | MR (9) | PET (6) |
|---|---|---|---|
| **Tomoz** | **4.166** | **5.052** | **3.218** |
| JPEG-XL e7 | 4.366 · **4.6 %** [3.1, 6.2] · 11/12 | 5.201 · **3.5 %** [0.0, 6.9] · 7/9 | 3.598 · **10.8 %** [7.1, 14.8] · 6/6 |
| JPEG-XL e3 | 4.459 · 6.6 % [5.0, 8.3] · 12/12 | 5.320 · 6.1 % [3.5, 9.0] · 9/9 | 3.792 · 17.2 % [12.6, 23.4] · 6/6 |
| JPEG-LS | 4.592 · 9.4 % [7.7, 11.3] · 12/12 | 5.601 · 11.5 % [5.6, 18.5] · 9/9 | 4.071 · 23.2 % [18.8, 28.6] · 6/6 |
| JPEG 2000 | 4.736 · 12.1 % [10.0, 14.5] · 12/12 | 5.643 · 11.8 % [8.2, 15.7] · 9/9 | 4.209 · 25.0 % [21.9, 29.7] · 6/6 |
| HTJ2K | 5.058 · 17.9 % [15.7, 20.2] · 12/12 | 5.933 · 16.2 % [12.6, 20.3] · 9/9 | 4.399 · 28.2 % [25.1, 32.7] · 6/6 |
| zstd-19 | 6.321 · 34.6 % [31.1, 37.1] · 12/12 | 7.073 · 29.1 % [23.4, 35.1] · 9/9 | 5.095 · 37.8 % [35.1, 41.1] · 6/6 |

### 2-D images

Small groups (`n < 6`) report mean saving and volume counts without bootstrap
intervals:

| Codec | CR (3) | DX (3) | MG (4) |
|---|---|---|---|
| **Tomoz** | 4.384 | 9.942 | 1.185 |
| JPEG-XL e7 | 4.371 · −0.3 % · 1/3 | 10.013 · 0.8 % · 3/3 | 1.183 · −0.2 % · 2/4 |
| JPEG-XL e3 | 4.455 · 1.5 % · 1/3 | 9.894 · −0.4 % · 1/3 | 1.189 · 0.4 % · 3/4 |
| JPEG-LS | 4.569 · 4.0 % · 3/3 | 9.928 · −0.2 % · 1/3 | 1.198 · 1.1 % · 3/4 |
| JPEG 2000 | 4.532 · 3.2 % · 3/3 | 10.124 · 1.7 % · 3/3 | 1.199 · 1.2 % · 4/4 |
| HTJ2K | 4.838 · 9.3 % · 3/3 | 10.421 · 4.7 % · 3/3 | 1.267 · 6.5 % · 4/4 |

### All 37 test series

| Codec | Bits/sample | Tomoz saving | 95 % CI | Tomoz smaller | Encode MB/s | Decode MB/s |
|---|---|---|---|---|---|---|
| **Tomoz `balanced`** (1 thread, v0.1/v0.2 snapshot) | **4.392** | – | – | – | 9.8 | 10.1 |
| Tomoz `balanced` (4 threads, v0.1/v0.2 snapshot) | 4.392 | – | – | – | 25.8 | 27.8 |
| JPEG-XL e7 | 4.559 | 4.1 % | [2.5, 5.8] | 30/37 | 3.3 | 23.9 |
| JPEG-XL e3 | 4.647 | 6.5 % | [4.5, 8.8] | 32/37 | 31.4 | 44.4 |
| JPEG-LS | 4.817 | 10.0 % | [7.2, 13.0] | 34/37 | 109.1 | 130.8 |
| JPEG 2000 | 4.909 | 11.4 % | [8.7, 14.1] | 37/37 | 18.5 | 20.9 |
| HTJ2K | 5.171 | 16.1 % | [13.5, 18.8] | 37/37 | 121.4 | 260.6 |
| zstd-19 | 6.320 | 31.2 % | [28.7, 33.6] | 37/37 | 1.9 | 261.9 |

### Built-in profiles and enhanced `TMZ2` (4-way rANS) across all 102 test series

All neural profiles (`fast`, `balanced`, `max`) are trained on the same 81 TCIA
training volumes, none of which belongs to a test collection; `turbo` uses an
analytical 3-D gradient-blended predictor (with NE-blended MED on 2-D slices)
with no neural weights. In Tomoz 0.5 all four profiles write enhanced
`TMZ2` containers by default, strictly improving mean rate over legacy `TMZ1`
on every modality and cohort while decoding 11–32 % faster. Every round-trip
across all 102 series (37 TCIA, 20 CHAOS CT, 45 MosMedData CT-3) is verified
bit-exact, and all 102 legacy `balanced` (`TMZ1`, `--v1`) containers remain
byte-identical to Tomoz 0.1–0.4. Throughput is measured on the 6-volume speed
subset (Arm Neoverse-N1, 4 cores, `neon-dot` kernel, 3-rep medians, 2
bytes/sample):

| Profile | TCIA CT (12) | MR (9) | PET (6) | 2-D (10) | CHAOS (20) | MosMedData (45, 8 mm) | 1T Enc / Dec | 4T Enc / Dec |
|---|---|---|---|---|---|---|---|---|
| **`turbo`** (`TMZ2`) | 4.411 | 5.309 | 3.399 | 4.823 | 4.449 | 4.991 | **61.2 / 90.0 MB/s** | **119.9 / 207.9 MB/s** |
| **`fast`** (`TMZ2`) | 4.278 | 5.135 | 3.286 | 4.800 | 4.309 | 4.837 | 28.5 / 33.7 MB/s | 65.7 / 85.6 MB/s |
| **`balanced`** (`TMZ1`, legacy ref.) | 4.166 | 5.052 | 3.218 | 4.772 | 4.158 | 4.760 | 17.0 / 17.3 MB/s | 40.7 / 44.1 MB/s |
| **`balanced`** (`TMZ2`, default in 0.5) | 4.143 | 5.035 | 3.213 | 4.758 | 4.136 | 4.735 | 18.6 / 20.5 MB/s | 43.8 / 52.8 MB/s |
| **`max`** (`TMZ2`) | **4.097** | **4.995** | **3.200** | **4.749** | **4.097** | **4.680** (43/45 vs JXL e7) | 11.1 / 11.7 MB/s | 27.4 / 30.5 MB/s |
| JPEG-XL e7 (ref.) | 4.366 | 5.201 | 3.597 | 4.788 | 4.560 | 4.713 | 3.4 / 25.7 MB/s | – |
| JPEG-XL e9 (ref.) | 4.297 | 5.169 | 3.581 | 4.825 | 4.487 | 4.673 | 0.8 / 25.6 MB/s | – |
| JPEG-LS (ref.) | 4.592 | 5.601 | 4.071 | 4.829 | 4.832 | 4.955 | 136.0 / 162.4 MB/s | – |

- **Peak memory:** on an 83.9 MB CT (`ct-cptac-pda-00d2a916`, 160×512×512), CLI
  peak RSS is **99.0 MiB** encode / **95.2 MiB** decode (`balanced` v2, 1T;
  95.5 / 95.1 MiB in `balanced` v1) and **104.5 MiB** / **98.8 MiB** (`turbo`
  v2, 4T).
- **Random access:** decoding one 8-slice slab of a 139-slice CT on 1 core takes
  **246 ms** (`balanced` v2; 302 ms in `balanced` v1) or **51 ms** (`turbo` v2),
  vs 4392 ms / 947 ms for the whole volume.
- **Lossless RGB (`YCoCg-R`, synthetic 8-bit medical-style benchmarks):**
  on a 1×1024×1024×3 H&E-like tile and a 16×512×512×3 endoscopy-like stack,
  `TMZ2 balanced` reaches **4.71 / 2.86 bps** (`max`: 4.71 / **2.80 bps**,
  beating JPEG-LS 2.82 bps on endoscopy; `turbo`: 4.82 / 2.99 bps at 102 /
  92 MB/s decode), beating PNG (5.18 / 3.28 bps) and HTJ2K (5.03 / 3.23 bps)
  and matching JPEG-XL e7 (4.68 / 2.76 bps) at ~11× faster encode.

Across all 102 test volumes, `max` (`TMZ2`) beats JPEG-XL e7 on **95/102**
series (12/12 CT, 8/9 MR, 6/6 PET, 6/10 2-D, 20/20 CHAOS, 43/45 MosMedData),
JPEG-XL e9 on **71/102** series (at 33× faster 4T encode), JPEG-LS on
**101/102**, and JPEG 2000, HTJ2K, FFV1 and zstd-19 on **102/102**. Default
`balanced` (`TMZ2`) beats `balanced` (`TMZ1`) on **93/102** series, JPEG-XL e7
on **25/27** TCIA volumes and **20/20** CHAOS series, and JPEG-LS on
**101/102**. `turbo` beats JPEG-LS on **24/27** TCIA volumes, **20/20** CHAOS
series and **6/10** 2-D images, and beats HTJ2K on all **102/102** series.

## Reading the results

These remarks are about the results of `TMZ1` and `TMZ2`. With `TMZ3` every
neural profile is smaller than JPEG-XL e7 on every test series, 2-D images and
the two small prostate series included.

- **Volumes are where Tomoz wins.** Against the strongest classical codec,
  JPEG-XL at effort 7, Tomoz is 4.6 % smaller on CT, 3.5 % on MR and 10.8 % on
  PET, on scanners, sites and (for PET) a tracer it never saw in training.
  Against the codecs most PACS actually use (JPEG-LS, JPEG 2000), the saving
  is 9–25 %. Coding the same volumes slice by slice with Tomoz's 2-D model
  would cost 3.5–9 % more ([ADR 0002](decisions/0002-tiles.md)): most of the
  gain over 2-D codecs comes from inter-slice prediction.
- **On 2-D images it is on par**, within ±1 % of the best of JPEG-XL and
  JPEG-LS. The TZ1 2-D model is small and trained on few radiographs; this is
  the obvious place for a bigger model.
- **MR is the most variable group** (CI from 0.0 % to 6.9 % against JPEG-XL
  e7). Most of that gain comes from the three QIN-BREAST series (+5.9 % to
  +11.2 %), which are 5.0-mm multi-*b*-value diffusion (`DWI_EPI_MPS_smartTX`)
  and multi-flip-angle T1-map (`multi-flip_T1-map`) acquisitions whose slices
  repeat the same anatomical planes (`slice_spacing = 0.0` mm), plus the
  1.5-mm prostate series (+5.9 %). Across the six single-pass spatial 3-D MR
  series, Tomoz averages +0.5 % against JPEG-XL e7: it loses on the two small
  20-slice prostate series with 3.6 mm spacing (−6.2 % and −0.1 %), and on the
  noisy high-resolution Vestibular-Schwannoma-SEG series (6–7 bits per sample)
  every codec is within 3 %.
- **Extended benchmarks (3-D video baselines and external CT cohorts).** In the
  accompanying paper's extended evaluation using the exact same shipped TZ1
  models (not reproducible from this repository, which holds neither these
  cohorts nor the FFV1, x265 and JPEG-XL e9 runs):
  - **Lossless video baselines on the 27 TCIA volumes:** Tomoz is 22.2 %
    [18.9, 25.7] smaller than FFV1, 18.8 % smaller than lossless x265 on all
    15/15 volumes within x265's bit-depth range, and 4.5 % [2.5, 6.5] smaller
    than JPEG-XL at effort 9.
  - **CHAOS (20 thin-slice CT, 1–2 mm):** Tomoz achieves 4.158 bits/sample —
    smaller on 20/20 series than JPEG-XL e7 (−8.6 %), JPEG-XL e9 (−7.2 %),
    JPEG-LS (−13.6 %), FFV1 (−20.5 %) and x265 (−17.5 %, 15/15).
  - **MosMedData (45 thick-slice CT, 8 mm):** Tomoz achieves 4.760 bits/sample —
    smaller than JPEG-LS (−4.0 %, 45/45), FFV1 (−13.7 %, 45/45) and x265
    (−19.6 %, 28/28), but 1.0 % larger than JPEG-XL e7 (smaller on 1/45) and
    1.9 % larger than JPEG-XL e9 (0/45). At 8 mm slice spacing inter-slice
    correlation vanishes, confirming that Tomoz's advantage over JPEG-XL comes
    from volumetric context.
- **Speed.** Tomoz encodes three times faster than JPEG-XL e7 and decodes at
  about 10 MB/s per core — slower than JPEG-XL decoding (24 MB/s), and much
  slower than JPEG-LS and HTJ2K (130–260 MB/s), which trade compression for
  speed. Tomoz is symmetric (decoding costs what encoding costs) and parallel
  across tiles: 26–28 MB/s on four cores. For archives, where data is
  written once and read rarely, this is the trade-off Tomoz is built for.

## Limitations of this evaluation

- 37 test series is enough for the confidence intervals above, not for
  claims about every protocol; the per-volume results are in
  `results.csv` for closer inspection.
- Speeds were measured on one machine, shared with other services; they are
  indicative, and the AVX2 kernel (x86-64) is tested for exactness but was
  not benchmarked here.
- Baselines run with the settings above through one library build; other
  builds or settings may differ slightly.

## Reproducing

```sh
cd lab
uv sync --extra baselines
uv run tomoz-lab fetch --manifest manifests/tz1.json --out ../data/tz1 --split test
uv run tomoz-lab eval --data ../data/tz1 --out ../eval/tz1
```

The evaluation needs the Tomoz Python bindings (`maturin develop --release`
in `crates/tomoz-python`). It resumes where it stopped if interrupted. Sizes
are deterministic and reproduce exactly; times depend on the machine.

The sizes of every profile on the TCIA series, with `TMZ3` and with `TMZ2`:

```sh
uv run tomoz-lab profiles --data ../data/tz1 --out ../eval/tz1/profiles.csv
uv run tomoz-lab profiles --data ../data/tz1 --out ../eval/tz1/profiles-v2.csv --version 2
```

writes the size and SHA-256 of every container and prints the mean bits per
sample of each profile per group; the files in the repository must come out
identical.
