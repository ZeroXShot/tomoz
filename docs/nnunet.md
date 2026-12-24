# nnU-Net v2 integration

[nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) splits medical image storage
across two very different workloads:

1. **Master datasets (`nnUNet_raw` and source DICOM archives):** 8- or 16-bit
   integer CT, MR, PET and label volumes stored on disk, NAS or S3 — usually as
   `.nii.gz` (`gzip`) or uncompressed `.dcm`.
2. **Preprocessed training cache (`nnUNet_preprocessed`):** resampled,
   normalised **`float32`** multi-channel tensors stored as chunked **Blosc2
   (`.b2nd`)** arrays and streamed as random 3-D patches via
   `batchgeneratorsv2` into GPU training.

Tomoz is built for tier 1 and deliberately leaves tier 2 to Blosc2:

```text
DICOM (.tmzd / tomoz-gateway)
        │
        ▼
nnUNet_raw (.tmz, NIfTI-1 header embedded)
        │  TomozIO (BaseReaderWriter, GIL-free zero-copy decode)
        ▼
nnUNetv2_plan_and_preprocess  ──▶  nnUNet_preprocessed (.b2nd / Blosc2, float32)
                                          │
                                          ▼
                                   nnUNetv2_train (batchgeneratorsv2 → GPU)
```

- **What you gain:** `nnUNet_raw` datasets about 44 % smaller than `.nii.gz`
  (on the 27 CT, MR and PET test volumes of the TZ1 evaluation, against
  gzip: 44 % on average, 25–58 % per volume), much faster dataset transfers to cloud GPU
  instances, multithreaded encoding, and automatic SHA-256 verification before
  preprocessing.
- **What stays untouched:** `nnUNet_preprocessed` `.b2nd` caches and
  `batchgeneratorsv2` training throughput. Do **not** replace Blosc2 in the
  training loop: preprocessed arrays are `float32`, and Blosc2 decodes small
  random 3-D chunks at GB/s to avoid GPU starvation.

## Setup

### 1. Install Tomoz and register `TomozIO`

```sh
pip install tomoz
python -m tomoz.nnunet install
```

`install` writes a four-line shim (`tomoz_io.py`) into your installed
`nnunetv2/imageio/` directory so nnU-Net v2's class discovery finds `TomozIO`
automatically whenever a dataset specifies
`"overwrite_image_reader_writer": "TomozIO"`. Run
`python -m tomoz.nnunet uninstall` to remove it. The shim belongs to that
installation of nnunetv2: reinstalling or upgrading nnunetv2 removes it (run
`install` again), and in a read-only environment run `install` when building
it.

### 2. Convert an `nnUNet_raw` dataset to `.tmz`

```sh
python -m tomoz.nnunet convert "$nnUNet_raw/Dataset001_Task" \
  --out "$nnUNet_raw/Dataset002_Task_TMZ"
```

This converts every 8- and 16-bit integer `.nii` / `.nii.gz` under
`imagesTr/`, `imagesTs/`, `labelsTr/` and `labelsTs/` into `.tmz`, verifies
each file round-trip (voxels and NIfTI-1 header byte-for-byte), and writes an
updated `dataset.json`:

```json
{
  "file_ending": ".tmz",
  "overwrite_image_reader_writer": "TomozIO"
}
```

Use `--profile turbo` (200+ MB/s decode for fastest preprocessing),
`--profile fast`, `--profile max` (minimum archive size), or omit `--profile`
for the default `balanced` one. Since Tomoz 0.6 `fast`, `balanced` and `max` write
`TMZ3` containers; pass `--v2` or `--v1` for those that earlier versions read.

### 3. Preprocess and train normally

```sh
nnUNetv2_plan_and_preprocess -d 2 --verify_dataset_integrity
nnUNetv2_train 2 3d_fullres 0
```

During `nnUNetv2_predict`, `TomozIO.write_seg` restores the exact reference
NIfTI-1 spatial header (`qform`, `sform`, `pixdim`, extensions) from
`properties` and writes either `.tmz` or `.nii`/`.nii.gz` depending on the
output filename.

## CLI interoperability and NIfTI-1 metadata

`tomoz.nifti` uses the exact same container metadata envelope as the Rust CLI
(`crates/tomoz-cli/src/io/nifti.rs`):

- `b"nifti1\0\0"` (8-byte magic tag)
- 1-byte endianness flag (`0` little-endian, `1` big-endian)
- Verbatim NIfTI-1 header and extensions (≥ 352 bytes)

Because NIfTI-1 stores voxels in Fortran `(X, Y, Z)` order, the raw bytes map
directly to C-contiguous `(Z, Y, X)` arrays — the exact axis order nnU-Net v2
expects (`(C, Z, Y, X)` with `spacing = (sz, sy, sx)`), with zero transpose
copies on decode.

As a result, files produced by `tomoz encode scan.nii.gz -o scan.tmz` load
directly in `TomozIO`, and files written by `TomozIO` decode byte-for-byte with
`tomoz decode scan.tmz -o scan.nii`.

## Streaming directly from S3 or `tomoz-gateway` (zero local dataset duplication)

When datasets live in `tomoz-gateway` (or any S3-compatible bucket), you do
not need to copy hundreds of gigabytes of `nnUNet_raw` onto a GPU worker's
local SSD before running `nnUNetv2_plan_and_preprocess`:

### 1. Upload the converted `.tmz` dataset once

```sh
export TOMOZ_S3_ENDPOINT=http://gateway:9000
export TOMOZ_S3_ACCESS_KEY_ID=your-key
export TOMOZ_S3_SECRET_ACCESS_KEY=your-secret

python -m tomoz.nnunet upload-s3 \
  "$nnUNet_raw/Dataset002_Task_TMZ" \
  s3://datasets/Dataset002_Task_TMZ
```

### 2. Link lightweight `TMZS3` pointer stubs on each GPU node

```sh
python -m tomoz.nnunet link-s3 \
  s3://datasets/Dataset002_Task_TMZ \
  --out "$nnUNet_raw/Dataset002_Task_TMZ"
```

`link-s3` populates `imagesTr/`, `labelsTr/` and `dataset.json` with ~100-byte
`TMZS3` stub `.tmz` files pointing at each remote object. Set an optional
bounded LRU disk cache (`TOMOZ_S3_CACHE_DIR` / `TOMOZ_S3_CACHE_MAX_BYTES`,
default 2 GiB) and run `nnUNetv2_plan_and_preprocess` as usual — `TomozIO`
streams each `.tmz` on demand using pure-stdlib AWS SigV4 (zero extra Python
dependencies):

```sh
export TOMOZ_S3_CACHE_DIR=/tmp/tomoz-s3-cache
export TOMOZ_S3_CACHE_MAX_BYTES=4294967296   # 4 GiB LRU cap
nnUNetv2_plan_and_preprocess -d 2 --verify_dataset_integrity
```

`TomozIO.read_images`, `read_seg`, `write_seg` and `decode_nifti` also accept
`s3://bucket/key.tmz` and `http(s)://...` URIs directly in Python.

## Python API

```python
from tomoz.nifti import encode_nifti, decode_nifti
from tomoz.nnunet import TomozIO, convert_raw_dataset, verify_raw_dataset

# Convert a single NIfTI-1 volume
encode_nifti("scan_0000.nii.gz", "scan_0000.tmz")
arr_zyx, hdr = decode_nifti("scan_0000.tmz")

# Use TomozIO directly (same API as nnU-Net v2 SimpleITKIO / NibabelIO)
io = TomozIO()
images, props = io.read_images(["scan_0000.tmz", "scan_0001.tmz"])
seg, _ = io.read_seg("scan_label.tmz")
io.write_seg(seg, "pred.tmz", props)      # or "pred.nii.gz"
```

## Limitations

- **8- and 16-bit integer volumes only:** Tomoz is lossless for `uint8`,
  `int8`, `uint16` and `int16` NIfTI-1 (`n+1`) files (the native output of
  `dcm2niix` and label maps). `convert` checks the headers of every file
  first: if any holds other voxels (`float32`, `float64`, `int32`, …) or has
  an inconsistent header, it lists them with the reason and exits with status
  `2` without writing anything (`UnsupportedDatasetError` from Python), since
  nnU-Net cannot use a dataset with mixed formats.
- **Intensity scaling (`scl_slope` / `scl_inter`):** preserved verbatim in the
  embedded header; `TomozIO.read_images` applies non-identity scaling and
  returns `float32` (matching `SimpleITKIO` and `NibabelIO`), while `read_seg`
  decodes the raw label values without scaling into `float32` so nnU-Net v2's
  in-place cropping (`nonzero_label = -1`) works under NumPy 2.

See [examples/nnunet/](../examples/nnunet/) for a runnable end-to-end demo.
