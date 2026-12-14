# nnU-Net v2 storing raw datasets with Tomoz

[nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) converts DICOM series into
`.nii.gz` files under `nnUNet_raw`, preprocesses them once into chunked
`float32` Blosc2 (`.b2nd`) arrays under `nnUNet_preprocessed`, and streams
random 3-D patches through `batchgeneratorsv2` during GPU training.

Tomoz fits naturally into the **cold/master dataset tier (`nnUNet_raw` and
DICOM archives)** while keeping **Blosc2 (`.b2nd`) untouched for GPU training**:

```text
DICOM archive (.tmzd / S3) ──▶ nnUNet_raw (.tmz) ──[TomozIO]──▶ nnUNetv2_plan_and_preprocess
                                                                         │
                                                                         ▼
                                                              nnUNet_preprocessed (.b2nd / Blosc2)
                                                                         │
                                                                         ▼
                                                              nnUNetv2_train (batchgeneratorsv2 → GPU)
```

- **Why Tomoz in `nnUNet_raw`:** about 44 % smaller than `.nii.gz` on 16-bit
  CT/MR/PET (25–58 % per volume on the TZ1 test set), faster multithreaded encoding than `gzip`, automatic SHA-256
  integrity checks, and the full NIfTI-1 header (`spacing`, `affine`, `qform`,
  `sform`, `scl_slope`, `scl_inter`) embedded inside the `.tmz` container
  (100 % compatible with `tomoz encode`/`decode` in the CLI).
- **Why Blosc2 stays in `nnUNet_preprocessed`:** preprocessed tensors are
  normalised `float32` volumes read as thousands of random 3-D sub-volumes per
  epoch; Blosc2 decodes chunks at GB/s to avoid GPU starvation.

## Quick start

```sh
pip install tomoz

# 1. Register TomozIO inside your installed nnunetv2 package (one-time)
python -m tomoz.nnunet install

# 2. Convert an existing nnUNet_raw dataset (.nii / .nii.gz -> .tmz) with round-trip verification
python -m tomoz.nnunet convert "$nnUNet_raw/Dataset001_MyTask" \
  --out "$nnUNet_raw/Dataset002_MyTask_TMZ"

# 3. Verify every container checksum and NIfTI header (optional)
python -m tomoz.nnunet verify "$nnUNet_raw/Dataset002_MyTask_TMZ"

# 4. Run nnU-Net v2 as usual (it reads .tmz via TomozIO and builds .b2nd caches)
nnUNetv2_plan_and_preprocess -d 2 --verify_dataset_integrity
nnUNetv2_train 2 3d_fullres 0
```

## Runnable self-contained demo

`demo.py` creates a synthetic two-channel 3-D nnU-Net v2 dataset in `.nii.gz`,
converts it to `.tmz` with `tomoz.nnunet.convert_raw_dataset`, compares disk
usage against `.nii.gz`, and verifies `TomozIO.read_images`, `read_seg` and
`write_seg` round-trips (no GPU or `nnunetv2` installation required):

```sh
python examples/nnunet/demo.py
```

## Notes

- **Integer NIfTI only:** Tomoz compresses 8- and 16-bit integer NIfTI-1 files
  (`uint8`, `int8`, `uint16`, `int16`), which is the native output of
  `dcm2niix` for CT, MR, PET and segmentation labels. Floating-point `.nii.gz`
  datasets (`float32`/`float64`) are detected and reported during conversion
  and should remain `.nii.gz`.
- **Interoperability with `tomoz` CLI:** every `.tmz` created by `tomoz.nnunet`
  decodes back to a byte-exact `.nii` with `tomoz decode scan.tmz -o scan.nii`,
  and every `.tmz` created with `tomoz encode scan.nii.gz -o scan.tmz` is read
  directly by `TomozIO`.
- **Removing the registration:** run `python -m tomoz.nnunet uninstall` to remove
  the shim from `nnunetv2/imageio/`.

See [docs/nnunet.md](../../docs/nnunet.md) for the full integration guide.
