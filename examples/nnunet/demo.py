#!/usr/bin/env python3
"""Self-contained demonstration of Tomoz + nnU-Net v2 dataset workflows.

Creates a synthetic 2-channel 3-D nnU-Net v2 dataset in `.nii.gz`, converts it
to `.tmz` using `tomoz.nnunet`, compares compressed sizes against `.nii.gz`,
and verifies `TomozIO.read_images`, `read_seg` and `write_seg` round-trips.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from tomoz.nifti import build_header, parse_header, write_nifti
from tomoz.nnunet import TomozIO, convert_raw_dataset, verify_raw_dataset


def _make_ct_phantom(
    seed: int, shape: tuple[int, int, int] = (48, 128, 128)
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    d, h, w = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, d),
        np.linspace(-1.0, 1.0, h),
        np.linspace(-1.0, 1.0, w),
        indexing="ij",
    )
    body = (yy * yy + xx * xx) < (0.72 + 0.08 * np.sin(zz * 2.0)) ** 2
    organ = ((yy - 0.15) ** 2 + (xx + 0.1) ** 2 + (zz * 0.7) ** 2) < 0.22**2
    img = np.full(shape, -1000, dtype=np.int16)
    gradient = (300.0 * (1.0 - (yy * yy + xx * xx)) + 60.0 * np.cos(zz * 3.0)).astype(np.int16)
    noise = rng.integers(-18, 19, size=shape, dtype=np.int16)
    img[body] = (40 + gradient[body] + noise[body]).astype(np.int16)
    img[organ] = (180 + noise[organ] // 2).astype(np.int16)
    seg = np.zeros(shape, dtype=np.uint8)
    seg[body] = 1
    seg[organ] = 2
    return img, seg


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="tomoz-nnunet-demo-") as tmp:
        root = Path(tmp)
        src = root / "Dataset999_DemoNifti"
        dst = root / "Dataset999_DemoTomoz"
        (src / "imagesTr").mkdir(parents=True)
        (src / "labelsTr").mkdir(parents=True)

        spacing = (2.5, 0.85, 0.85)  # (sz, sy, sx) in mm
        for i in range(3):
            ct, seg = _make_ct_phantom(seed=100 + i)
            ct2 = np.clip(ct.astype(np.int32) // 2 + 500, 0, 4095).astype(np.uint16)

            hdr_ct, _ = build_header(ct.shape, ct.dtype, spacing_zyx=spacing)
            hdr_ct2, _ = build_header(ct2.shape, ct2.dtype, spacing_zyx=spacing)
            hdr_seg, _ = build_header(seg.shape, seg.dtype, spacing_zyx=spacing)

            write_nifti(src / "imagesTr" / f"case_{i:03d}_0000.nii.gz", ct, parse_header(hdr_ct))
            write_nifti(src / "imagesTr" / f"case_{i:03d}_0001.nii.gz", ct2, parse_header(hdr_ct2))
            write_nifti(src / "labelsTr" / f"case_{i:03d}.nii.gz", seg, parse_header(hdr_seg))

        dataset_json = {
            "channel_names": {"0": "CT", "1": "PET"},
            "labels": {"background": 0, "body": 1, "organ": 2},
            "numTraining": 3,
            "file_ending": ".nii.gz",
        }
        (src / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")

        report = convert_raw_dataset(src, dst, verify=True)
        print(
            f"Converted {report.converted} NIfTI files: "
            f"{report.input_bytes / 1e6:.2f} MB (.nii.gz) -> {report.output_bytes / 1e6:.2f} MB (.tmz) "
            f"({report.saving_percent:+.1f}%)"
        )

        checked = verify_raw_dataset(dst)
        print(f"Verified {checked} .tmz containers (SHA-256 + NIfTI-1 headers).")

        updated_meta = json.loads((dst / "dataset.json").read_text(encoding="utf-8"))
        print(
            f"Updated dataset.json: file_ending={updated_meta['file_ending']!r}, "
            f"overwrite_image_reader_writer={updated_meta['overwrite_image_reader_writer']!r}"
        )

        # Exercise TomozIO exactly as nnU-Net v2 does during plan_and_preprocess & predict.
        io = TomozIO()
        imgs, props = io.read_images(
            [
                str(dst / "imagesTr" / "case_000_0000.tmz"),
                str(dst / "imagesTr" / "case_000_0001.tmz"),
            ]
        )
        seg_loaded, seg_props = io.read_seg(str(dst / "labelsTr" / "case_000.tmz"))
        assert imgs.shape == (2, 48, 128, 128)
        assert seg_loaded.shape == (1, 48, 128, 128)
        assert np.allclose(props["spacing"], spacing)
        assert np.allclose(seg_props["spacing"], spacing)

        pred_tmz = root / "pred_case_000.tmz"
        pred_nii = root / "pred_case_000.nii.gz"
        io.write_seg(seg_loaded, str(pred_tmz), props)
        io.write_seg(seg_loaded, str(pred_nii), props)
        seg_back, _ = io.read_seg(str(pred_tmz))
        assert np.array_equal(seg_back, seg_loaded)
        print("TomozIO read_images / read_seg / write_seg (.tmz and .nii.gz): OK")


if __name__ == "__main__":
    main()
