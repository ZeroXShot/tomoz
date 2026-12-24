"""nnU-Net v2 integration for Tomoz `.tmz` NIfTI volumes.

Recommended two-tier architecture for nnU-Net v2 workflows:

    DICOM / NIfTI archive (.tmzd / .tmz)  --[TomozIO]-->  nnUNetv2_plan_and_preprocess
                                                                    |
                                                          nnUNet_preprocessed (.b2nd / Blosc2)
                                                                    |
                                                      nnUNetv2_train (batchgeneratorsv2 -> GPU)

Tomoz replaces bulky `.nii.gz` files in ``nnUNet_raw`` (on the 27 CT, MR and
PET test volumes of the TZ1 evaluation, 44 % smaller than gzip on average,
25-58 % per volume, with built-in SHA-256 verification and preserved NIfTI-1
spatial headers), while nnU-Net v2 keeps Blosc2 ``.b2nd`` for fast random 3-D
patch reading in ``float32`` during GPU training.

CLI usage::

    python -m tomoz.nnunet install
    python -m tomoz.nnunet convert /path/to/nnUNet_raw/Dataset001_Task --out /path/to/Dataset002_Task_TMZ
    python -m tomoz.nnunet verify  /path/to/Dataset002_Task_TMZ
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from . import _tomoz
from .nifti import (
    NiftiHeader,
    build_header,
    decode_nifti,
    header_from_metadata,
    parse_header,
    read_nifti,
    read_nifti_header,
    write_nifti,
)
from .s3 import (
    S3Client,
    is_remote_uri,
    parse_s3_uri,
    resolve_tmz_bytes,
    write_s3_stub,
)

try:
    from nnunetv2.imageio.base_reader_writer import BaseReaderWriter as _BaseReaderWriter
except ImportError:

    class _BaseReaderWriter:  # type: ignore[no-redef]
        """Lightweight fallback base class when nnunetv2 is not installed."""

        supported_file_endings: tuple[str, ...] | list[str] = ()

        def read_images(self, image_fnames: list[str] | tuple[str, ...]) -> tuple[np.ndarray, dict[str, Any]]:
            raise NotImplementedError

        def read_seg(self, seg_fname: str) -> tuple[np.ndarray, dict[str, Any]]:
            raise NotImplementedError

        def write_seg(self, seg: np.ndarray, output_fname: str, properties: dict[str, Any]) -> None:
            raise NotImplementedError


_SHIM_FILENAME = "tomoz_io.py"
_SHIM_CONTENT = '''"""Auto-registered Tomoz ImageReaderWriter bridge for nnU-Net v2."""

from tomoz.nnunet import TomozIO

__all__ = ["TomozIO"]
'''


def _properties_from_header(hdr: NiftiHeader) -> dict[str, Any]:
    return {
        "spacing": list(hdr.spacing_zyx),
        "nifti_header": hdr.raw,
        "nifti_big_endian": hdr.big_endian,
        "affine": hdr.affine.tolist(),
    }


def _select_seg_dtype(seg: np.ndarray) -> np.dtype[Any]:
    if seg.size == 0:
        return np.dtype(np.uint8)
    lo = int(seg.min())
    hi = int(seg.max())
    if 0 <= lo and hi <= 255:
        return np.dtype(np.uint8)
    if -32768 <= lo and hi <= 32767:
        return np.dtype(np.int16)
    if 0 <= lo and hi <= 65535:
        return np.dtype(np.uint16)
    raise ValueError(f"segmentation values [{lo}, {hi}] exceed 16-bit integer range")


class TomozIO(_BaseReaderWriter):
    """nnU-Net v2 ``BaseReaderWriter`` for NIfTI-tagged Tomoz (`.tmz`) files.

    Supports local `.tmz` files, direct ``s3://`` / ``http(s)://`` URIs (e.g.
    against ``tomoz-gateway``), and lightweight ``TMZS3`` pointer stubs created
    by ``python -m tomoz.nnunet link-s3`` so ``nnUNetv2_plan_and_preprocess``
    streams datasets on demand without duplicating them on local disk.

    Set ``"file_ending": ".tmz"`` and ``"overwrite_image_reader_writer": "TomozIO"``
    in ``dataset.json`` after running ``python -m tomoz.nnunet install``.
    """

    supported_file_endings: ClassVar[list[str]] = [".tmz"]
    profile: ClassVar[str] = "balanced"
    s3_client: S3Client | None = None

    def __init__(self, *, s3_client: S3Client | None = None) -> None:
        if s3_client is not None:
            self.s3_client = s3_client

    def read_images(
        self,
        image_fnames: list[str] | tuple[str, ...],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not image_fnames:
            raise ValueError("image_fnames must contain at least one path")
        images: list[np.ndarray] = []
        spacings: list[tuple[float, float, float]] = []
        first_hdr: NiftiHeader | None = None
        for fname in image_fnames:
            arr, hdr = decode_nifti(fname, apply_scaling=True, s3_client=self.s3_client)
            if first_hdr is None:
                first_hdr = hdr
            elif arr.shape != images[0].shape:
                raise ValueError(
                    f"channel shape mismatch: {fname} has {arr.shape}, expected {images[0].shape}"
                )
            elif not np.allclose(hdr.spacing_zyx, spacings[0], rtol=1e-4, atol=1e-4):
                raise ValueError(
                    f"channel spacing mismatch: {fname} has {hdr.spacing_zyx}, expected {spacings[0]}"
                )
            images.append(arr)
            spacings.append(hdr.spacing_zyx)
        assert first_hdr is not None
        stacked = np.stack(images, axis=0).astype(np.float32, copy=False)
        return stacked, _properties_from_header(first_hdr)

    def read_seg(self, seg_fname: str) -> tuple[np.ndarray, dict[str, Any]]:
        arr, hdr = decode_nifti(seg_fname, apply_scaling=False, s3_client=self.s3_client)
        # Match SimpleITKIO/NibabelIO (float32): nnU-Net v2's crop_to_nonzero
        # assigns -1 in place, which raises OverflowError on uint8 under NumPy 2.
        return arr[np.newaxis, ...].astype(np.float32, copy=False), _properties_from_header(hdr)

    def write_seg(
        self,
        seg: np.ndarray,
        output_fname: str,
        properties: dict[str, Any],
    ) -> None:
        arr = np.asarray(seg)
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError(f"expected single-channel segmentation (1, Z, Y, X), got {arr.shape}")
            arr = arr[0]
        elif arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        elif arr.ndim != 3:
            raise ValueError(f"expected 2-D, 3-D or (1, Z, Y, X) segmentation, got shape {arr.shape}")

        if np.issubdtype(arr.dtype, np.floating):
            arr = np.rint(arr).astype(np.int64)
        out_dtype = _select_seg_dtype(arr)
        arr_int = np.ascontiguousarray(arr.astype(out_dtype, copy=False))

        template = properties.get("nifti_header")
        big_endian = properties.get("nifti_big_endian")
        spacing = tuple(properties.get("spacing", (1.0, 1.0, 1.0)))
        affine_raw = properties.get("affine")
        affine = np.asarray(affine_raw, dtype=np.float64) if affine_raw is not None else None

        raw_hdr, _ = build_header(
            shape_zyx=(int(arr_int.shape[0]), int(arr_int.shape[1]), int(arr_int.shape[2])),
            dtype=out_dtype,
            spacing_zyx=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
            affine=affine,
            template=template,
            big_endian=big_endian,
        )
        hdr = parse_header(raw_hdr)

        if is_remote_uri(output_fname):
            encoded = _tomoz.encode(arr_int, metadata=hdr.to_metadata(), profile=self.profile)
            client = self.s3_client or S3Client()
            client.put_bytes(output_fname, encoded)
            return

        out_path = Path(output_fname)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.name.endswith((".nii", ".nii.gz")):
            write_nifti(out_path, arr_int, hdr)
        else:
            encoded = _tomoz.encode(arr_int, metadata=hdr.to_metadata(), profile=self.profile)
            out_path.write_bytes(encoded)


class UnsupportedDatasetError(ValueError):
    """Some NIfTI files of a dataset cannot be converted (their voxels are not
    8- or 16-bit integers, or their header is invalid). Nothing was written:
    nnU-Net reads a dataset in a single file format, so a partial conversion
    would not be usable."""

    def __init__(self, problems: list[tuple[str, str]]):
        self.problems = problems
        shown = "; ".join(f"{name}: {why}" for name, why in problems[:5])
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        super().__init__(
            f"{len(problems)} NIfTI file(s) cannot be converted, nothing was written: {shown}{more}"
        )


@dataclass
class ConversionReport:
    """Summary of converting an `nnUNet_raw` dataset directory to `.tmz`."""

    converted: int = 0
    #: Kept for compatibility; always empty, since a file that cannot be
    #: converted aborts the conversion (:class:`UnsupportedDatasetError`).
    skipped_float: list[str] = field(default_factory=list)
    copied_other: int = 0
    input_bytes: int = 0
    output_bytes: int = 0

    @property
    def saving_percent(self) -> float:
        if self.input_bytes == 0:
            return 0.0
        return (1.0 - self.output_bytes / self.input_bytes) * 100.0


def _strip_nifti_suffix(name: str) -> str | None:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return None


def convert_raw_dataset(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    verify: bool = True,
    slab: int = 32,
    stripe: int = 512,
    profile: str = "balanced",
    models: Any = None,
    threads: int | None = None,
    version: int | None = None,
    overwrite: bool = False,
) -> ConversionReport:
    """Converts an `nnUNet_raw/DatasetXXX` folder from `.nii`/`.nii.gz` to `.tmz`.

    Every converted image and label is decoded and compared against the source
    voxels when ``verify=True``. The headers of all NIfTI files are checked
    before anything is written: if any file cannot be converted (voxels that
    are not 8- or 16-bit integers, such as float32 or int32, or an invalid
    header), :class:`UnsupportedDatasetError` lists them and the destination
    is left untouched, since nnU-Net cannot use a dataset with mixed formats.
    Re-quantise or remove those files first.
    """
    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"source dataset directory does not exist: {src}")
    if dst.exists() and any(dst.iterdir()) and not overwrite:
        raise FileExistsError(f"destination directory is not empty: {dst} (pass overwrite=True to replace)")

    report = ConversionReport()
    subdirs = ("imagesTr", "imagesTs", "labelsTr", "labelsTs")

    problems: list[tuple[str, str]] = []
    for sub in subdirs:
        sub_src = src / sub
        if not sub_src.is_dir():
            continue
        for path in sorted(sub_src.iterdir()):
            if path.is_file() and _strip_nifti_suffix(path.name) is not None:
                try:
                    read_nifti_header(path)
                except (TypeError, ValueError, OSError) as e:
                    problems.append((str(path.relative_to(src)), str(e).removeprefix(f"{path}: ")))
    if problems:
        raise UnsupportedDatasetError(problems)
    dst.mkdir(parents=True, exist_ok=True)

    for sub in subdirs:
        sub_src = src / sub
        if not sub_src.is_dir():
            continue
        sub_dst = dst / sub
        sub_dst.mkdir(parents=True, exist_ok=True)
        for path in sorted(sub_src.iterdir()):
            if not path.is_file():
                continue
            stem = _strip_nifti_suffix(path.name)
            if stem is None:
                shutil.copy2(path, sub_dst / path.name)
                report.copied_other += 1
                continue
            arr, hdr = read_nifti(path)
            out_file = sub_dst / f"{stem}.tmz"
            encoded = _tomoz.encode(
                arr,
                slab=slab,
                stripe=stripe,
                metadata=hdr.to_metadata(),
                profile=profile,
                models=models,
                threads=threads,
                version=version,
            )
            out_file.write_bytes(encoded)
            if verify:
                decoded, dec_hdr = decode_nifti(encoded, verify=True, models=models, threads=threads)
                if decoded.dtype != arr.dtype or not np.array_equal(decoded, arr):
                    out_file.unlink(missing_ok=True)
                    raise RuntimeError(f"round-trip verification failed for {path}")
                if dec_hdr.raw != hdr.raw:
                    out_file.unlink(missing_ok=True)
                    raise RuntimeError(f"header verification failed for {path}")
            report.converted += 1
            report.input_bytes += path.stat().st_size
            report.output_bytes += len(encoded)

    ds_json_src = src / "dataset.json"
    if ds_json_src.is_file():
        meta = json.loads(ds_json_src.read_text(encoding="utf-8"))
        meta["file_ending"] = ".tmz"
        meta["overwrite_image_reader_writer"] = "TomozIO"
        (dst / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return report


def verify_raw_dataset(
    dataset_dir: str | Path,
    *,
    models: Any = None,
    threads: int | None = None,
    s3_client: S3Client | None = None,
) -> int:
    """Verifies SHA-256 integrity and NIfTI headers of every `.tmz` file (or `TMZS3` stub) in a dataset."""
    root = Path(dataset_dir)
    checked = 0
    for path in sorted(root.rglob("*.tmz")):
        raw = resolve_tmz_bytes(path, client=s3_client)
        info = _tomoz.info(raw)
        hdr = header_from_metadata(info["metadata"])
        arr = _tomoz.decode(raw, verify=True, models=models, threads=threads)
        if arr.shape != hdr.shape_zyx:
            raise ValueError(f"{path}: decoded shape {arr.shape} != NIfTI header shape {hdr.shape_zyx}")
        checked += 1
    return checked


def upload_raw_dataset_s3(
    src_dir: str | Path,
    s3_uri: str,
    *,
    client: S3Client | None = None,
    endpoint: str | None = None,
    region: str | None = None,
) -> int:
    """Uploads a converted `.tmz` `nnUNet_raw/DatasetXXX` directory to S3 / `tomoz-gateway`."""
    root = Path(src_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {root}")
    bucket, prefix = parse_s3_uri(s3_uri)
    prefix = prefix.rstrip("/")
    c = client or S3Client(endpoint=endpoint, region=region)
    uploaded = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        key = f"{prefix}/{rel}" if prefix else rel
        c.put_bytes(f"s3://{bucket}/{key}", path.read_bytes())
        uploaded += 1
    return uploaded


def link_s3_dataset(
    s3_uri: str,
    dst_dir: str | Path,
    *,
    client: S3Client | None = None,
    endpoint: str | None = None,
    region: str | None = None,
    overwrite: bool = False,
) -> int:
    """Creates a local `nnUNet_raw/DatasetXXX` mirror of lightweight `TMZS3` `.tmz` stubs.

    Downloads `dataset.json` (ensuring `file_ending == ".tmz"` and
    `overwrite_image_reader_writer == "TomozIO"`) and writes ~90-byte `TMZS3`
    pointer stubs for every remote `.tmz` object so `nnUNetv2_plan_and_preprocess`
    streams volumes directly from `tomoz-gateway` / S3 without duplicating the
    raw dataset on the GPU node's local disk.
    """
    dst = Path(dst_dir)
    if dst.exists() and any(dst.iterdir()) and not overwrite:
        raise FileExistsError(f"destination directory is not empty: {dst} (pass overwrite=True to replace)")
    bucket, prefix = parse_s3_uri(s3_uri)
    prefix_clean = prefix.rstrip("/")
    prefix_slash = f"{prefix_clean}/" if prefix_clean else ""
    c = client or S3Client(endpoint=endpoint, region=region)
    keys = c.list_objects(s3_uri)
    if not keys:
        raise FileNotFoundError(f"no objects found under {s3_uri}")
    dst.mkdir(parents=True, exist_ok=True)
    linked = 0
    ep = endpoint or c.endpoint or None
    reg = region or c.region or None
    for key in keys:
        rel = key[len(prefix_slash) :] if prefix_slash and key.startswith(prefix_slash) else key
        if not rel or rel.endswith("/") or ".." in Path(rel).parts:
            continue
        obj_uri = f"s3://{bucket}/{key}"
        out_path = dst / rel
        if rel == "dataset.json":
            meta = json.loads(c.get_bytes(obj_uri).decode("utf-8"))
            meta["file_ending"] = ".tmz"
            meta["overwrite_image_reader_writer"] = "TomozIO"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        elif rel.endswith(".tmz"):
            write_s3_stub(out_path, obj_uri, endpoint=ep, region=reg)
            linked += 1
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(c.get_bytes(obj_uri))
    return linked


def install_reader(imageio_dir: str | Path | None = None) -> Path:
    """Registers ``TomozIO`` inside nnU-Net v2's ``imageio`` package.

    nnU-Net v2 looks up the class named by ``overwrite_image_reader_writer``
    only among the modules of ``nnunetv2.imageio``, so a four-line shim is
    written there. It belongs to that installation of nnunetv2: reinstalling
    or upgrading nnunetv2 removes it (run ``install`` again), and the
    directory must be writable (in a read-only image, run ``install`` when
    building the image).
    """
    if imageio_dir is None:
        try:
            import nnunetv2.imageio as _imageio
        except ImportError as exc:
            raise ImportError(
                "nnunetv2 is not installed in this Python environment; "
                "install nnunetv2 first or pass --imageio-dir explicitly"
            ) from exc
        target_dir = Path(_imageio.__path__[0])
    else:
        target_dir = Path(imageio_dir)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"nnunetv2 imageio directory not found: {target_dir}")
    shim = target_dir / _SHIM_FILENAME
    try:
        shim.write_text(_SHIM_CONTENT, encoding="utf-8")
    except PermissionError as exc:
        raise PermissionError(
            f"cannot write {shim}: the nnunetv2 installation is read-only; run "
            "`python -m tomoz.nnunet install` with write access to it (e.g. when building the image)"
        ) from exc
    return shim


def uninstall_reader(imageio_dir: str | Path | None = None) -> bool:
    """Removes the ``TomozIO`` shim from nnU-Net v2's ``imageio`` package."""
    if imageio_dir is None:
        import nnunetv2.imageio as _imageio

        target_dir = Path(_imageio.__path__[0])
    else:
        target_dir = Path(imageio_dir)
    shim = target_dir / _SHIM_FILENAME
    if shim.exists():
        shim.unlink()
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tomoz.nnunet",
        description="Prepare, verify and register Tomoz (.tmz) datasets for nnU-Net v2.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inst = sub.add_parser("install", help="register TomozIO inside nnunetv2.imageio")
    p_inst.add_argument("--imageio-dir", help="override path to nnunetv2/imageio")

    p_uninst = sub.add_parser("uninstall", help="remove TomozIO registration from nnunetv2.imageio")
    p_uninst.add_argument("--imageio-dir", help="override path to nnunetv2/imageio")

    p_conv = sub.add_parser("convert", help="convert an nnUNet_raw dataset from .nii/.nii.gz to .tmz")
    p_conv.add_argument("src", help="source nnUNet_raw/DatasetXXX directory")
    p_conv.add_argument("-o", "--out", required=True, help="destination directory for the .tmz dataset")
    p_conv.add_argument("--slab", type=int, default=32, help="slices per tile (default: 32)")
    p_conv.add_argument("--stripe", type=int, default=512, help="rows per tile (default: 512)")
    p_conv.add_argument(
        "--profile",
        default="balanced",
        choices=("turbo", "fast", "balanced", "max"),
        help="built-in predictor profile (default: balanced)",
    )
    ver_grp = p_conv.add_mutually_exclusive_group()
    ver_grp.add_argument(
        "--v1",
        action="store_true",
        help="write TMZ1 containers, for older readers (neural profiles only)",
    )
    ver_grp.add_argument("--v2", action="store_true", help="write TMZ2 containers, for readers older than 0.6")
    p_conv.add_argument("--threads", type=int, default=None, help="worker threads")
    p_conv.add_argument("--no-verify", action="store_true", help="skip round-trip verification")
    p_conv.add_argument("--overwrite", action="store_true", help="allow writing into a non-empty destination")

    p_ver = sub.add_parser("verify", help="verify SHA-256 and NIfTI headers of all .tmz files in a dataset")
    p_ver.add_argument("dataset", help="nnUNet_raw/DatasetXXX directory")
    p_ver.add_argument("--threads", type=int, default=None, help="worker threads")

    p_up = sub.add_parser("upload-s3", help="upload a .tmz nnUNet_raw dataset to S3 / tomoz-gateway")
    p_up.add_argument("src", help="local converted .tmz dataset directory")
    p_up.add_argument("s3_uri", help="target s3://bucket/prefix URI")
    p_up.add_argument("--endpoint", default=None, help="S3 / tomoz-gateway endpoint URL")
    p_up.add_argument("--region", default=None, help="S3 region (default: us-east-1)")

    p_link = sub.add_parser(
        "link-s3",
        help="create lightweight TMZS3 stub .tmz files pointing at S3 / tomoz-gateway",
    )
    p_link.add_argument("s3_uri", help="source s3://bucket/prefix URI")
    p_link.add_argument(
        "-o", "--out", required=True, help="local destination nnUNet_raw/DatasetXXX directory"
    )
    p_link.add_argument("--endpoint", default=None, help="S3 / tomoz-gateway endpoint URL")
    p_link.add_argument("--region", default=None, help="S3 region (default: us-east-1)")
    p_link.add_argument("--overwrite", action="store_true", help="allow writing into a non-empty destination")

    args = parser.parse_args(argv)
    if args.command == "install":
        shim = install_reader(args.imageio_dir)
        print(f"Registered TomozIO at {shim}")
        return 0
    if args.command == "uninstall":
        removed = uninstall_reader(args.imageio_dir)
        print("Removed TomozIO shim." if removed else "TomozIO shim was not installed.")
        return 0
    if args.command == "convert":
        try:
            rep = convert_raw_dataset(
                args.src,
                args.out,
                verify=not args.no_verify,
                slab=args.slab,
                stripe=args.stripe,
                profile=args.profile,
                threads=args.threads,
                version=1 if args.v1 else (2 if args.v2 else None),
                overwrite=args.overwrite,
            )
        except UnsupportedDatasetError as e:
            print(f"error: {e}", file=sys.stderr)
            for name, why in e.problems:
                print(f"  {name}: {why}", file=sys.stderr)
            return 2
        print(
            f"Converted {rep.converted} volumes: "
            f"{rep.input_bytes / 1e6:.2f} MB -> {rep.output_bytes / 1e6:.2f} MB "
            f"({rep.saving_percent:+.1f}% vs source)"
        )
        return 0
    if args.command == "verify":
        n = verify_raw_dataset(args.dataset, threads=args.threads)
        print(f"Verified {n} .tmz volumes in {args.dataset}: all checksums and NIfTI headers ok")
        return 0
    if args.command == "upload-s3":
        n = upload_raw_dataset_s3(args.src, args.s3_uri, endpoint=args.endpoint, region=args.region)
        print(f"Uploaded {n} files from {args.src} to {args.s3_uri}")
        return 0
    if args.command == "link-s3":
        n = link_s3_dataset(
            args.s3_uri,
            args.out,
            endpoint=args.endpoint,
            region=args.region,
            overwrite=args.overwrite,
        )
        print(f"Linked {n} remote .tmz volumes from {args.s3_uri} into {args.out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
