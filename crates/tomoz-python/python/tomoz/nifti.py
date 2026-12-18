"""NIfTI-1 (`.nii` / `.nii.gz`) bridge for Tomoz `.tmz` containers.

Containers written by this module use the exact same `b"nifti1\\0\\0"` metadata
envelope as the `tomoz` CLI (`crates/tomoz-cli/src/io/nifti.rs`), so files
created in Python decode byte-for-byte with `tomoz decode`, and files created
with `tomoz encode scan.nii.gz` load directly here with their full spatial
header (spacing, orientation, qform/sform affine and intensity scaling).
"""

from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import _tomoz
from .s3 import S3Client, resolve_tmz_bytes

METADATA_TAG = b"nifti1\x00\x00"
_MAX_NIFTI_BYTES = 4 << 30  # 4 GiB decompression bomb guard (matches CLI)
_MAX_HEADER_BYTES = 16 << 20  # 16 MiB container metadata limit

_DTYPE_FROM_CODE: dict[int, tuple[np.dtype[Any], int]] = {
    2: (np.dtype(np.uint8), 8),
    256: (np.dtype(np.int8), 8),
    4: (np.dtype(np.int16), 16),
    512: (np.dtype(np.uint16), 16),
}

#: Names of the other NIfTI-1 datatype codes, for error messages.
DATATYPE_NAMES: dict[int, str] = {
    1: "binary",
    2: "uint8",
    4: "int16",
    8: "int32",
    16: "float32",
    32: "complex64",
    64: "float64",
    128: "rgb24",
    256: "int8",
    512: "uint16",
    768: "uint32",
    1024: "int64",
    1280: "uint64",
    1536: "float128",
    1792: "complex128",
    2048: "complex256",
    2304: "rgba32",
}


def datatype_name(code: int) -> str:
    """Human-readable name of a NIfTI-1 datatype code."""
    return DATATYPE_NAMES.get(code, f"datatype {code}")


_CODE_FROM_DTYPE: dict[np.dtype[Any], tuple[int, int]] = {
    np.dtype(np.uint8): (2, 8),
    np.dtype(np.int8): (256, 8),
    np.dtype(np.int16): (4, 16),
    np.dtype(np.uint16): (512, 16),
}


@dataclass(frozen=True)
class NiftiHeader:
    """Parsed metadata from a single-file NIfTI-1 (`n+1`) header."""

    raw: bytes
    big_endian: bool
    ndim: int
    dims: tuple[int, ...]
    shape_zyx: tuple[int, int, int]
    datatype: int
    bitpix: int
    pixdim: tuple[float, ...]
    spacing_zyx: tuple[float, float, float]
    vox_offset: int
    scl_slope: float
    scl_inter: float
    qform_code: int
    sform_code: int
    affine: np.ndarray  # (4, 4) float64 RAS affine

    @property
    def has_scaling(self) -> bool:
        """Whether non-identity intensity rescaling (`slope != 1` or `inter != 0`) is declared."""
        return not (self.scl_slope == 1.0 and self.scl_inter == 0.0)

    def to_metadata(self) -> bytes:
        """Packs the header into the `tomoz` container metadata envelope."""
        return METADATA_TAG + bytes([1 if self.big_endian else 0]) + self.raw


def _compute_affine(
    pixdim: tuple[float, ...],
    qform_code: int,
    sform_code: int,
    quatern: tuple[float, float, float],
    qoffset: tuple[float, float, float],
    srows: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]],
) -> np.ndarray:
    """Computes the 4×4 NIfTI-1 RAS affine from sform, qform, or pixdim fallback."""
    if sform_code > 0:
        aff = np.eye(4, dtype=np.float64)
        aff[0, :] = srows[0]
        aff[1, :] = srows[1]
        aff[2, :] = srows[2]
        return aff
    if qform_code > 0:
        b, c, d = quatern
        a_sq = max(0.0, 1.0 - (b * b + c * c + d * d))
        a = math.sqrt(a_sq)
        rot = np.array(
            [
                [a * a + b * b - c * c - d * d, 2.0 * (b * c - a * d), 2.0 * (b * d + a * c)],
                [2.0 * (b * c + a * d), a * a + c * c - b * b - d * d, 2.0 * (c * d - a * b)],
                [2.0 * (b * d - a * c), 2.0 * (c * d + a * b), a * a + d * d - b * b - c * c],
            ],
            dtype=np.float64,
        )
        qfac = -1.0 if pixdim[0] < 0.0 else 1.0
        scales = np.array(
            [pixdim[1] or 1.0, pixdim[2] or 1.0, (pixdim[3] or 1.0) * qfac],
            dtype=np.float64,
        )
        aff = np.eye(4, dtype=np.float64)
        aff[:3, :3] = rot * scales
        aff[:3, 3] = qoffset
        return aff
    sx = abs(pixdim[1]) if pixdim[1] != 0.0 else 1.0
    sy = abs(pixdim[2]) if pixdim[2] != 0.0 else 1.0
    sz = abs(pixdim[3]) if pixdim[3] != 0.0 else 1.0
    return np.diag([sx, sy, sz, 1.0])


def parse_header(raw: bytes) -> NiftiHeader:
    """Parses a raw single-file NIfTI-1 header (at least 352 bytes)."""
    if len(raw) < 352:
        raise ValueError(f"NIfTI-1 header too short ({len(raw)} bytes, need at least 352)")
    le_size = struct.unpack_from("<i", raw, 0)[0]
    be_size = struct.unpack_from(">i", raw, 0)[0]
    if le_size == 348:
        endian = "<"
        big_endian = False
    elif be_size == 348:
        endian = ">"
        big_endian = True
    else:
        raise ValueError("not a NIfTI-1 file (sizeof_hdr != 348)")
    if raw[344:347] != b"n+1":
        raise ValueError("only single-file NIfTI-1 images (magic 'n+1') are supported")

    dims = struct.unpack_from(f"{endian}8h", raw, 40)
    ndim = dims[0]
    if ndim < 2 or ndim > 4:
        raise ValueError(f"unsupported NIfTI dimensionality {ndim} (expected 2..4)")
    w = max(dims[1], 1)
    h = max(dims[2], 1)
    d = (max(dims[3], 1) if ndim >= 3 else 1) * (max(dims[4], 1) if ndim >= 4 else 1)
    datatype, bitpix = struct.unpack_from(f"{endian}2h", raw, 70)
    pixdim = struct.unpack_from(f"{endian}8f", raw, 76)
    vox_offset_f = struct.unpack_from(f"{endian}f", raw, 108)[0]
    if not (math.isfinite(vox_offset_f) and vox_offset_f >= 352.0 and vox_offset_f.is_integer()):
        raise ValueError(f"invalid NIfTI vox_offset {vox_offset_f}")
    vox_offset = int(vox_offset_f)
    if vox_offset > _MAX_HEADER_BYTES:
        raise ValueError(f"NIfTI header ({vox_offset} bytes) exceeds 16 MiB container metadata limit")

    scl_slope, scl_inter = struct.unpack_from(f"{endian}2f", raw, 112)
    if not math.isfinite(scl_slope) or scl_slope == 0.0:
        scl_slope, scl_inter = 1.0, 0.0
    elif not math.isfinite(scl_inter):
        scl_inter = 0.0

    qform_code, sform_code = struct.unpack_from(f"{endian}2h", raw, 252)
    quatern = struct.unpack_from(f"{endian}3f", raw, 256)
    qoffset = struct.unpack_from(f"{endian}3f", raw, 268)
    srow_x = struct.unpack_from(f"{endian}4f", raw, 280)
    srow_y = struct.unpack_from(f"{endian}4f", raw, 296)
    srow_z = struct.unpack_from(f"{endian}4f", raw, 312)
    affine = _compute_affine(pixdim, qform_code, sform_code, quatern, qoffset, (srow_x, srow_y, srow_z))

    sx = abs(float(pixdim[1])) if pixdim[1] != 0.0 else 1.0
    sy = abs(float(pixdim[2])) if pixdim[2] != 0.0 else 1.0
    sz = abs(float(pixdim[3])) if (ndim >= 3 and pixdim[3] != 0.0) else 999.0

    return NiftiHeader(
        raw=bytes(raw[:vox_offset]) if len(raw) >= vox_offset else bytes(raw),
        big_endian=big_endian,
        ndim=ndim,
        dims=dims,
        shape_zyx=(d, h, w),
        datatype=datatype,
        bitpix=bitpix,
        pixdim=pixdim,
        spacing_zyx=(sz, sy, sx),
        vox_offset=vox_offset,
        scl_slope=float(scl_slope),
        scl_inter=float(scl_inter),
        qform_code=qform_code,
        sform_code=sform_code,
        affine=affine,
    )


def header_from_metadata(metadata: bytes) -> NiftiHeader:
    """Extracts a :class:`NiftiHeader` from a `.tmz` container's `metadata` bytes."""
    if not metadata.startswith(METADATA_TAG) or len(metadata) < len(METADATA_TAG) + 1 + 352:
        raise ValueError("Tomoz container does not carry a NIfTI-1 header in metadata")
    big_flag = metadata[len(METADATA_TAG)]
    if big_flag not in (0, 1):
        raise ValueError(f"invalid NIfTI endianness flag {big_flag}")
    hdr = parse_header(metadata[len(METADATA_TAG) + 1 :])
    if hdr.big_endian != bool(big_flag):
        raise ValueError("NIfTI metadata endianness flag does not match sizeof_hdr")
    return hdr


def build_header(
    shape_zyx: tuple[int, int, int],
    dtype: np.dtype[Any],
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    affine: np.ndarray | None = None,
    template: bytes | None = None,
    big_endian: bool | None = None,
) -> tuple[bytes, bool]:
    """Builds a valid NIfTI-1 header for `shape_zyx` and integer `dtype`.

    When `template` is provided (raw NIfTI-1 header bytes from the reference
    image), spatial orientation (`qform`, `sform`, `pixdim`, extensions) and
    endianness are preserved while updating `dim`, `datatype`, `bitpix` and
    resetting `scl_slope`/`scl_inter` to identity (`1.0`/`0.0`).
    """
    dt = np.dtype(dtype)
    if dt not in _CODE_FROM_DTYPE:
        raise TypeError(f"Tomoz NIfTI supports uint8/int8/uint16/int16, got {dt}")
    datatype, bitpix = _CODE_FROM_DTYPE[dt]
    d, h, w = (int(shape_zyx[0]), int(shape_zyx[1]), int(shape_zyx[2]))

    if template is not None:
        base = parse_header(template)
        be = base.big_endian if big_endian is None else big_endian
        if be != base.big_endian:
            raise ValueError("cannot change endianness when copying a template NIfTI header")
        endian = ">" if be else "<"
        buf = bytearray(base.raw)
        ndim = 2 if (base.ndim == 2 and d == 1) else 3
        struct.pack_into(f"{endian}8h", buf, 40, ndim, w, h, d, 1, 1, 1, 1)
        struct.pack_into(f"{endian}2h", buf, 70, datatype, bitpix)
        struct.pack_into(f"{endian}2f", buf, 112, 1.0, 0.0)
        return bytes(buf), be

    be = bool(big_endian) if big_endian is not None else False
    endian = ">" if be else "<"
    buf = bytearray(352)
    struct.pack_into(f"{endian}i", buf, 0, 348)
    struct.pack_into(f"{endian}8h", buf, 40, 3, w, h, d, 1, 1, 1, 1)
    struct.pack_into(f"{endian}2h", buf, 70, datatype, bitpix)
    sz, sy, sx = (float(spacing_zyx[0]), float(spacing_zyx[1]), float(spacing_zyx[2]))
    struct.pack_into(f"{endian}8f", buf, 76, 1.0, sx, sy, sz, 0.0, 0.0, 0.0, 0.0)
    struct.pack_into(f"{endian}f", buf, 108, 352.0)
    struct.pack_into(f"{endian}2f", buf, 112, 1.0, 0.0)
    buf[123] = 2  # NIFTI_UNITS_MM
    if affine is not None:
        aff = np.asarray(affine, dtype=np.float64)
        if aff.shape != (4, 4):
            raise ValueError(f"affine must be 4x4, got {aff.shape}")
        struct.pack_into(f"{endian}2h", buf, 252, 0, 1)  # sform_code = 1 (scanner anat)
        struct.pack_into(f"{endian}4f", buf, 280, *(float(v) for v in aff[0]))
        struct.pack_into(f"{endian}4f", buf, 296, *(float(v) for v in aff[1]))
        struct.pack_into(f"{endian}4f", buf, 312, *(float(v) for v in aff[2]))
    else:
        struct.pack_into(f"{endian}2h", buf, 252, 0, 1)
        struct.pack_into(f"{endian}4f", buf, 280, sx, 0.0, 0.0, 0.0)
        struct.pack_into(f"{endian}4f", buf, 296, 0.0, sy, 0.0, 0.0)
        struct.pack_into(f"{endian}4f", buf, 312, 0.0, 0.0, sz, 0.0)
    buf[344:348] = b"n+1\x00"
    return bytes(buf), be


def _check_datatype(p: Path, header: NiftiHeader) -> None:
    if header.datatype not in _DTYPE_FROM_CODE:
        raise TypeError(
            f"{p}: NIfTI {datatype_name(header.datatype)} ({header.bitpix}-bit) voxels are not supported; "
            "Tomoz compresses 8- and 16-bit integer volumes (uint8, int8, uint16, int16)"
        )
    bits = _DTYPE_FROM_CODE[header.datatype][1]
    if header.bitpix != bits:
        raise ValueError(f"{p}: NIfTI bitpix {header.bitpix} does not match {datatype_name(header.datatype)}")


def read_nifti_header(path: str | Path) -> NiftiHeader:
    """Reads the fixed 348-byte header of a `.nii` or `.nii.gz` file (and its
    extension flags) without reading the voxels.

    Raises:
        TypeError: the voxels are not 8- or 16-bit integers.
        ValueError: the file is not a valid single-file NIfTI-1 image.
    """
    p = Path(path)
    with p.open("rb") as raw_f:
        magic = raw_f.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    with opener(p, "rb") as f:
        fixed = f.read(352)
    if len(fixed) < 352:
        raise ValueError(f"{p}: truncated NIfTI-1 header")
    header = parse_header(fixed)
    _check_datatype(p, header)
    return header


def read_nifti(path: str | Path) -> tuple[np.ndarray, NiftiHeader]:
    """Reads an 8- or 16-bit integer `.nii` or `.nii.gz` file as `(array_zyx, header)`."""
    p = Path(path)
    with p.open("rb") as raw_f:
        magic = raw_f.read(2)
    is_gz = magic == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    with opener(p, "rb") as f:
        fixed = f.read(352)
        if len(fixed) < 352:
            raise ValueError(f"{p}: truncated NIfTI-1 header")
        hdr_probe = parse_header(fixed)
        _check_datatype(p, hdr_probe)
        extra_hdr = f.read(hdr_probe.vox_offset - 352) if hdr_probe.vox_offset > 352 else b""
        if len(extra_hdr) != hdr_probe.vox_offset - 352:
            raise ValueError(f"{p}: truncated NIfTI-1 extended header")
        full_hdr = parse_header(fixed + extra_hdr)

        base_dt, bits = _DTYPE_FROM_CODE[full_hdr.datatype]
        byte_width = bits // 8
        d, h, w = full_hdr.shape_zyx
        expected_bytes = d * h * w * byte_width
        if full_hdr.vox_offset + expected_bytes > _MAX_NIFTI_BYTES:
            raise ValueError(f"{p}: uncompressed NIfTI exceeds 4 GiB safety limit")
        voxel_bytes = f.read(expected_bytes + 1)
        if len(voxel_bytes) < expected_bytes:
            raise ValueError(f"{p}: voxel data truncated ({len(voxel_bytes)} < {expected_bytes} bytes)")
        if len(voxel_bytes) > expected_bytes:
            raise ValueError(f"{p}: unexpected trailing bytes after NIfTI voxel data")

    src_dt = base_dt.newbyteorder(">" if full_hdr.big_endian else "<")
    arr = np.frombuffer(voxel_bytes, dtype=src_dt).reshape(full_hdr.shape_zyx)
    # Convert to native-endian contiguous array for zero-copy coding.
    arr = np.ascontiguousarray(arr.astype(base_dt, copy=False))
    return arr, full_hdr


def write_nifti(path: str | Path, array_zyx: np.ndarray, header: NiftiHeader) -> None:
    """Writes `(array_zyx, header)` back to `.nii` or `.nii.gz` (byte-exact for `.nii`)."""
    p = Path(path)
    arr = np.asarray(array_zyx)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.shape != header.shape_zyx:
        raise ValueError(f"array shape {arr.shape} does not match header shape {header.shape_zyx}")
    if header.datatype not in _DTYPE_FROM_CODE:
        raise TypeError(f"unsupported NIfTI datatype {header.datatype}")
    base_dt, _ = _DTYPE_FROM_CODE[header.datatype]
    out_dt = base_dt.newbyteorder(">" if header.big_endian else "<")
    payload = np.ascontiguousarray(arr.astype(out_dt, copy=False)).tobytes()

    if p.name.endswith(".gz"):
        with gzip.open(p, "wb") as f:
            f.write(header.raw)
            f.write(payload)
    else:
        with p.open("wb") as f:
            f.write(header.raw)
            f.write(payload)


def encode_nifti(
    src: str | Path,
    dst: str | Path | None = None,
    *,
    slab: int = 32,
    stripe: int = 512,
    packing: bool = True,
    profile: str = "balanced",
    models: Any = None,
    threads: int | None = None,
    version: int | None = None,
) -> bytes:
    """Compresses a `.nii` / `.nii.gz` file to `.tmz` bytes (and writes `dst` if given)."""
    arr, hdr = read_nifti(src)
    data = _tomoz.encode(
        arr,
        slab=slab,
        stripe=stripe,
        packing=packing,
        metadata=hdr.to_metadata(),
        profile=profile,
        models=models,
        threads=threads,
        version=version,
    )
    if dst is not None:
        Path(dst).write_bytes(data)
    return data


def decode_nifti(
    src: str | Path | bytes,
    dst: str | Path | None = None,
    *,
    models: Any = None,
    verify: bool = True,
    max_samples: int | None = None,
    threads: int | None = None,
    apply_scaling: bool = False,
    s3_client: S3Client | None = None,
) -> tuple[np.ndarray, NiftiHeader]:
    """Decodes a NIfTI-tagged `.tmz` container to `(array_zyx, NiftiHeader)`.

    `src` may be raw `.tmz` bytes, a local `.tmz` file, a lightweight `TMZS3`
    stub `.tmz` file, or an `s3://` / `http(s)://` URI. If `dst` is provided,
    writes the restored `.nii` or `.nii.gz` file. When `apply_scaling=True` and
    the NIfTI header declares a non-identity `scl_slope`/`scl_inter`, returns
    `float32` scaled intensities.
    """
    raw_bytes = resolve_tmz_bytes(src, client=s3_client)
    info = _tomoz.info(raw_bytes)
    hdr = header_from_metadata(info["metadata"])
    arr = _tomoz.decode(
        raw_bytes,
        models=models,
        verify=verify,
        max_samples=max_samples,
        threads=threads,
    )
    if dst is not None:
        write_nifti(dst, arr, hdr)
    if apply_scaling and hdr.has_scaling:
        arr = arr.astype(np.float32) * np.float32(hdr.scl_slope) + np.float32(hdr.scl_inter)
    return arr, hdr
