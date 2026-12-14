import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tomoz.nifti import (
    build_header,
    decode_nifti,
    encode_nifti,
    header_from_metadata,
    parse_header,
    read_nifti,
    write_nifti,
)
from tomoz.nnunet import (
    TomozIO,
    convert_raw_dataset,
    install_reader,
    uninstall_reader,
    verify_raw_dataset,
)


def _sample_volume(seed: int = 0, shape=(12, 32, 40), dtype=np.int16):
    rng = np.random.default_rng(seed)
    info = np.iinfo(dtype)
    lo = max(info.min, -1000)
    hi = min(info.max, 2000)
    return rng.integers(lo, hi, size=shape, dtype=dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16])
@pytest.mark.parametrize("big_endian", [False, True])
def test_nifti_tmz_roundtrip_all_dtypes_and_endianness(tmp_path: Path, dtype, big_endian):
    arr = _sample_volume(seed=7, shape=(6, 16, 20), dtype=dtype)
    spacing = (2.5, 0.75, 0.75)
    affine = np.array(
        [
            [0.75, 0.0, 0.0, -10.0],
            [0.0, 0.75, 0.0, -20.0],
            [0.0, 0.0, 2.5, 5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    raw_hdr, be = build_header(
        arr.shape, arr.dtype, spacing_zyx=spacing, affine=affine, big_endian=big_endian
    )
    assert be is big_endian
    hdr = parse_header(raw_hdr)
    nii_path = tmp_path / "scan.nii"
    write_nifti(nii_path, arr, hdr)

    tmz_path = tmp_path / "scan.tmz"
    encode_nifti(nii_path, tmz_path)

    restored_nii = tmp_path / "restored.nii"
    arr_back, hdr_back = decode_nifti(tmz_path, restored_nii)
    assert arr_back.dtype == arr.dtype
    assert np.array_equal(arr_back, arr)
    assert np.allclose(hdr_back.spacing_zyx, spacing)
    assert np.allclose(hdr_back.affine, affine)
    assert restored_nii.read_bytes() == nii_path.read_bytes()


def test_nifti_cli_interoperability(tmp_path: Path):
    """Files encoded with Rust `tomoz encode` load cleanly via TomozIO and vice versa."""
    cli = Path(__file__).resolve().parents[3] / "target" / "release" / "tomoz"
    if not cli.is_file():
        pytest.skip("release tomoz CLI binary not built")

    arr = _sample_volume(seed=42, shape=(8, 24, 28), dtype=np.int16)
    spacing = (3.0, 0.9, 0.9)
    raw_hdr, _ = build_header(arr.shape, arr.dtype, spacing_zyx=spacing)
    nii_gz = tmp_path / "from_cli.nii.gz"
    write_nifti(nii_gz, arr, parse_header(raw_hdr))

    cli_tmz = tmp_path / "from_cli.tmz"
    subprocess.run([str(cli), "encode", str(nii_gz), "-o", str(cli_tmz)], check=True)

    io = TomozIO()
    imgs, props = io.read_images([str(cli_tmz)])
    assert imgs.shape == (1, 8, 24, 28)
    assert np.array_equal(imgs[0], arr)
    assert np.allclose(props["spacing"], spacing)

    # Write a segmentation via TomozIO and decode it with the Rust CLI to .nii.
    seg = (arr > 0).astype(np.uint8)
    seg_tmz = tmp_path / "seg.tmz"
    io.write_seg(seg[np.newaxis, ...], str(seg_tmz), props)
    seg_nii = tmp_path / "seg_restored.nii"
    subprocess.run([str(cli), "decode", str(seg_tmz), "-o", str(seg_nii)], check=True)
    seg_back, seg_hdr = read_nifti(seg_nii)
    assert seg_back.dtype == np.uint8
    assert np.array_equal(seg_back, seg)
    assert np.allclose(seg_hdr.spacing_zyx, spacing)


def test_tomoz_io_multichannel_and_scaling(tmp_path: Path):
    import struct

    ch0 = _sample_volume(seed=1, shape=(5, 16, 16), dtype=np.int16)
    ch1 = _sample_volume(seed=2, shape=(5, 16, 16), dtype=np.int16)
    spacing = (2.0, 1.0, 1.0)
    raw_hdr, _ = build_header(ch0.shape, ch0.dtype, spacing_zyx=spacing)
    # Set non-identity scl_slope=0.5, scl_inter=-10.0 on channel 1.
    hdr1_mut = bytearray(raw_hdr)
    struct.pack_into("<2f", hdr1_mut, 112, 0.5, -10.0)

    p0 = tmp_path / "case_0000.nii.gz"
    p1 = tmp_path / "case_0001.nii.gz"
    write_nifti(p0, ch0, parse_header(raw_hdr))
    write_nifti(p1, ch1, parse_header(bytes(hdr1_mut)))

    t0 = tmp_path / "case_0000.tmz"
    t1 = tmp_path / "case_0001.tmz"
    encode_nifti(p0, t0)
    encode_nifti(p1, t1)

    io = TomozIO()
    stacked, props = io.read_images([str(t0), str(t1)])
    assert stacked.shape == (2, 5, 16, 16)
    assert stacked.dtype == np.float32
    assert np.allclose(stacked[0], ch0.astype(np.float32))
    assert np.allclose(stacked[1], ch1.astype(np.float32) * 0.5 - 10.0)
    assert np.allclose(props["spacing"], spacing)

    # Mismatched spacing must raise ValueError.
    raw_hdr_bad, _ = build_header(ch0.shape, ch0.dtype, spacing_zyx=(5.0, 1.0, 1.0))
    p_bad = tmp_path / "bad.nii"
    write_nifti(p_bad, ch0, parse_header(raw_hdr_bad))
    t_bad = tmp_path / "bad.tmz"
    encode_nifti(p_bad, t_bad)
    with pytest.raises(ValueError, match="spacing mismatch"):
        io.read_images([str(t0), str(t_bad)])


def test_convert_and_verify_raw_dataset(tmp_path: Path):
    src = tmp_path / "Dataset001_Raw"
    dst = tmp_path / "Dataset001_TMZ"
    (src / "imagesTr").mkdir(parents=True)
    (src / "labelsTr").mkdir(parents=True)

    arr = _sample_volume(seed=9, shape=(10, 24, 24), dtype=np.int16)
    seg = (arr > 500).astype(np.uint8)
    raw_hdr_img, _ = build_header(arr.shape, arr.dtype, spacing_zyx=(2.5, 0.8, 0.8))
    raw_hdr_seg, _ = build_header(seg.shape, seg.dtype, spacing_zyx=(2.5, 0.8, 0.8))
    write_nifti(src / "imagesTr" / "case01_0000.nii.gz", arr, parse_header(raw_hdr_img))
    write_nifti(src / "labelsTr" / "case01.nii.gz", seg, parse_header(raw_hdr_seg))
    (src / "dataset.json").write_text(
        json.dumps({"file_ending": ".nii.gz", "numTraining": 1}),
        encoding="utf-8",
    )

    rep = convert_raw_dataset(src, dst, verify=True, profile="fast")
    assert rep.converted == 2
    assert rep.skipped_float == []
    assert verify_raw_dataset(dst) == 2

    meta = json.loads((dst / "dataset.json").read_text(encoding="utf-8"))
    assert meta["file_ending"] == ".tmz"
    assert meta["overwrite_image_reader_writer"] == "TomozIO"

    # TomozIO must decode datasets converted with any profile transparently and
    # match SimpleITKIO/NibabelIO conventions (float32 + list spacing).
    io = TomozIO()
    imgs, props = io.read_images([str(dst / "imagesTr" / "case01_0000.tmz")])
    assert imgs.dtype == np.float32
    assert isinstance(props["spacing"], list)
    assert np.array_equal(imgs[0], arr)
    assert np.allclose(props["spacing"], (2.5, 0.8, 0.8))

    seg_read, _ = io.read_seg(str(dst / "labelsTr" / "case01.tmz"))
    assert seg_read.dtype == np.float32
    # nnU-Net v2's crop_to_nonzero writes -1 in-place into seg.
    seg_read[seg_read == 0] = -1
    assert np.any(seg_read == -1)


def test_install_and_uninstall_reader_shim(tmp_path: Path):
    fake_imageio = tmp_path / "imageio"
    fake_imageio.mkdir()
    shim = install_reader(fake_imageio)
    assert shim.is_file()
    assert "TomozIO" in shim.read_text(encoding="utf-8")
    assert uninstall_reader(fake_imageio) is True
    assert not shim.exists()
    assert uninstall_reader(fake_imageio) is False


def test_non_nifti_metadata_rejected():
    with pytest.raises(ValueError, match="NIfTI-1"):
        header_from_metadata(b"not-nifti")


def test_convert_refuses_unsupported_datatypes_before_writing(tmp_path: Path):
    import struct

    from tomoz.nnunet import UnsupportedDatasetError

    src = tmp_path / "Dataset002_Raw"
    dst = tmp_path / "Dataset002_TMZ"
    (src / "imagesTr").mkdir(parents=True)
    good = _sample_volume(seed=3, shape=(4, 8, 8), dtype=np.int16)
    raw_hdr, _ = build_header(good.shape, good.dtype)
    write_nifti(src / "imagesTr" / "case01_0000.nii.gz", good, parse_header(raw_hdr))
    # An int32 image (NIfTI datatype 8): not a float, and not supported either.
    hdr32 = bytearray(raw_hdr)
    struct.pack_into("<2h", hdr32, 70, 8, 32)
    voxels = np.arange(4 * 8 * 8, dtype="<i4").tobytes()
    (src / "imagesTr" / "case02_0000.nii").write_bytes(bytes(hdr32) + voxels)
    (src / "dataset.json").write_text(json.dumps({"file_ending": ".nii.gz"}), encoding="utf-8")

    with pytest.raises(UnsupportedDatasetError) as err:
        convert_raw_dataset(src, dst)
    assert [name for name, _ in err.value.problems] == ["imagesTr/case02_0000.nii"]
    assert "int32" in str(err.value)
    assert not dst.exists(), "nothing is written when a file cannot be converted"

    # A header whose bitpix contradicts its datatype is reported too.
    bad = bytearray(raw_hdr)
    struct.pack_into("<2h", bad, 70, 4, 8)
    (src / "imagesTr" / "case02_0000.nii").write_bytes(bytes(bad) + good.tobytes())
    with pytest.raises(UnsupportedDatasetError, match="bitpix 8 does not match int16"):
        convert_raw_dataset(src, dst)
