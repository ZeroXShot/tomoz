import numpy as np
import pytest
import tomoz


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16])
def test_roundtrip(dtype):
    info = np.iinfo(dtype)
    rng = np.random.default_rng(0)
    base = np.linspace(info.min, info.max, 3 * 20 * 30).reshape(3, 20, 30)
    v = np.clip(base + rng.integers(-3, 4, base.shape), info.min, info.max).astype(dtype)
    data = tomoz.encode(v)
    back = tomoz.decode(data)
    assert back.dtype == v.dtype
    assert np.array_equal(back, v)
    assert tomoz.info(data)["shape"] == v.shape


def test_two_dimensional_and_metadata():
    v = (np.arange(40 * 50) % 1000).astype(np.uint16).reshape(40, 50)
    data = tomoz.encode(v, bits=12, metadata=b"hello")
    assert np.array_equal(tomoz.decode(data)[0], v)
    assert tomoz.info(data)["metadata"] == b"hello"


def test_decode_slices_and_max_samples():
    v = (np.arange(10 * 16 * 16) % 4096).astype(np.uint16).reshape(10, 16, 16)
    data = tomoz.encode(v, slab=4)
    part = tomoz.decode_slices(data, 3, 7)
    assert part.shape == (4, 16, 16)
    assert np.array_equal(part, v[3:7])
    with pytest.raises(ValueError):
        tomoz.decode(data, max_samples=100)
    with pytest.raises(ValueError):
        tomoz.decode_slices(data, 5, 5)


def test_models_role_validation():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "tomoz-codec" / "models"
    m2 = (root / "tz1-2d.tzm").read_bytes()
    m3 = (root / "tz1-3d.tzm").read_bytes()
    assert tomoz.Models(m2, m3).ids[0] != ""
    with pytest.raises(ValueError):
        tomoz.Models(m3, m2)


def test_profiles():
    v = (np.arange(4 * 24 * 24) % 4096).astype(np.uint16).reshape(4, 24, 24)
    seen = set()
    for profile in ("fast", "balanced", "max"):
        # The neural profiles write the newest version, TMZ3, by default.
        data = tomoz.encode(v, profile=profile)
        info = tomoz.info(data)
        assert info["version"] == 3
        assert info["predictor"] == "neural"
        assert info["channels"] == 1
        seen.add((info["model_2d"], info["model_3d"]))
        assert np.array_equal(tomoz.decode(data), v)
        assert tomoz.builtin_models(profile=profile)["3d"] == tomoz.builtin_models(profile)["3d"]
        # The older ones stay available.
        for version in (1, 2):
            older = tomoz.encode(v, profile=profile, version=version)
            info = tomoz.info(older)
            assert info["version"] == version
            assert info["predictor"] == "neural"
            assert np.array_equal(tomoz.decode(older), v)
    assert len(seen) == 3
    with pytest.raises(ValueError):
        tomoz.encode(v, version=4)
    # TMZ2 turbo
    turbo = tomoz.encode(v, profile="turbo")
    tinfo = tomoz.info(turbo)
    assert tinfo["version"] == 2
    assert tinfo["predictor"] == "turbo"
    assert np.array_equal(tomoz.decode(turbo), v)
    with pytest.raises(ValueError):
        tomoz.encode(v, profile="invalid")


def test_rgb_ycocgr_and_16bit_roundtrip():
    rng = np.random.default_rng(7)
    rgb8 = rng.integers(0, 256, size=(4, 20, 28, 3), dtype=np.uint8)
    for profile, version in (("turbo", 2), ("fast", 3)):
        data = tomoz.encode(rgb8, slab=2, profile=profile)
        info = tomoz.info(data)
        assert info["version"] == version
        assert info["channels"] == 3
        assert info["color_transform"] == "ycocg-r"
        assert info["shape"] == (4, 20, 28, 3)
        back = tomoz.decode(data)
        assert back.dtype == np.uint8
        assert np.array_equal(back, rgb8)
        part = tomoz.decode_slices(data, 1, 3)
        assert np.array_equal(part, rgb8[1:3])

    # Single 2-D RGB image via rgb=True
    img2d = rgb8[0]
    data2d = tomoz.encode(img2d, profile="turbo", rgb=True)
    assert np.array_equal(tomoz.decode(data2d)[0], img2d)

    # Full 16-bit RGB uses direct planes (no i16 overflow)
    rgb16 = rng.integers(0, 65536, size=(2, 16, 20, 3), dtype=np.uint16)
    data16 = tomoz.encode(rgb16, profile="turbo")
    assert tomoz.info(data16)["color_transform"] == "none"
    assert np.array_equal(tomoz.decode(data16), rgb16)


def test_errors():
    with pytest.raises(TypeError):
        tomoz.encode(np.zeros((2, 2), np.float32))
    with pytest.raises(ValueError):
        tomoz.encode(np.zeros((2, 2, 2, 2), np.uint16))
    with pytest.raises(ValueError):
        tomoz.decode(b"not a tomoz file")
