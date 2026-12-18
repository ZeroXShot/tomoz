"""Learned lossless compression for medical image volumes.

>>> import numpy as np, tomoz
>>> v = (np.arange(4 * 32 * 32) % 97).astype(np.uint16).reshape(4, 32, 32)
>>> bool(np.array_equal(tomoz.decode(tomoz.encode(v)), v))
True
"""

from . import nifti, nnunet, s3
from ._tomoz import (
    Models,
    __version__,
    builtin_models,
    decode,
    decode_slices,
    encode,
    info,
    pack_dicom,
    unpack_dicom,
)

__all__ = [
    "Models",
    "__version__",
    "builtin_models",
    "decode",
    "decode_slices",
    "encode",
    "info",
    "nifti",
    "nnunet",
    "pack_dicom",
    "s3",
    "unpack_dicom",
]
