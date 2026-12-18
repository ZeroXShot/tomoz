# tomoz (Python)

Python bindings of [Tomoz](https://github.com/ZeroXShot/tomoz), the learned
lossless codec for medical image volumes.

```python
import numpy as np
import tomoz

volume = np.load("ct.npy")            # (slices, rows, columns), int16/uint16/uint8/int8
data = tomoz.encode(volume)           # profile="balanced" (default), "turbo", "fast", or "max" (TMZ2)
assert np.array_equal(tomoz.decode(data), volume)
slab = tomoz.decode_slices(data, 40, 42)
print(tomoz.info(data)["bits_per_sample"])
```

DICOM archives restore every file byte for byte:

```python
archive, report = tomoz.pack_dicom([("1.dcm", open("1.dcm", "rb").read())])
files = tomoz.unpack_dicom(archive)   # [(name, bytes)]
```

NIfTI-1 and [nnU-Net v2](../../docs/nnunet.md) integration:

```sh
tomoz-nnunet install
tomoz-nnunet convert "$nnUNet_raw/Dataset001_Task" --out "$nnUNet_raw/Dataset002_Task_TMZ"
```

```python
from tomoz.nifti import encode_nifti, decode_nifti
from tomoz.nnunet import TomozIO

encode_nifti("scan_0000.nii.gz", "scan_0000.tmz")
io = TomozIO()
images, properties = io.read_images(["scan_0000.tmz"])
```
