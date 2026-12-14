# Built-in models (TZ1)

Tomoz ships three predictor profiles (`fast`, `balanced` and `max`), all using
the standard `TMZ1` v1 container format and registered together in
`ModelSet::builtin_registry()`, so every decoder since Tomoz 0.3 handles all
three transparently (Tomoz 0.1 and 0.2 ship only the `balanced` models).

| Profile | File | Kind | Identifier | Network | Size |
|---|---|---|---|---|---|
| `fast` | `tz1-fast-2d.tzm` | 2-D: 2-D images and first slice of each tile | `5699566c1a2a843a532bd57c8c553f3d` | 12-16-6 | 1,197 B |
| `fast` | `tz1-fast-3d.tzm` | 3-D: every other slice | `5beca8a24830dff2455dbd14d24f98db` | 30-16-6 | 1,485 B |
| `balanced` *(default)* | `tz1-2d.tzm` | 2-D: 2-D images and first slice of each tile | `78f954e342dbbd3eef09fc52ab780e42` | 12-48-48-6 | 4,401 B |
| `balanced` *(default)* | `tz1-3d.tzm` | 3-D: every other slice | `fe411d9822c41fac88240c959e0e48ea` | 30-48-48-6 | 5,265 B |
| `max` | `tz1-max-2d.tzm` | 2-D: 2-D images and first slice of each tile | `7f0c4d92168e4efa611a18fd7a19e31e` | 12-96-96-6 | 12,565 B |
| `max` | `tz1-max-3d.tzm` | 3-D: every other slice | `73ddd2d46b7276035bfe3d8261f9e75a` | 30-96-96-6 | 14,293 B |

The identifier is the first 16 bytes of the file's SHA-256; containers name
the models they were coded with, so these files can never change without
changing the identifiers (a test pins them). Total size of all six built-in
models combined is 39.2 KiB.

## Provenance

Every built-in model was trained strictly on the 81-volume training split of
the TZ1 manifest (`lab/manifests/tz1.json`: 17 public TCIA collections under
CC BY 3.0/4.0; attribution in [NOTICE](../../../NOTICE)), completely disjoint
from all evaluation cohorts (TCIA test, CHAOS and MosMedData).

```sh
cd lab
uv run tomoz-lab fetch --manifest manifests/tz1.json --out ../data/tz1 --split train

# balanced (default, unchanged from v0.1/v0.2):
uv run --extra train tomoz-lab train --data ../data/tz1 --out models --threads 3

# fast (single 16-unit hidden layer, multi-spacing slice-stride augmentation):
uv run --extra train tomoz-lab train --data ../data/tz1 --out models-fast \
  --hidden 16 --steps 12000 --quant-steps 4000 --per-slice 3000 --slices-2d 8 \
  --thick-strides 2,3,4 --thick-ratio 0.2 --weight-quantile 0.995 \
  --name-prefix tz1-fast --threads 4

# max 3-D (96×96 MLP, multi-spacing slice-stride augmentation + outlier-aware QAT):
uv run --extra train tomoz-lab train --data ../data/tz1 --out models-max-3d \
  --hidden 96,96 --steps 16000 --quant-steps 5000 --per-slice 3000 \
  --thick-strides 2,3,4 --thick-ratio 0.25 --weight-quantile 0.995 \
  --kinds 3 --name-prefix tz1-max --threads 4

# max 2-D (96×96 MLP, radiography-balanced 2-D sampling + outlier-aware QAT):
uv run --extra train tomoz-lab train --data ../data/tz1 --out models-max-2d \
  --hidden 96,96 --steps 16000 --quant-steps 5000 --per-slice 12000 --slices-2d 2 \
  --weight-quantile 0.995 --kinds 2 --name-prefix tz1-max --threads 4
```

Validation on held-out samples of the 81 training volumes (note: validation
sets reflect each model's sampling distribution, so cross-profile comparisons
should use the held-out test benchmarks in [docs/evaluation.md](../../../docs/evaluation.md)):

| Model | Float | Integer (shipped) |
|---|---|---|
| `tz1-fast-3d` (30-16-6) | 5.402 bits/sample | 5.433 bits/sample |
| `tz1-fast-2d` (12-16-6) | 6.680 bits/sample | 6.697 bits/sample |
| `tz1-3d` (30-48-48-6) | 5.156 bits/sample | 5.207 bits/sample |
| `tz1-2d` (12-48-48-6) | 7.009 bits/sample | 7.030 bits/sample |
| `tz1-max-3d` (30-96-96-6) | 5.141 bits/sample | 5.171 bits/sample |
| `tz1-max-2d` (12-96-96-6) | 7.410 bits/sample | 7.423 bits/sample |

`training-report.json` is the report (`report.json`) `tomoz-lab train` wrote for the
`balanced` models (hyper-parameters, training volumes, loss history); the
reports of the `fast` and `max` runs were not kept, so their figures above
are as recorded when they were trained. The report now gives
the validation figure on samples held out from checkpoint selection and
prior estimation (`validation_bits_per_sample`), separately from the
samples used for those choices (`selection_bits_per_sample`).

What does not depend on training is checked for every profile: the
conformance cases (`tests/conformance/cases.json`) pin the containers each
profile produces on every platform and kernel, the golden vectors
(`tests/golden/predictions.json`) check the shipped networks against the
Python reference prediction by prediction, and `eval/tz1/profiles.csv`
reproduces the test-set results byte for byte.

PyTorch on CPU is deterministic for a fixed thread count; retraining on
another machine gives models of equivalent quality but not necessarily the
same bytes. Containers record model identifiers, so a decoder with the
shipped models always decodes containers made with them.
