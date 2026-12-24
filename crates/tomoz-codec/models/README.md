# Built-in models

Tomoz ships two families of models for its predictor profiles (`fast`,
`balanced` and `max`): TZ2, which codes `TMZ3` containers, and TZ1, which codes
`TMZ2` and `TMZ1`. All of them are registered in
`ModelSet::builtin_registry()`, so that a decoder finds those of any container.

## TZ2

| Profile | File | Kind | Identifier | Hidden layers | Size |
|---|---|---|---|---|---|
| `fast` | `tz2-fast-2d.tzm` | 2-D: 2-D images and first slice of each tile | `b64510cdb575d165aae6e65898b3098f` | 16 | 7,692 B |
| `fast` | `tz2-fast-3d.tzm` | 3-D: every other slice | `c3ea6d786bb5a24e3a7ae457e5123693` | 16 | 7,692 B |
| `balanced` *(default)* | `tz2-2d.tzm` | 2-D | `4594ef98a339a290352afd2391f4cb89` | 48-48 | 15,696 B |
| `balanced` *(default)* | `tz2-3d.tzm` | 3-D | `b3027f47098888aa9aabcf1fda56ba4b` | 48-48 | 15,696 B |
| `max` | `tz2-max-2d.tzm` | 2-D | `1816cb12bf9058ceddc0a72ec6b465a8` | 96-96 | 31,060 B |
| `max` | `tz2-max-3d.tzm` | 3-D | `f2460def0a5014e1d879140a7fea39df` | 96-96 | 31,060 B |

All have 32 inputs, which the output layer also sees, 8 outputs and 16
directions in which encoders move that layer to suit each tile
([ADR 0007](../../../docs/decisions/0007-adapted-networks.md)).

They were trained on the same 81 volumes as TZ1:

```sh
cd lab
uv run tomoz-lab fetch --manifest manifests/tz1.json --out ../data/tz1 --split train

uv run --extra train tomoz-lab train-tz2 --data ../data/tz1 --out models \
  --name-prefix tz2-fast --hidden 16 --steps 24000 --quant-steps 8000 --threads 2
uv run --extra train tomoz-lab train-tz2 --data ../data/tz1 --out models --kinds 3 \
  --name-prefix tz2 --hidden 48,48 --steps 50000 --quant-steps 14000 \
  --rounds 64 --crops 60 --crops-2d 160 --threads 2
uv run --extra train tomoz-lab train-tz2 --data ../data/tz1 --out models --kinds 2 \
  --name-prefix tz2 --hidden 48,48 --steps 40000 --quant-steps 12000 \
  --rounds 64 --crops 60 --crops-2d 160 --threads 2
uv run --extra train tomoz-lab train-tz2 --data ../data/tz1 --out models --kinds 3 \
  --name-prefix tz2-max --hidden 96,96 --steps 20000 --quant-steps 6000 --threads 2
uv run --extra train tomoz-lab train-tz2 --data ../data/tz1 --out models --kinds 2 \
  --name-prefix tz2-max --hidden 96,96 --steps 40000 --quant-steps 12000 \
  --rounds 64 --crops 60 --crops-2d 160 --threads 2
```

Validation on held-out crops of those volumes, without adaptation:

| Model | Float | Integer (shipped) |
|---|---|---|
| `tz2-fast-3d` | 5.635 bits/sample | 5.632 bits/sample |
| `tz2-fast-2d` | 5.994 bits/sample | 5.985 bits/sample |
| `tz2-3d` | 5.443 bits/sample | 5.458 bits/sample |
| `tz2-2d` | 5.822 bits/sample | 5.828 bits/sample |
| `tz2-max-3d` | 5.404 bits/sample | 5.416 bits/sample |
| `tz2-max-2d` | 5.797 bits/sample | 5.819 bits/sample |

The crops are not those of the TZ1 figures below, so the two tables do not
compare. A longer training of `tz2-max-3d` (50,000 + 14,000 steps) reached 5.415
but gave larger files on training volumes, so the shorter one ships. The test
series took no part in any choice. `training-report-tz2.json` has the report of
each model.

## TZ1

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
changing the identifiers (a test pins them). The six TZ1 models take 39.2 KiB
and the six TZ2 ones 106.3 KiB.

### Provenance

Every TZ1 model was trained strictly on the 81-volume training split of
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
Python reference prediction by prediction (`tz2.json` those of TZ2), and
`eval/tz1/profiles.csv` (`TMZ3`) and `eval/tz1/profiles-v2.csv` (`TMZ2`)
reproduce the test-set results byte for byte.

PyTorch on CPU is deterministic for a fixed thread count, but retraining with
another version or build of it, or on another machine, gives models of equivalent
quality and not necessarily the same bytes. TZ1 was trained with PyTorch 2.14.1,
which `lab/uv.lock` pinned until Tomoz 0.5.0: use the lab of that tag to retrain
it. TZ2 was trained with 2.15.0 (CUDA 13.2 build, on the CPU) and NumPy 2.5.5;
the CPU build in the lock gives a `tz2-fast-2d` that validates at 5.988 bits/sample
instead of 5.985. Containers record model identifiers, so a decoder with the
shipped models always decodes containers made with them.
