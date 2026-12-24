"""Golden vectors of the TZ2 family: predictions of the Python reference that
the Rust codec must reproduce exactly (``crates/tomoz-codec/tests/golden.rs``).

As those of TZ1 (:mod:`tomoz_lab.golden`), some use random networks with large
weights, which are embedded in the file, and the others the released models of
each profile. The output layers are moved to random points.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..golden import DEFAULT_MODELS_DIR, structured_volume
from . import context as C
from .export import model_bytes, read_model
from .network import IntegerModel, Moves

#: Model files of the built-in predictor profiles, by profile name.
PROFILE_MODELS = {
    "fast": ("tz2-fast-2d.tzm", "tz2-fast-3d.tzm"),
    "balanced": ("tz2-2d.tzm", "tz2-3d.tzm"),
    "max": ("tz2-max-2d.tzm", "tz2-max-3d.tzm"),
}
#: Least log-scale at which this encoder uses the zero flag, and the limits
#: beyond which log-scales make no difference.
ZERO_FROM = 4
LOWEST, HIGHEST = -16, 119


def random_model(hidden: tuple[int, ...], directions: int, rng: np.random.Generator) -> IntegerModel:
    """A network whose outputs are of the order of those of trained ones."""

    def layer(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
        w = rng.integers(-60, 61, size=(n_out, n_in)).astype(np.int8)
        return w, rng.integers(-3000, 3001, size=n_out).astype(np.int32)

    widths = (C.INPUTS, *hidden)
    layers = [(*layer(widths[i], widths[i + 1]), 9) for i in range(len(hidden))]
    w, b = layer(widths[-1] + C.INPUTS, C.OUTPUTS)
    moves = Moves(
        6,
        rng.integers(-60, 61, size=(directions, *w.shape)).astype(np.int8),
        rng.integers(-9000, 9001, size=(directions, C.OUTPUTS)).astype(np.int32),
    )
    return IntegerModel(layers, (w, b, np.array([3, 2, 4, -1, 5, 6, 4, 4])), moves)


def case(rng: np.random.Generator, shape: tuple[int, int, int], max_value: int, models: dict) -> dict:
    vol = structured_volume(rng, shape, max_value)
    # The whole range is present, so that the codec maps values with offset 0.
    vol[-1, -1, -1], vol[-1, -1, -2] = max_value, 0
    points = {k: rng.integers(-40, 41, size=len(m.moves.weights)) for k, m in models.items()}
    moved = {k: m.at(points[k]) for k, m in models.items()}
    traces = C.predictions(vol, moved, ZERO_FROM)
    return {
        "shape": list(shape),
        "bits": int(max_value).bit_length(),
        "samples": vol.reshape(-1).tolist(),
        "points": [points[2].tolist(), points[3].tolist()],
        # Without a prediction for the samples that the flat flag codes.
        "traces": [
            [how, mu, min(max(ls, LOWEST), HIGHEST) if how != C.FLAT else 0]
            for _, _, _, how, mu, ls in traces
        ],
    }


def write(path: Path, seed: int = 11, models_dir: Path = DEFAULT_MODELS_DIR) -> None:
    rng = np.random.default_rng(seed)
    cases = []
    for shape, max_value, hidden, directions in (
        ((4, 11, 37), 4095, ((16,), (32, 16)), (3, 5)),
        ((3, 9, 13), 255, ((24, 16), (48,)), (0, 31)),
        ((2, 7, 18), 65535, ((16, 16, 16), (16,)), (2, 2)),
    ):
        models = {k: random_model(hidden[i], directions[i], rng) for i, k in enumerate((2, 3))}
        files = {f"model_{k}d": model_bytes(k, f"golden-{k}d", m).hex() for k, m in models.items()}
        cases.append({**case(rng, shape, max_value, models), **files})
    for profile, names in PROFILE_MODELS.items():
        models = {
            k: read_model((models_dir / name).read_bytes())[2] for k, name in zip((2, 3), names, strict=True)
        }
        cases.append({**case(rng, (4, 11, 38), 4095, models), "profile": profile})
    path.write_text(json.dumps({"cases": cases}, separators=(",", ":")) + "\n")
