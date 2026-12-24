"""The TZM2 model file, defined by ``crates/tomoz-codec/src/model.rs``.

``"TZM2"``, kind (u8: 2 or 3), eight output shifts (i8), length of the name
(u8), name, and the network as ``crates/tomoz-nn`` serialises it. Then the
directions that encoders move the output layer in: their number (u8), the
power of two that divides the moves (u8), and what each adds to the weights
(i8, output by output) and to the biases (i32). Bitstreams name a model by the
first 16 bytes of the SHA-256 of its file.
"""

from __future__ import annotations

import struct

import numpy as np

from ..export import ACC_BOUND
from . import context as C
from .network import IntegerModel, Moves

MAGIC = b"TZM2"


def model_bytes(kind: int, name: str, model: IntegerModel) -> bytes:
    if kind not in (2, 3):
        raise ValueError("kind is 2 (2-D) or 3 (3-D)")
    raw = name.encode()
    if len(raw) > 64:
        raise ValueError("model name longer than 64 bytes")
    out = bytearray(MAGIC)
    out += struct.pack("<B8bB", kind, *(int(s) for s in model.shift), len(raw)) + raw
    out.append(len(model.hidden) + 1)
    for i, (w, b, shift) in enumerate([*model.hidden, (*model.output[:2], None)]):
        n_out, n_in = w.shape
        # Only hidden activations are never negative.
        max_in = 127 if 0 < i < len(model.hidden) else 128
        bound = np.abs(b.astype(np.int64)) + np.abs(w.astype(np.int64)).sum(axis=1) * max_in
        if bound.max() > ACC_BOUND:
            raise ValueError(f"layer {i}: accumulator bound {bound.max()} exceeds 2^30")
        out += struct.pack("<HHBB", n_in, n_out, 0 if shift is None else shift, 0 if shift is None else 1)
        out += w.astype(np.int8).tobytes()
        out += b.astype("<i4").tobytes()
    moves = model.moves
    out += struct.pack("<BB", len(moves.weights), moves.shift)
    for w, b in zip(moves.weights, moves.bias, strict=True):
        out += w.astype(np.int8).tobytes()
        out += b.astype("<i4").tobytes()
    return bytes(out)


def read_model(data: bytes) -> tuple[int, str, IntegerModel]:
    if data[:4] != MAGIC:
        raise ValueError("not a TZM2 model")
    kind, *shifts, name_len = struct.unpack_from("<B8bB", data, 4)
    pos = 14
    name = data[pos : pos + name_len].decode()
    pos += name_len
    count = data[pos]
    pos += 1
    layers = []
    for _ in range(count):
        n_in, n_out, shift, _ = struct.unpack_from("<HHBB", data, pos)
        pos += 6
        w = np.frombuffer(data, dtype=np.int8, count=n_in * n_out, offset=pos).reshape(n_out, n_in).copy()
        pos += n_in * n_out
        b = np.frombuffer(data, dtype="<i4", count=n_out, offset=pos).astype(np.int32)
        pos += 4 * n_out
        layers.append((w, b, shift))
    w, b, _ = layers.pop()
    count, shift = data[pos], data[pos + 1]
    pos += 2
    size = w.size + 4 * C.OUTPUTS
    if pos + count * size != len(data) or w.shape != (C.OUTPUTS, layers[-1][0].shape[0] + C.INPUTS):
        raise ValueError("malformed TZM2 model")
    moves = Moves(
        shift, np.zeros((count, *w.shape), dtype=np.int8), np.zeros((count, C.OUTPUTS), dtype=np.int32)
    )
    for k in range(count):
        moves.weights[k] = np.frombuffer(data, dtype=np.int8, count=w.size, offset=pos).reshape(w.shape)
        moves.bias[k] = np.frombuffer(data, dtype="<i4", count=C.OUTPUTS, offset=pos + w.size)
        pos += size
    return kind, name, IntegerModel(layers, (w, b, np.array(shifts)), moves)
