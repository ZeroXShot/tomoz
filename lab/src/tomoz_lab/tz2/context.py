"""Reference implementation of the Tomoz context model (model family TZ2).

This module defines in integer arithmetic everything the codec computes before
the entropy coder. The Rust implementation in ``crates/tomoz-codec`` must match
it bit for bit: ``tomoz-lab golden`` writes test vectors from this module that
the Rust tests replay.

What differs from TZ1 (:mod:`tomoz_lab.features`):

* the network also sees how wrong the predictions of its neighbours were. The
  error of a sample is kept in quarters of a unit, 0 where there is none
  (outside the tile, or where a flag coded the sample without a prediction);
* the output layer sees the inputs of the network besides its last hidden
  layer, and every output has its own scale;
* the head weighs the left neighbours as they are, without clamping them, and
  also uses the error at the left neighbour;
* inputs and logarithms are cheaper to compute (:func:`quantise`,
  :func:`log2_8`).

Tiles, padding, the reference prediction and the activity are those of TZ1.
Columns are split in four strips when a tile is at least 16 samples wide: the
decoder advances in all four at once, so the first samples of a strip do not
know their left neighbours and use the reference predictions of those columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..features import PAD, pad_current, pad_previous

#: Network inputs of both kinds of model, in this order: neighbours in the rows
#: above, in the previous slice and two slices back, the activity, errors in
#: the rows above and errors in the previous slice. All (dy, dx).
CURRENT = {
    2: tuple((dy, dx) for dy in (-1, -2, -3) for dx in range(-3, 4)),
    3: (
        (-1, 0),
        (-2, 0),
        (-1, -1),
        (-1, 1),
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (-1, 3),
        (-1, -3),
        (-3, 0),
    ),
}
PREVIOUS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1), (0, 2), (0, -2))
BEFORE = ((0, 0),)
ERRORS = {
    2: ((-1, 0), (-1, 1), (-1, -1), (-2, 0), (-1, 2), (-1, -2), (-2, 1), (-2, -1), (-3, 0), (-1, 3)),
    3: ((-1, 0), (-1, 1), (-1, -1), (-2, 0)),
}
ERRORS_PREVIOUS = ((0, 0), (0, 1), (1, 0), (0, -1))
INPUTS = 32

#: Outputs: offset of the mean in units of the activity, weights of the three
#: left neighbours and of the error at the left one, log-scale, and dependence
#: of the log-scale on the distance to the left neighbour and on its error.
OUTPUTS = 8
#: Fractional bits of the head coefficients.
COEFFICIENT_BITS = (13, 13, 13, 13, 11, 8, 12, 12)
#: Largest magnitude of an error.
ERROR_MAX = 32767

STRIPS = 4
MIN_WIDTH_STRIPS = 16


def wrap32(v: np.ndarray) -> np.ndarray:
    """Two's complement wrapping to 32 bits."""
    return ((np.asarray(v, dtype=np.int64) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def log2_8(x: np.ndarray) -> np.ndarray:
    """``8 * log2(x)``, linear between powers of two, for ``x >= 1``."""
    x = np.asarray(x, dtype=np.int64)
    e = np.frexp(x.astype(np.float64))[1].astype(np.int64) - 1
    return 8 * e + (((x << 3) >> e) & 7)


def scale(a4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mantissa (14 bits) and exponent of ``2^22 / a4``."""
    inverse = (1 << 22) // a4
    exponent = np.maximum(np.frexp(inverse.astype(np.float64))[1].astype(np.int64) - 14, 0)
    return inverse >> exponent, exponent


def quantise(d: np.ndarray, mantissa: np.ndarray, exponent: np.ndarray) -> np.ndarray:
    """Network inputs from differences: ``m`` is about ``128 * d / a4``, and
    the input is the average of ``m`` and ``m / 16``, saturated to 8 bits."""
    d = np.clip(np.clip(d, -32768, 32767) << exponent, -32768, 32767)
    m = (d * mantissa + (1 << 14)) >> 15
    return (np.clip(m, -128, 127) + np.clip(m >> 4, -128, 127) + 1) >> 1


@dataclass
class Row:
    """What a row of a slice knows before any of its samples."""

    inputs: np.ndarray  #: (W, 32) int8
    r: np.ndarray  #: reference prediction
    a4: np.ndarray  #: activity in units of 1/4, at least 4
    flat: np.ndarray  #: common value of the neighbours, or -1


class Slice:
    """Context of the slice ``cur`` (H, W) of a tile given the previous ones.

    ``errors`` accumulates the prediction errors of the slice in quarters of a
    unit; :attr:`previous_errors` are those of the previous slice."""

    def __init__(
        self,
        cur: np.ndarray,
        t0: int,
        previous: np.ndarray | None = None,
        before: np.ndarray | None = None,
        previous_errors: np.ndarray | None = None,
    ):
        h, w = cur.shape
        self.kind = 2 if previous is None else 3
        self.height, self.width = h, w
        self.cur = pad_current(cur, t0)
        self.errors = np.zeros((h + PAD, w + 2 * PAD), dtype=np.int64)
        if previous is not None:
            self.p1 = pad_previous(previous)
            self.p2 = pad_previous(previous if before is None else before)
            self.previous_errors = np.zeros((h + 2 * PAD, w + 2 * PAD), dtype=np.int64)
            if previous_errors is not None:
                self.previous_errors[PAD : PAD + h, PAD : PAD + w] = previous_errors

    def row(self, y: int) -> Row:
        """The context of row ``y``; needs the samples and errors above it."""

        def at(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
            return a[PAD + y + dy, PAD + dx : PAD + dx + self.width]

        n, nn, nw, ne = (at(self.cur, *k) for k in ((-1, 0), (-2, 0), (-1, -1), (-1, 1)))
        values = [at(self.cur, *k) for k in CURRENT[self.kind]]
        errors = [at(self.errors, *k) for k in ERRORS[self.kind]]
        act = np.abs(n - nw) + np.abs(n - ne) + np.abs(nn - n)
        same = (n == nw) & (n == ne)
        if self.kind == 3:
            values += [at(self.p1, *k) for k in PREVIOUS] + [at(self.p2, *k) for k in BEFORE]
            errors += [at(self.previous_errors, *k) for k in ERRORS_PREVIOUS]
            p, pn = at(self.p1, 0, 0), at(self.p1, -1, 0)
            r = np.maximum(np.minimum(n, p), np.minimum(np.maximum(n, p), n + p - pn))
            act = act + np.abs(p - pn) + np.abs(n - pn)
            a4 = np.maximum(4 * act // 5, 2) + 2
            same &= n == p
        else:
            r = n
            a4 = np.maximum(4 * act // 3, 2) + 2
        mantissa, exponent = (t[:, None] for t in scale(a4))
        q = quantise(np.stack(values, axis=-1) - r[:, None], mantissa, exponent)
        # Errors count four times as much: they are in quarters of a unit.
        qe = quantise(np.stack(errors, axis=-1), mantissa, exponent)
        inputs = np.concatenate([q, (log2_8(a4) - 16)[:, None], qe], axis=-1).astype(np.int8)
        return Row(inputs=inputs, r=r.copy(), a4=a4, flat=np.where(same, n, -1))


def coefficients(out: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Head coefficients from the accumulators (..., 8) of the output layer:
    a rounding right shift per output (a left one if negative), saturated."""
    down, up = np.maximum(shift, 0), np.maximum(-shift, 0)
    rounding = np.where(down > 0, 1 << np.maximum(down - 1, 0), 0)
    c = ((out.astype(np.int64) << up) + rounding) >> down
    return np.clip(c, -32768, 32767)


@dataclass
class Plan:
    """The head of a sample but for its left neighbours."""

    base: np.ndarray
    log_base: np.ndarray


def plan(c: np.ndarray, r: np.ndarray, a4: np.ndarray) -> Plan:
    base = (r << 13) + 256 + a4 * c[..., 0] - r * (c[..., 1] + c[..., 2] + c[..., 3])
    log_base = (c[..., 5] << 4) + log2_8(a4) * (4096 - c[..., 6] - c[..., 7]) - (16 << 12) + 2048
    return Plan(base=wrap32(base), log_base=log_base)


def head(c, p: Plan, r, a4, west, west2, west3, west_error, max_value):
    """Predicted mean in 1/16 units, within the range of the samples, and log2
    of the scale in 1/8 octaves."""
    m = p.base + c[..., 1] * west + c[..., 2] * west2 + c[..., 3] * west3 + c[..., 4] * west_error
    mu16 = np.clip(wrap32(m) >> 9, 0, 16 * max_value)
    near = log2_8(a4 + 4 * np.abs(west - r))
    wrong = log2_8(a4 + 4 * np.abs(west_error))
    return mu16, (p.log_base + c[..., 6] * near + c[..., 7] * wrong) >> 12


def error4(x, mu16):
    """The error of a prediction in quarters of a unit."""
    return np.clip(4 * x - ((mu16 + 2) >> 2), -ERROR_MAX, ERROR_MAX)


def strips(width: int) -> list[tuple[int, int]]:
    """Columns [start, end) of every strip."""
    if width < MIN_WIDTH_STRIPS:
        return [(0, width)]
    s = width // STRIPS
    return [(i * s, width if i == STRIPS - 1 else (i + 1) * s) for i in range(STRIPS)]


#: How a sample was coded.
FLAT, ZERO, RESIDUAL = 0, 1, 2


def predictions(vol: np.ndarray, models: dict, zero_from: int) -> list[list[int]]:
    """Per-sample [z, y, x, how, mu16, log_scale8] of one tile coded with
    ``models[2]`` and ``models[3]`` (:class:`.network.IntegerModel`).

    ``how`` is FLAT for samples coded by the flat flag alone (without a
    prediction, reported as zeros), ZERO for those the zero flag coded and
    RESIDUAL for the others. The zero flag applies where a neighbour is zero
    and the log-scale is at least ``zero_from``."""
    vol = vol.astype(np.int64)
    depth, height, width = vol.shape
    max_value, t0 = int(vol.max()), int(vol[0, 0, 0])
    out, errors = [], None
    for z in range(depth):
        three_d = z > 0
        model = models[3 if three_d else 2]
        s = Slice(vol[z], t0, vol[z - 1] if three_d else None, vol[z - 2] if z >= 2 else None, errors)
        for y in range(height):
            row = s.row(y)
            c = coefficients(model(row.inputs), model.shift)
            p = plan(c, row.r, row.a4)
            north = s.cur[PAD + y - 1, PAD - 1 : PAD + width + 1]
            result = {}
            for start, end in strips(width):
                if start == 0:
                    w1 = w2 = w3 = int(north[1])
                else:
                    w1, w2, w3 = (int(row.r[start - k]) for k in (1, 2, 3))
                we = 0
                for x in range(start, end):
                    v, e = int(vol[z, y, x]), 0
                    flat = int(row.flat[x])
                    if flat >= 0 and flat == w1 and (three_d or w2 == w1) and v == w1:
                        result[x] = [z, y, x, FLAT, 0, 0]
                    else:
                        at = Plan(p.base[x], p.log_base[x])
                        mu, ls = head(c[x], at, row.r[x], row.a4[x], w1, w2, w3, we, max_value)
                        mu, ls = int(mu), int(ls)
                        around = [w1, *(int(t) for t in north[x : x + 3])]
                        if three_d:
                            around.append(int(vol[z - 1, y, x]))
                        zero = 0 in around and ls >= zero_from
                        if zero and v == 0:
                            result[x] = [z, y, x, ZERO, mu, ls]
                        else:
                            result[x] = [z, y, x, RESIDUAL, mu, ls]
                            e = int(error4(v, mu))
                    s.errors[PAD + y, PAD + x] = e
                    w1, w2, w3, we = v, w1, w2, e
            out += [result[x] for x in range(width)]
        errors = s.errors[PAD:, PAD : PAD + width]
    return out
