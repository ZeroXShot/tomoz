"""The TZ2 network, its training objective and its quantisation.

Hidden layers are those of TZ1: clipped ReLUs that become 8-bit integers. The
output layer sees the last hidden layer and the inputs, and its eight outputs
are the coefficients of the head (:mod:`.context`).

What is best for all volumes is not for any of them, so the network comes with
a few directions that its output layer may be moved in. A volume has a point,
one coordinate per direction, which is learned with everything else; the codec
finds one for every tile.

Training minimises the code length of the samples. In the float phase the
network computes in units of 1/16, as its integer inputs do; the
quantisation-aware phase rounds weights, biases and activations in the forward
pass, so that :class:`IntegerModel` computes what was trained.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import context as C

#: Clip value of the hidden activations; 16 steps per unit give 0..96.
ACTIVATION_MAX = 6.0
ACTIVATION_BITS = 4
#: Outputs of the network are the head coefficients in these units: weights of
#: the left neighbours are learned in quarters, the log-scale in octaves.
OUTPUT_BITS = (13, 15, 15, 15, 11, 11, 12, 12)
#: Share of the probability spread evenly over the range of the samples. It
#: stands for the escape codes, whose cost does not grow with the error.
TAIL = 2.0**-10


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round half up in the forward pass, identity gradient."""
    return x + (torch.floor(x + 0.5) - x).detach()


class TZ2Net(nn.Module):
    """Clipped ReLU layers and an output layer that also sees the inputs."""

    def __init__(self, hidden: tuple[int, ...], directions: int = 0, inputs: int = C.INPUTS):
        super().__init__()
        widths = (inputs, *hidden)
        self.hidden = nn.ModuleList(nn.Linear(widths[i], widths[i + 1]) for i in range(len(hidden)))
        self.output = nn.Linear(widths[-1] + inputs, C.OUTPUTS)
        # Start from "predict the reference with the activity as scale".
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        #: What a unit of every coordinate adds to the weights of the output
        #: layer and, in the last column, to its biases.
        self.directions = nn.Parameter(1e-3 * torch.randn(directions, C.OUTPUTS, widths[-1] + inputs + 1))
        self.quant: Quantisation | None = None

    def forward(self, q: torch.Tensor, point: torch.Tensor | None = None) -> torch.Tensor:
        """Head coefficients (B, 8) of integer-valued inputs (B, inputs), with
        the output layer moved to ``point`` (B, directions) if there is one."""
        if self.quant is not None:
            c, seen = self._forward_quantised(q)
        else:
            x = q / 16.0
            for layer in self.hidden:
                x = torch.clamp(layer(x), 0.0, ACTIVATION_MAX)
            seen = torch.cat([x, q / 16.0], 1)
            c = self.output(seen)
        if point is None:
            return c
        count, _, width = self.directions.shape
        moves = seen @ self.directions[:, :, :-1].reshape(-1, width - 1).t() + self.directions[
            :, :, -1
        ].reshape(-1)
        return c + (point[:, :, None] * moves.view(-1, count, C.OUTPUTS)).sum(1)

    def _forward_quantised(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec = self.quant
        assert spec is not None
        a = q
        for layer, exp in zip(self.hidden, spec.hidden, strict=True):
            w = torch.clamp(round_ste(layer.weight * 2.0**exp), -127, 127)
            acc = a @ w.t() + round_ste(layer.bias * 2.0 ** (exp + ACTIVATION_BITS))
            a = torch.clamp(round_ste(acc / 2.0**exp), 0, 127)
        scale = 2.0 ** torch.tensor(spec.output, dtype=torch.float32)
        w = torch.clamp(round_ste(self.output.weight * scale[:, None]), -127, 127)
        b = round_ste(self.output.bias * scale * 2.0**ACTIVATION_BITS)
        seen = torch.cat([a, q], 1)
        return (seen @ w.t() + b) / (scale * 2.0**ACTIVATION_BITS), seen / 2.0**ACTIVATION_BITS


@dataclass
class Quantisation:
    """Weights are stored as ``round(w * 2**exponent)``: one exponent per
    hidden layer, one per output."""

    hidden: list[int]
    output: list[int]


def _exponent(weights: torch.Tensor) -> int:
    return math.floor(math.log2(127.0 / max(float(weights.detach().abs().max()), 1e-3)))


def choose_quantisation(net: TZ2Net) -> Quantisation:
    return Quantisation(
        hidden=[max(0, _exponent(layer.weight)) for layer in net.hidden],
        output=[_exponent(row) for row in net.output.weight.detach()],
    )


@dataclass
class Batch:
    """What the head needs besides the network, all float32 (B,) but ``near``.

    ``near`` (B, 3) are the left neighbours relative to the reference;
    ``la``, ``lw`` and ``le`` the integer logarithms (in octaves) of the
    activity alone, with the distance to the left neighbour and with its
    error ``west_error``, in units of a sample."""

    r: torch.Tensor
    a4: torch.Tensor
    near: torch.Tensor
    la: torch.Tensor
    lw: torch.Tensor
    west_error: torch.Tensor
    le: torch.Tensor
    x: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor


def head(c: torch.Tensor, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Float version of :func:`.context.head`: (mean, log2 of the scale)."""
    mu = b.r + b.a4 * c[:, 0] + 4.0 * (c[:, 1:4] * b.near).sum(1) + c[:, 4] * b.west_error
    log_scale = b.la - 2.0 + c[:, 5] + c[:, 6] * (b.lw - b.la) + c[:, 7] * (b.le - b.la)
    return mu, log_scale


def code_length(mu: torch.Tensor, log_scale: torch.Tensor, b: Batch) -> torch.Tensor:
    """Bits to code ``b.x`` in ``b.low..=b.high`` under a discretised logistic
    distribution mixed with a uniform one; the end bins absorb the tails."""
    h = torch.exp2(-log_scale.clamp(-6.0, 16.0))
    above, below = (b.x + 0.5 - mu) * h, (b.x - 0.5 - mu) * h
    top, bottom = b.x >= b.high, b.x <= b.low
    one = torch.ones_like(h)
    # sigmoid(above) - sigmoid(below) without cancellation.
    p = torch.where(top, one, torch.sigmoid(above)) * torch.where(bottom, one, torch.sigmoid(-below))
    p = p * torch.where(top | bottom, one, -torch.expm1(-h))
    return -torch.log2(p + TAIL / (b.high + 1.0))


#: Integer coordinates are in units of 1/16.
POINT_BITS = 4


@dataclass
class Moves:
    """What a unit of every coordinate of an integer point adds to the output
    layer, times ``2**shift``: int8 weights (n, outputs, inputs) and int32
    biases (n, outputs)."""

    shift: int
    weights: np.ndarray
    bias: np.ndarray

    @classmethod
    def none(cls, output: np.ndarray) -> Moves:
        return cls(0, np.zeros((0, *output.shape), np.int8), np.zeros((0, len(output)), np.int32))


class IntegerModel:
    """The exported network, evaluated with the arithmetic of the codec."""

    def __init__(
        self, hidden: list[tuple[np.ndarray, np.ndarray, int]], output: tuple, moves: Moves | None = None
    ):
        #: (weights int8 (out, in), bias int32 (out,), shift) per layer; the
        #: shift of the output layer is an array with one entry per output.
        self.hidden = hidden
        self.output = output
        self.moves = moves if moves is not None else Moves.none(output[0])

    def at(self, point: np.ndarray) -> IntegerModel:
        """The model with its output layer moved to ``point`` (integers)."""
        w, b, shift = self.output
        half = 1 << self.moves.shift >> 1

        def moved(moves: np.ndarray) -> np.ndarray:
            sums = np.tensordot(point.astype(np.int64), moves.astype(np.int64), 1)
            return (sums + half) >> self.moves.shift

        w = np.clip(w.astype(np.int64) + moved(self.moves.weights), -127, 127).astype(np.int8)
        return IntegerModel(
            self.hidden, (w, (b + moved(self.moves.bias)).astype(np.int32), shift), self.moves
        )

    @property
    def shift(self) -> np.ndarray:
        return self.output[2]

    def __call__(self, q: np.ndarray) -> np.ndarray:
        """Accumulators of the output layer."""
        q = q.astype(np.int64)
        a = q
        for w, b, shift in self.hidden:
            acc = a @ w.astype(np.int64).T + b.astype(np.int64)
            a = np.clip((acc + (1 << shift >> 1)) >> shift, 0, 127)
        w, b, _ = self.output
        return np.concatenate([a, q], -1) @ w.astype(np.int64).T + b.astype(np.int64)


def export_integer(net: TZ2Net) -> IntegerModel:
    """Integer weights of a network in its quantised phase."""
    spec = net.quant
    assert spec is not None, "quantise the network first"

    def rounded(t: torch.Tensor, dtype: type) -> np.ndarray:
        return torch.floor(t.double() + 0.5).numpy().astype(np.int64).astype(dtype)

    with torch.no_grad():
        hidden = [
            (
                np.clip(rounded(layer.weight * 2.0**exp, np.int64), -127, 127).astype(np.int8),
                rounded(layer.bias.double() * 2.0 ** (exp + ACTIVATION_BITS), np.int32),
                exp,
            )
            for layer, exp in zip(net.hidden, spec.hidden, strict=True)
        ]
        scale = 2.0 ** torch.tensor(spec.output, dtype=torch.float64)
        w = np.clip(rounded(net.output.weight * scale[:, None], np.int64), -127, 127).astype(np.int8)
        b = rounded(net.output.bias * scale * 2.0**ACTIVATION_BITS, np.int32)
        # Moves in the units of the weights, with as many more bits as fit.
        moves = net.directions.double() * scale[:, None] * 2.0**-POINT_BITS
        largest = float(moves[:, :, :-1].abs().max()) if len(moves) else 1.0
        bits = min(15, max(0, math.floor(math.log2(127.0 / largest))))
        directions = Moves(
            bits,
            np.clip(rounded(moves[:, :, :-1] * 2.0**bits, np.int64), -127, 127).astype(np.int8),
            rounded(moves[:, :, -1] * 2.0 ** (bits + ACTIVATION_BITS), np.int32),
        )
    shift = np.array([e + ACTIVATION_BITS - bits for e, bits in zip(spec.output, OUTPUT_BITS, strict=True)])
    return IntegerModel(hidden, (w, b, shift), directions)
