"""Training of the TZ2 predictors on crops of volumes.

The network sees the errors of its own predictions around a sample, so it is
trained on contiguous crops: every round draws a set of crops, predicts them
with the network as it is to obtain those errors, and takes a number of steps
on random samples of the set.

The points of the training volumes are learned together with the network and
its directions. Some crops are coded at the origin, so that the network is also
good for volumes that nobody fits a point to.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from . import context as C
from .network import Batch, TZ2Net, choose_quantisation, code_length, head

log = logging.getLogger(__name__)

#: Side of a crop, slices of a 3-D one, and slices that only give context.
SIDE = 96
DEPTH = 7
CONTEXT = 2
#: Samples this close to the border of a crop are not trained on: their
#: neighbourhood is incomplete.
MARGIN = 4


@dataclass
class Crops:
    """Crops of mapped volumes: values (n, depth, SIDE, SIDE) uint16, and the
    largest value and index of the volume of each."""

    values: np.ndarray
    max_value: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.values)

    def subset(self, idx: np.ndarray) -> Crops:
        return Crops(self.values[idx], self.max_value[idx], self.volume[idx])


def mapped(vol: np.ndarray) -> np.ndarray:
    """A volume as the codec sees it: offset by its minimum and, if it uses
    few of the values in its range, with the values replaced by their ranks."""
    v = vol.astype(np.int64)
    v -= v.min()
    present = np.unique(v)
    size = int(v.max()) + 1
    if size > 64 and len(present) * 4 < size * 3:
        rank = np.zeros(size, dtype=np.int64)
        rank[present] = np.arange(len(present))
        v = rank[v]
    return v.astype(np.uint16)


def draw_crops(
    volumes: Iterable[np.ndarray],
    kind: int,
    count: int,
    rng: np.random.Generator,
    strides: tuple[int, ...] = (),
    stride_share: float = 0.0,
    count_2d: int | None = None,
) -> Crops:
    """``count`` crops of every mapped volume, away from constant regions; for
    the 3-D model a share of them skips slices, as thick-slice volumes do.
    Volumes of fewer than 8 slices give ``count_2d`` 2-D crops."""
    values, tops, index = [], [], []
    for i, v in enumerate(volumes):
        top = int(v.max())
        short = [(0, max(0, SIDE - n)) for n in v.shape[1:]]
        v = np.pad(v, [(0, 0), *short], mode="edge")
        depth, height, width = v.shape
        want = count_2d if kind == 2 and depth < 8 and count_2d is not None else count
        if kind == 3 and depth < DEPTH:
            continue
        found = tries = 0
        while found < want and tries < 50 * want:
            tries += 1
            stride = 1
            if kind == 3 and strides and rng.random() < stride_share:
                stride = int(rng.choice(strides))
                while (DEPTH - 1) * stride >= depth:
                    stride -= 1
            span = (DEPTH - 1) * stride if kind == 3 else 0
            z = int(rng.integers(0, depth - span))
            y, x = int(rng.integers(0, height - SIDE + 1)), int(rng.integers(0, width - SIDE + 1))
            crop = v[z : z + span + 1 : stride, y : y + SIDE, x : x + SIDE]
            changes = float((crop[..., 1:] != crop[..., :-1]).mean())
            if changes > (0.35 if tries < 25 * want else 0.02):
                values.append(crop.copy())
                tops.append(top)
                index.append(i)
                found += 1
    return Crops(np.stack(values), np.array(tops), np.array(index))


def _bit_length(x: torch.Tensor) -> torch.Tensor:
    return torch.frexp(x.double())[1]


def _log2_8(x: torch.Tensor) -> torch.Tensor:
    """:func:`.context.log2_8` in octaves, for int32 tensors."""
    e = _bit_length(x) - 1
    return e.float() + (((x << 3) >> e) & 7).float() / 8.0


class _Scale:
    """:func:`.context.scale` of int32 activities and the inputs it gives."""

    def __init__(self, a4: torch.Tensor):
        inverse = (1 << 22) // a4
        exponent = (_bit_length(inverse) - 14).clamp(min=0)
        self.mantissa, self.power = inverse >> exponent, 1 << exponent.long()

    def quantise(self, d: torch.Tensor) -> torch.Tensor:
        """:func:`.context.quantise`."""
        d = (d.long().clamp(-32768, 32767) * self.power).clamp(-32768, 32767)
        m = (d * self.mantissa + (1 << 14)) >> 15
        return ((m.clamp(-128, 127) + (m >> 4).clamp(-128, 127) + 1) >> 1).to(torch.int8)


class Prepared:
    """Everything about a set of crops that does not depend on the network,
    and the prediction errors of the network that saw them last."""

    def __init__(self, crops: Crops, kind: int):
        self.kind = kind
        self.volume = crops.volume
        v = torch.from_numpy(crops.values.astype(np.int32))
        first = 1 if kind == 3 else 0
        cur = v[:, first:]
        self.shape = cur.shape
        n = cur.numel()
        neighbours = [(cur, k) for k in C.CURRENT[kind]]
        if kind == 3:
            previous = v[:, :-1]
            before = torch.cat([v[:, :1], v[:, :-2]], 1)
            neighbours += [(previous, k) for k in C.PREVIOUS] + [(before, k) for k in C.BEFORE]
        at = self._at
        north, north2, nw, ne = (at(cur, k) for k in ((-1, 0), (-2, 0), (-1, -1), (-1, 1)))
        act = (north - nw).abs() + (north - ne).abs() + (north2 - north).abs()
        west = [at(cur, (0, -k)) for k in (1, 2, 3)]
        zero = (west[0] == 0) | (north == 0) | (nw == 0) | (ne == 0)
        flat = (west[0] == north) & (nw == north) & (ne == north)
        if kind == 3:
            p, pn = at(previous, (0, 0)), at(previous, (-1, 0))
            low, high = torch.minimum(north, p), torch.maximum(north, p)
            r = torch.maximum(low, torch.minimum(high, north + p - pn))
            act = act + (p - pn).abs() + (north - pn).abs()
            a4 = (4 * act // 5).clamp(min=2) + 2
            zero |= p == 0
            flat &= p == north
        else:
            r = north
            a4 = (4 * act // 3).clamp(min=2) + 2
            flat &= west[1] == north
        self.scale = _Scale(a4)
        self.static = torch.empty(n, len(neighbours) + 1, dtype=torch.int8)
        for i, (a, k) in enumerate(neighbours):
            self.static[:, i] = self.scale.quantise(at(a, k) - r)
        self.la = _log2_8(a4)
        self.static[:, -1] = (8 * self.la - 16).to(torch.int8)
        self.a4_int = a4
        self.near = torch.stack([w - r for w in west], 1).float()
        self.lw = _log2_8(a4 + 4 * (west[0] - r).abs())
        self.r, self.a4, self.x = r.float(), a4.float(), cur.reshape(-1).float()
        per_crop = n // len(crops)
        self.high = torch.from_numpy(np.repeat(crops.max_value.astype(np.float32), per_crop))
        self.zero = zero
        inner = torch.zeros(self.shape, dtype=torch.bool)
        inner[:, (CONTEXT - first) if kind == 3 else 0 :, MARGIN:, MARGIN:-MARGIN] = True
        #: Coded by the flat flag alone: no prediction, no error.
        self.flat = flat & (self.x == north)
        self.candidates = inner.reshape(-1) & ~self.flat
        self.set_errors(torch.zeros(n), torch.zeros(n, dtype=torch.bool))

    def __len__(self) -> int:
        return len(self.index)

    def _at(self, a: torch.Tensor, k: tuple[int, int]) -> torch.Tensor:
        """The neighbour (dy, dx) of every sample; crops repeat their border."""
        dy, dx = k
        ys = (torch.arange(SIDE) + dy).clamp(0, SIDE - 1)
        xs = (torch.arange(SIDE) + dx).clamp(0, SIDE - 1)
        return a[:, :, ys][:, :, :, xs].reshape(-1)

    def set_errors(self, e: torch.Tensor, flagged: torch.Tensor) -> None:
        """Takes the errors x - mean of every sample, and which samples use
        the zero flag: those that are zero need no prediction, and the others
        are known to be at least 1."""
        zero_coded = flagged & (self.x == 0)
        self.low = flagged.float()
        skipped = self.flat | zero_coded
        e = torch.where(skipped, 0.0, torch.floor(4.0 * e + 0.5).clamp(-C.ERROR_MAX, C.ERROR_MAX))
        e = e.int().reshape(self.shape)
        padded = torch.nn.functional.pad(e, (3, 3, 3, 3))
        shifted = lambda a, dy, dx: a[:, :, 3 + dy : 3 + dy + SIDE, 3 + dx : 3 + dx + SIDE].reshape(-1)  # noqa: E731
        sources = [(padded, k) for k in C.ERRORS[self.kind]]
        if self.kind == 3:
            late = torch.cat([torch.zeros_like(padded[:, :1]), padded[:, :-1]], 1)
            sources += [(late, k) for k in C.ERRORS_PREVIOUS]
        errors = torch.empty(e.numel(), len(sources), dtype=torch.int8)
        for i, (a, k) in enumerate(sources):
            errors[:, i] = self.scale.quantise(shifted(a, *k))
        self.errors = errors
        west = shifted(padded, 0, -1)
        self.west_error = west.float() / 4.0
        self.le = _log2_8(self.a4_int + 4 * west.abs())
        self.index = torch.nonzero(self.candidates & ~zero_coded).squeeze(1)

    def inputs(self, i) -> torch.Tensor:
        return torch.cat([self.static[i], self.errors[i]], 1).float()

    def batch(self, i) -> Batch:
        return Batch(
            r=self.r[i],
            a4=self.a4[i],
            near=self.near[i],
            la=self.la[i],
            lw=self.lw[i],
            west_error=self.west_error[i],
            le=self.le[i],
            x=self.x[i],
            low=self.low[i],
            high=self.high[i],
        )

    def crop(self, i: torch.Tensor) -> torch.Tensor:
        """The crops that some samples belong to."""
        return i // (self.x.numel() // self.shape[0])

    @torch.no_grad()
    def predict(
        self,
        net: TZ2Net,
        zero_from: float,
        passes: int = 1,
        points: torch.Tensor | None = None,
        chunk: int = 1 << 17,
    ) -> None:
        """Replaces the errors by those of ``net``, moved to a point per crop
        if there are ``points``. Errors depend on each other, so several passes
        approach what a sequential decoder computes."""
        for _ in range(passes):
            e = torch.empty(len(self.x))
            flagged = torch.zeros(len(self.x), dtype=torch.bool)
            for i in range(0, len(self.x), chunk):
                j = slice(i, i + chunk)
                b = self.batch(j)
                at = None if points is None else points[self.crop(torch.arange(i, i + len(b.x)))]
                mu, log_scale = head(net(self.inputs(j), at), b)
                e[j] = b.x - torch.minimum(mu.clamp(min=0.0), b.high)
                flagged[j] = self.zero[j] & (torch.floor(8.0 * log_scale + 0.5) >= zero_from)
            self.set_errors(e, flagged)


@dataclass
class TrainConfig:
    hidden: tuple[int, ...] = (48, 48)
    batch: int = 8192
    float_steps: int = 16_000
    quant_steps: int = 5_000
    lr: float = 4e-3
    quant_lr: float = 3e-4
    rounds: int = 16
    crops_per_round: int = 160
    #: Least log-scale (1/8 octaves) at which zeros are coded by their flag.
    zero_from: float = 4
    #: Directions of the output layer, how unlikely points far from the origin
    #: are (bits per sample and volume for a unit squared), and the share of the
    #: crops that are coded at the origin.
    directions: int = 16
    prior: float = 2e-4
    at_origin: float = 0.15
    seed: int = 0
    threads: int = 0
    history: list[dict] = field(default_factory=list)


@torch.no_grad()
def evaluate(net: TZ2Net, sets: list[Prepared], zero_from: float, passes: int = 4) -> dict[int, float]:
    """Mean code length of the samples of every volume, in bits, given its
    prepared crops. Samples coded by a flag alone do not count."""
    bits: dict[int, list[torch.Tensor]] = {}
    for p in sets:
        p.predict(net, zero_from, passes)
        volume = torch.from_numpy(p.volume)[p.crop(p.index)]
        for j in torch.arange(len(p.index)).split(1 << 17):
            i = p.index[j]
            b = p.batch(i)
            cost = code_length(*head(net(p.inputs(i)), b), b)
            for v in volume[j].unique().tolist():
                bits.setdefault(v, []).append(cost[volume[j] == v])
    return {v: float(torch.cat(c).mean()) for v, c in sorted(bits.items())}


def train(crops: Crops, kind: int, cfg: TrainConfig, validation: list[Prepared] | None = None) -> TZ2Net:
    """Trains a network of ``cfg.hidden`` layers and its directions, and leaves
    it quantised. The points of the volumes have variance one."""
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    net = TZ2Net(cfg.hidden, cfg.directions)
    volumes = len(np.unique(crops.volume))
    points = nn.Parameter(torch.randn(int(crops.volume.max()) + 1, cfg.directions))
    order = np.empty(0, dtype=np.int64)

    def next_crops() -> Prepared:
        nonlocal order
        if len(order) < cfg.crops_per_round:
            order = np.concatenate([order, rng.permutation(len(crops))])
        chosen, order = order[: cfg.crops_per_round], order[cfg.crops_per_round :]
        return Prepared(crops.subset(chosen), kind)

    for phase, steps, lr in (("float", cfg.float_steps, cfg.lr), ("quant", cfg.quant_steps, cfg.quant_lr)):
        if steps == 0:
            continue
        if phase == "quant":
            net.quant = choose_quantisation(net)
            log.info("quantisation: %s", net.quant)
        rounds = max(1, cfg.rounds if phase == "float" else cfg.rounds // 3)
        layers = [w for name, w in net.named_parameters() if name != "directions"]
        # Points are of the order of 1, and directions of a tenth of the weights.
        rates = [lr, lr / 4, 2.5 * lr]
        groups = [
            {"params": p, "lr": r} for p, r in zip((layers, [net.directions], [points]), rates, strict=True)
        ]
        optimiser = torch.optim.Adam(groups)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, max_lr=rates, total_steps=steps, pct_start=0.1
        )
        started = time.time()
        for k in range(rounds):
            data = next_crops()
            volume = torch.from_numpy(data.volume)
            moved = (torch.rand(len(volume), 1, generator=generator) >= cfg.at_origin).float()
            if k > 0 or phase == "quant":
                data.predict(net, cfg.zero_from, 2, points.detach()[volume] * moved)
            total, count = 0.0, 0
            for _ in range(steps * k // rounds, steps * (k + 1) // rounds):
                i = data.index[torch.randint(0, len(data.index), (cfg.batch,), generator=generator)]
                b = data.batch(i)
                at = (points[volume] * moved)[data.crop(i)]
                loss = code_length(*head(net(data.inputs(i), at), b), b).mean()
                optimiser.zero_grad(set_to_none=True)
                (loss + cfg.prior * points.square().sum() / volumes).backward()
                optimiser.step()
                schedule.step()
                total, count = total + float(loss.detach()), count + 1
            entry = {"phase": phase, "step": steps * (k + 1) // rounds, "bits": round(total / count, 5)}
            if validation and (k + 1 == rounds or (k + 1) % 4 == 0):
                entry["validation"] = round(
                    float(np.mean(list(evaluate(net, validation, cfg.zero_from).values()))), 5
                )
            entry["seconds"] = round(time.time() - started, 1)
            cfg.history.append(entry)
            log.info("%s", entry)
    with torch.no_grad():
        size = points[torch.from_numpy(np.unique(crops.volume))].square().mean(0).sqrt()
        net.directions *= size[:, None, None]
        points /= size
    return net
