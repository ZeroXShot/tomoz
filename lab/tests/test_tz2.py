"""The training code of the TZ2 family computes what its integer reference
defines, and what it exports is what the codec reads."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tomoz_lab.golden import structured_volume  # noqa: E402
from tomoz_lab.tz2 import context as C  # noqa: E402
from tomoz_lab.tz2 import train as T  # noqa: E402
from tomoz_lab.tz2.export import model_bytes, read_model  # noqa: E402
from tomoz_lab.tz2.golden import random_model  # noqa: E402
from tomoz_lab.tz2.network import (  # noqa: E402
    OUTPUT_BITS,
    IntegerModel,
    TZ2Net,
    choose_quantisation,
    export_integer,
    head,
)


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(1)


def crops(kind: int) -> T.Crops:
    rng = np.random.default_rng(5)
    depth = T.DEPTH if kind == 3 else 1
    volumes = [structured_volume(rng, (depth, T.SIDE, T.SIDE), top) for top in (255, 4095, 65535)]
    values = np.stack(volumes).astype(np.uint16)
    return T.Crops(values, values.reshape(3, -1).max(1).astype(np.int64), np.arange(3))


def trained(directions: int = 3) -> TZ2Net:
    """A network that has not learned anything, quantised."""
    net = TZ2Net((16,), directions)
    with torch.no_grad():
        net.output.weight.normal_(0, 0.02)
        net.output.bias.normal_(0, 0.02)
        net.directions.normal_(0, 0.01)
    net.quant = choose_quantisation(net)
    return net


@pytest.mark.parametrize("kind", [2, 3])
def test_inputs_are_those_of_the_reference(kind):
    c = crops(kind)
    data = T.Prepared(c, kind)
    first = data.shape[1] * T.SIDE * T.SIDE
    z = T.CONTEXT if kind == 3 else 0
    # Without errors yet, away from the borders that crops pad differently.
    inner = slice(T.MARGIN, T.SIDE - T.MARGIN)
    for i, vol in enumerate(c.values.astype(np.int64)):
        previous = (vol[z - 1], vol[z - 2]) if kind == 3 else (None, None)
        s = C.Slice(vol[z], int(vol[0, 0, 0]), *previous)
        at = i * first + (z - 1 if kind == 3 else 0) * T.SIDE * T.SIDE
        for y in range(T.MARGIN, T.SIDE):
            row = s.row(y)
            j = torch.arange(at + y * T.SIDE, at + (y + 1) * T.SIDE)[inner]
            np.testing.assert_array_equal(data.inputs(j).numpy(), row.inputs[inner])
            np.testing.assert_array_equal(data.r[j].numpy(), row.r[inner])
            np.testing.assert_array_equal(data.a4[j].numpy(), row.a4[inner])


def test_exported_networks_predict_like_the_trained_ones():
    net = trained()
    model = export_integer(net)
    data = T.Prepared(crops(3), 3)
    i = data.index[torch.randint(0, len(data.index), (4000,))]
    q, b = data.inputs(i), data.batch(i)
    # Moved weights are rounded to 8 bits; those of the origin already are.
    for point, tolerance in (([0, 0, 0], 1e-3), ([16, -8, 24], 0.1)):
        coded = model.at(np.array(point))
        c = C.coefficients(coded(q.numpy()), coded.shift)
        at = (torch.tensor(point) / 16).expand(len(q), -1)
        with torch.no_grad():
            wanted = net(q, at).numpy()
        unit = 2.0 ** -np.array(OUTPUT_BITS, dtype=np.float32)
        # Coefficients have 16 bits.
        wanted = np.clip(wanted, -32768 * unit, 32767 * unit)
        error = np.abs(c * unit - wanted)
        assert error.max() < tolerance
        mu, log_scale = (t.numpy() for t in head(torch.from_numpy(wanted), b))
        r, a4 = data.r[i].numpy().astype(np.int64), data.a4_int[i].numpy().astype(np.int64)
        west = [r + n.astype(np.int64) for n in b.near.numpy().T]
        west_error = (4 * b.west_error.numpy()).astype(np.int64)
        got = C.head(c, C.plan(c, r, a4), r, a4, *west, west_error, 65535)
        # What the error of the coefficients amounts to in the mean.
        reach = a4 + 4 * np.abs(b.near.numpy()).sum(1) + np.abs(b.west_error.numpy())
        assert (np.abs(got[0] / 16 - np.clip(mu, 0, 65535)) < 0.13 + error.max() * reach).all()
        assert np.abs(got[1] / 8 - log_scale).max() < 0.3


def test_models_survive_their_file():
    model = random_model((32,), 5, np.random.default_rng(3))
    kind, name, back = read_model(model_bytes(3, "tz2-test", model))
    assert (kind, name) == (3, "tz2-test")
    q = np.random.default_rng(4).integers(-128, 128, size=(100, C.INPUTS))
    point = np.array([3, -7, 100, -128, 127])
    assert isinstance(back, IntegerModel)
    np.testing.assert_array_equal(back.shift, model.shift)
    np.testing.assert_array_equal(back.at(point)(q), model.at(point)(q))
    with pytest.raises(ValueError):
        read_model(b"TZM1" + bytes(40))


def test_training_learns_the_points_of_the_volumes():
    cfg = T.TrainConfig(
        hidden=(16,), batch=512, float_steps=60, quant_steps=20, rounds=3, crops_per_round=3, directions=2
    )
    data = crops(3)
    net = T.train(data, 3, cfg)
    assert net.quant is not None
    assert cfg.history[-1]["bits"] < cfg.history[0]["bits"]
    assert export_integer(net).moves.weights.shape == (2, C.OUTPUTS, 16 + C.INPUTS)
