"""Command line of the Tomoz lab: ``tomoz-lab <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

log = logging.getLogger("tomoz_lab")


def _volumes(data: Path, exclude: set[str], split: str | None = None):
    """(name, metadata, volume) for every volume in ``data`` of the given
    split (volumes without a split are always included)."""
    import numpy as np

    for meta_path in sorted(data.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("collection", "") in exclude or (split and meta.get("split", split) != split):
            continue
        vol = np.load(meta_path.with_suffix(".npy"))
        yield meta_path.stem, meta, vol


def cmd_train(args: argparse.Namespace) -> None:
    import numpy as np

    from . import features as F_
    from .export import estimate_priors, model_bytes, model_id
    from .model import export_integer
    from .train import (
        Samples,
        TrainConfig,
        evaluate_integer,
        flat_statistics,
        integer_predictions,
        train,
        volume_samples,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exclude = set(filter(None, args.exclude.split(",")))
    hidden = tuple(int(h) for h in args.hidden.split(",") if h.strip() and int(h) > 0)
    thick_strides = tuple(int(s) for s in args.thick_strides.split(",") if s.strip() and int(s) > 1)
    kinds = tuple(int(k) for k in args.kinds.split(",") if k.strip())
    report: dict = {
        "hidden": hidden,
        "excluded_collections": sorted(exclude),
        "per_slice": args.per_slice,
        "slices_2d": args.slices_2d,
        "thick_strides": thick_strides,
        "thick_ratio": args.thick_ratio,
        "steps": args.steps,
        "quant_steps": args.quant_steps,
        "seed": args.seed,
        "models": {},
    }
    rng = np.random.default_rng(args.seed)
    vols = [
        (name, meta, (v.astype(np.int64) - int(v.min())))
        for name, meta, v in _volumes(Path(args.data), exclude, "train")
    ]
    report["volumes"] = [name for name, _, _ in vols]
    log.info("%d training volumes", len(vols))
    for kind in kinds:
        three_d = kind == 3
        # The 2-D model codes 2-D images and only the first slice of each
        # tile of a volume: a few slices per volume represent the latter.
        max_slices = None if three_d else args.slices_2d
        parts = [
            volume_samples(
                v,
                three_d,
                args.per_slice,
                rng,
                i,
                max_slices,
                thick_strides=thick_strides if three_d else (),
                thick_ratio=args.thick_ratio if three_d else 0.0,
            )
            for i, (_, _, v) in enumerate(vols)
        ]
        samples = Samples.concat([p for p in parts if p is not None])
        order = rng.permutation(len(samples))
        n_val = min(200_000, len(samples) // 10)
        # Held-out samples in two halves: one selects the best checkpoint and
        # estimates the priors, the other is only measured, so that the
        # reported validation figure is not biased by those choices.
        n_select = n_val // 2
        select = samples.subset(order[:n_select])
        held_out = samples.subset(order[n_select:n_val])
        tr = samples.subset(order[n_val:])
        log.info(
            "%s model: %d training samples, %d for checkpoint selection, %d held out",
            "3-D" if three_d else "2-D",
            len(tr),
            len(select),
            len(held_out),
        )
        cfg = TrainConfig(
            hidden=hidden,
            float_steps=args.steps,
            quant_steps=args.quant_steps,
            weight_quantile=args.weight_quantile,
            seed=args.seed,
            threads=args.threads,
        )
        net = train(tr, select, F_.INPUTS_3D if three_d else F_.INPUTS_2D, cfg)
        inet, out_shift = export_integer(net)
        mu16, ls8 = integer_predictions(inet, out_shift, select)
        flat = flat_statistics(vols, three_d)
        priors = estimate_priors(mu16, ls8, select.x, flat)
        arch = f"h{'x'.join(map(str, hidden))}" if hidden else "linear"
        name = f"{args.name_prefix}-{kind}d-{arch}"
        data = model_bytes(kind, name, out_shift, inet, priors)
        path = out / f"{args.name_prefix}-{kind}d.tzm"
        path.write_bytes(data)
        bits = evaluate_integer(inet, out_shift, held_out)
        report["models"][f"{kind}d"] = {
            "file": path.name,
            "name": name,
            "id": model_id(data),
            "bytes": len(data),
            "validation_bits_per_sample": round(bits, 4),
            "selection_bits_per_sample": round(evaluate_integer(inet, out_shift, select), 4),
            "validation_samples": len(held_out),
            "training_samples": len(tr),
            "history": cfg.history,
        }
        log.info(
            "wrote %s (%d bytes, id %s): %.4f bits/sample on held-out validation",
            path,
            len(data),
            model_id(data),
            bits,
        )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def cmd_select(args: argparse.Namespace) -> None:
    from .datasets.manifest import select, write_manifest

    entries = select()
    write_manifest(Path(args.out), entries)
    log.info("wrote %s: %d series", args.out, len(entries))


def cmd_fetch(args: argparse.Namespace) -> None:
    from .datasets.manifest import fetch

    path = Path(args.manifest)
    manifest = json.loads(path.read_text())

    def save() -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=1) + "\n")
        tmp.replace(path)

    fetch(manifest, Path(args.out), set(args.split.split(",")), record=args.record, on_record=save)


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluate import markdown, run, summarize

    out = Path(args.out)
    csv_path = out / "results.csv"
    run(Path(args.data), csv_path, Path(args.models) if args.models else None, args.limit)
    summary = summarize(csv_path)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "summary.md").write_text(markdown(summary))
    print(markdown(summary))


def cmd_profiles(args: argparse.Namespace) -> None:
    from .evaluate import profiles, summarize_profiles

    out = Path(args.out)
    profiles(Path(args.data), out, version=args.version)
    for name, groups in summarize_profiles(out).items():
        print(name, " ".join(f"{g}={v:.3f}" for g, v in groups.items()))


def cmd_train_tz2(args: argparse.Namespace) -> None:
    import numpy as np

    from .export import model_id
    from .tz2.export import model_bytes
    from .tz2.network import export_integer
    from .tz2.train import Prepared, TrainConfig, draw_crops, evaluate, mapped, train

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exclude = set(filter(None, args.exclude.split(",")))
    hidden = tuple(int(h) for h in args.hidden.split(","))
    strides = tuple(int(s) for s in args.thick_strides.split(",") if s.strip())

    def volumes():
        return ((name, mapped(vol)) for name, _, vol in _volumes(Path(args.data), exclude, "train"))

    for kind in (int(k) for k in args.kinds.split(",")):
        names: list[str] = []

        def noted(names=names):
            names.clear()
            for name, vol in volumes():
                names.append(name)
                yield vol

        # Other crops of the same volumes tell how training goes.
        crops = draw_crops(
            noted(),
            kind,
            args.crops,
            np.random.default_rng(args.seed),
            strides,
            args.thick_share,
            args.crops_2d,
        )
        others = draw_crops(noted(), kind, 2, np.random.default_rng(args.seed + 1), count_2d=4)
        validation = [
            Prepared(others.subset(np.arange(i, min(i + 80, len(others)))), kind)
            for i in range(0, len(others), 80)
        ]
        log.info("%d-D model: %d crops of %d volumes", kind, len(crops), len(names))
        cfg = TrainConfig(
            hidden=hidden,
            float_steps=args.steps,
            quant_steps=args.quant_steps,
            rounds=args.rounds,
            directions=args.directions,
            seed=args.seed,
            threads=args.threads,
        )
        net = train(crops, kind, cfg, validation)
        name = f"{args.name_prefix}-{kind}d-h{'x'.join(map(str, hidden))}"
        data = model_bytes(kind, name, export_integer(net))
        path = out / f"{args.name_prefix}-{kind}d.tzm"
        path.write_bytes(data)
        bits = evaluate(net, validation, cfg.zero_from)
        report = {
            "name": name,
            "id": model_id(data),
            "bytes": len(data),
            "hidden": hidden,
            "directions": args.directions,
            "steps": args.steps,
            "quant_steps": args.quant_steps,
            "rounds": args.rounds,
            "seed": args.seed,
            "crops": len(crops),
            "thick_strides": strides,
            "thick_share": args.thick_share,
            "excluded_collections": sorted(exclude),
            "volumes": names,
            "validation_bits_per_sample": round(float(np.mean(list(bits.values()))), 4),
            "history": cfg.history,
        }
        path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        log.info("wrote %s (%d bytes, id %s)", path, len(data), model_id(data))


def cmd_golden(args: argparse.Namespace) -> None:
    from .golden import write
    from .tz2.golden import write as write_tz2

    {"tz1": write, "tz2": write_tz2}[args.family](Path(args.out))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tomoz-lab", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the 2-D and 3-D predictors and export them")
    t.add_argument("--data", required=True, help="directory of volumes (.npy + .json)")
    t.add_argument("--out", required=True, help="output directory for .tzm files and the report")
    t.add_argument("--exclude", default="", help="comma-separated collections held out for testing")
    t.add_argument(
        "--hidden",
        default="48,48",
        help="comma-separated hidden layer widths, or empty/0 for linear",
    )
    t.add_argument("--steps", type=int, default=20_000)
    t.add_argument("--quant-steps", type=int, default=6_000)
    t.add_argument("--per-slice", type=int, default=3000)
    t.add_argument("--slices-2d", type=int, default=4, help="slices of each volume used for the 2-D model")
    t.add_argument(
        "--thick-strides",
        default="",
        help="extra 3-D inter-slice strides for thick-slice augmentation (e.g. 2,3,4)",
    )
    t.add_argument(
        "--thick-ratio",
        type=float,
        default=0.0,
        help="extra sample fraction for thick-slice strides",
    )
    t.add_argument("--name-prefix", default="tz1", help="prefix for exported model names and filenames")
    t.add_argument("--kinds", default="3,2", help="comma-separated model kinds to train (3,2)")
    t.add_argument(
        "--weight-quantile",
        type=float,
        default=1.0,
        help="weight quantile for QAT scaling (< 1.0 clips isolated outliers for extra precision)",
    )
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=0, help="PyTorch threads (0: all cores)")
    t.set_defaults(func=cmd_train)

    t = sub.add_parser(
        "train-tz2", help="train predictors of the TZ2 family (TMZ3 containers) and export them"
    )
    t.add_argument("--data", required=True, help="directory of volumes (.npy + .json)")
    t.add_argument("--out", required=True, help="output directory for .tzm files and their reports")
    t.add_argument("--exclude", default="", help="comma-separated collections held out for testing")
    t.add_argument("--hidden", default="48,48", help="comma-separated hidden layer widths")
    t.add_argument(
        "--directions", type=int, default=16, help="directions that encoders move the output layer in"
    )
    t.add_argument("--steps", type=int, default=24_000)
    t.add_argument("--quant-steps", type=int, default=8_000)
    t.add_argument("--rounds", type=int, default=32, help="sets of crops of the float phase")
    t.add_argument("--crops", type=int, default=30, help="crops of each volume")
    t.add_argument("--crops-2d", type=int, default=80, help="crops of each 2-D image for the 2-D model")
    t.add_argument("--thick-strides", default="2,3,4", help="slice strides that imitate thick slices")
    t.add_argument("--thick-share", type=float, default=0.25, help="share of the 3-D crops with such strides")
    t.add_argument("--name-prefix", default="tz2", help="prefix of the names of models and files")
    t.add_argument("--kinds", default="3,2", help="comma-separated model kinds to train (3,2)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=0, help="PyTorch threads (0: all cores)")
    t.set_defaults(func=cmd_train_tz2)

    s = sub.add_parser("select", help="select series from TCIA and write a manifest")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_select)

    f = sub.add_parser("fetch", help="download the series of a manifest")
    f.add_argument("--manifest", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--split", default="train,test")
    f.add_argument("--record", action="store_true", help="store the SHA-256 of new series in the manifest")
    f.set_defaults(func=cmd_fetch)

    e = sub.add_parser("eval", help="benchmark Tomoz and the baselines on the test split")
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True, help="directory for results.csv, summary.json and summary.md")
    e.add_argument("--models", help="directory with tz1-2d.tzm and tz1-3d.tzm (default: built-in models)")
    e.add_argument("--limit", type=int)
    e.set_defaults(func=cmd_eval)

    pr = sub.add_parser("profiles", help="code the test split with every built-in predictor profile")
    pr.add_argument("--data", required=True, help="directory of volumes (.npy + .json)")
    pr.add_argument("--out", required=True, help="output CSV (e.g. ../eval/tz1/profiles.csv)")
    pr.add_argument("--version", type=int, choices=(2, 3), help="container version (default: the newest)")
    pr.set_defaults(func=cmd_profiles)

    g = sub.add_parser("golden", help="write golden test vectors for the Rust codec")
    g.add_argument("out")
    g.add_argument("--family", choices=("tz1", "tz2"), default="tz1", help="tz1.json or tz2.json")
    g.set_defaults(func=cmd_golden)

    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        stream=sys.stderr,
    )
    args.func(args)


if __name__ == "__main__":
    main()
