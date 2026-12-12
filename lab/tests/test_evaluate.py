"""Tests for evaluation summary metrics and formatting."""

from __future__ import annotations

import csv

from tomoz_lab import evaluate


def _write_rows(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=evaluate.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_eight_bit_throughput_and_small_group_ci(tmp_path):
    csv_path = tmp_path / "results.csv"
    rows = []
    for i in range(3):
        for codec, bps, enc_s, dec_s in [("tomoz", 2.0, 0.5, 0.5), ("jpeg-xl-e7", 2.5, 1.0, 0.25)]:
            rows.append(
                {
                    "id": f"mg-{i}",
                    "collection": "CMMD",
                    "modality": "MG",
                    "split": "test",
                    "depth": 1,
                    "height": 1000,
                    "width": 1000,
                    "bits_stored": 8,
                    "slice_spacing": "",
                    "codec": codec,
                    "bytes": int(bps * 1_000_000 / 8),
                    "bits_per_sample": bps,
                    "encode_s": enc_s,
                    "decode_s": dec_s,
                    "lossless": True,
                }
            )
    _write_rows(csv_path, rows)
    summary = evaluate.summarize(csv_path)
    mg = summary["groups"]["MG"]["codecs"]
    # 1,000,000 8-bit samples = 1 MB raw, encoded in 0.5 s => 2.0 MB/s (not 4.0 MB/s).
    assert mg["tomoz"]["encode_mb_per_s"] == 2.0
    assert mg["tomoz"]["decode_mb_per_s"] == 2.0
    assert mg["jpeg-xl-e7"]["tomoz_saving_percent"] == 20.0
    # n = 3 is too small for a bootstrap 95% confidence interval.
    assert "tomoz_saving_ci95" not in mg["jpeg-xl-e7"]
    md = evaluate.markdown(summary)
    assert "– (n<6)" in md
    assert "+20.0 %" in md
