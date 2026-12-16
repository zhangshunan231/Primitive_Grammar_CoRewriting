"""Ensure a fresh checkout includes every input used by the public examples."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_synthetic_inventory():
    data = ROOT / "data/synthetic"
    rows = json.loads((data / "split.json").read_text(encoding="utf8"))
    ids = {x["id"] for x in rows}
    assert len(ids) == len(rows) == 100
    for row in rows:
        for key in ("image", "reference_program"):
            path = ROOT / row[key]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row[key + "_sha256"]
        assert (data / "polyvector" / (row["id"] + ".svg")).is_file()
    for method in ("synthetic", "polyvector", "flat", "sequential"):
        path = ROOT / "results" / (method + "_predictions.json.gz")
        with gzip.open(path, "rt", encoding="utf8") as f:
            assert set(json.load(f)) == ids


def test_source_groups():
    with (ROOT / "results/main.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(v["id"], v["method"]) for v in rows}) == 690
    clusters = json.loads((ROOT / "results/table3_clusters.json").read_text(encoding="utf8"))
    groups = {}
    for row in rows:
        groups.setdefault(row["source_motif_id"], set()).add(row["id"])
    assert len(clusters) == len(groups) == 218
    assert [set(v) for v in clusters] == [groups[k] for k in sorted(groups)]
    real = [v for v in rows if v["dataset"] == "real"]
    assert len({v["id"] for v in real}) == 50
    assert len({v["source_motif_id"] for v in real}) == 38
