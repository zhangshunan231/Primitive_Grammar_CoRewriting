"""Evaluate archived Synthetic predictions with the release metrics."""

import csv
import gzip
import json
import math
from pathlib import Path

from keyfret.experiments.metrics import evaluate_program
from keyfret.program.serialization import load_program, program_from_dict
from keyfret.program.canonicalize import canonicalize_program
from keyfret.v10.engine import settings
from keyfret.v10.operators import NAMES, operator_counts

ROOT = Path(__file__).resolve().parents[1]


ARCHIVES = {
    "v10_common": "synthetic",
    "flat_vectorization": "flat",
    "polyvector_fixed_grammar": "polyvector",
    "sequential_recovery": "sequential",
}


def check(method):
    options = settings()[0]["evaluation"]
    sequential = method == "sequential_recovery"
    csv_name = "table4_per_image.csv" if sequential else "main.csv"
    with (ROOT / "results" / csv_name).open(encoding="utf8") as stream:
        scores = {
            row["id"]: row
            for row in csv.DictReader(stream)
            if row["dataset"] == "synthetic"
            and row["variant" if sequential else "method"] == method
        }
    with gzip.open(
        ROOT / "results" / (ARCHIVES[method] + "_predictions.json.gz"),
        "rt",
        encoding="utf8",
    ) as stream:
        archive = json.load(stream)
    if len(scores) != 100 or set(scores) != set(archive):
        raise ValueError("Incomplete score table")
    operator_rows = {}
    if method in ("v10_common", "sequential_recovery"):
        label = "full" if method == "v10_common" else method
        with (ROOT / "results/operator_per_image.csv").open(encoding="utf8") as stream:
            operator_rows = {
                (v["id"], v["operator"]): tuple(int(v[k]) for k in ("tp", "fp", "fn"))
                for v in csv.DictReader(stream)
                if v["dataset"] == "synthetic" and v["method"] == label
            }
        if len(operator_rows) != len(scores) * len(NAMES):
            raise ValueError("Incomplete per-operator table")
    for sid, row in scores.items():
        reference = load_program(ROOT / "data/synthetic/references" / (sid + ".json"))
        state = program_from_dict(archive[sid])
        actual = evaluate_program(state, reference, **options)
        if operator_rows:
            counts = operator_counts(state, canonicalize_program(reference), options)
            for kind, (tp, predicted, expected) in counts.items():
                record = operator_rows[sid, NAMES[kind]]
                if (tp, predicted - tp, expected - tp) != record:
                    raise ValueError((method, sid, NAMES[kind], record))
        for key in (
            "operator_f1",
            "prototype_f1",
            "boundary_f1",
            "free_parameter_count",
            "center_path_distance",
        ):
            if key in row and not math.isclose(
                actual[key], float(row[key]), rel_tol=0, abs_tol=1e-10
            ):
                raise ValueError((method, sid, key, actual[key], row[key]))
    print("Verified", method, len(scores), flush=True)


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers == 1:
        for method in ARCHIVES:
            check(method)
    else:
        with ProcessPoolExecutor(max_workers=min(4, args.workers)) as pool:
            list(pool.map(check, ARCHIVES))
