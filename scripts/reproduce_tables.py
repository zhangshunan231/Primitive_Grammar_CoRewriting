"""Recompute the main comparison from archived per-image data. No inference required."""

import csv
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from keyfret.experiments import statistics as stats

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results"
OUTPUT = ROOT / "work/tables"
SUBSETS = ("all", "synthetic", "vector", "real")
METHODS = ("v10_common", "flat_vectorization", "polyvector_fixed_grammar")
KEYS = ("operator_f1", "prototype_f1", "boundary_f1")
METRICS = KEYS
HEADERS = (*KEYS, "free_parameter_count", "center_path_distance", "runtime_seconds")
SEED = 20261214
B = 50_000


def read(name):
    with (INPUT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            check(actual[key], value)
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            check(a, b)
    elif isinstance(expected, (float, int)):
        if not isclose(float(actual), expected, abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError((actual, expected))
    elif actual != expected:
        raise ValueError((actual, expected))


def load_clusters(rows):
    # Preserve the archived order so each seeded draw selects the same motifs.
    clusters = json.loads((INPUT / "table3_clusters.json").read_text(encoding="utf8"))
    members = [sid for group in clusters for sid in group]
    if Counter(members) != Counter(row["id"] for row in rows):
        raise ValueError("Each Table 3 image must appear in exactly one cluster")
    if len(clusters) != 218 or any(not group for group in clusters):
        raise ValueError("Expected 218 nonempty source groups")
    return {sid: i for i, group in enumerate(clusters) for sid in group}


def significance(metric, p_holm):
    if metric == "runtime_seconds":
        return ""
    return "*" * sum(p_holm < limit for limit in (0.05, 0.01, 0.001))


def aggregate(rows, index, clusters):
    subsets = {s: [r for r in rows if s == "all" or r["dataset"] == s] for s in SUBSETS}
    cells, comparisons = {}, {}
    for subset, group in subsets.items():
        for method in METHODS:
            for metric in HEADERS:
                series = [index[r["id"], method][metric] for r in group]
                values = [v for v in series if v is not None]
                assert len(values) >= 2
                cells[subset, method, metric] = dict(
                    mean=mean(values),
                    sd=stdev(values),
                    n_total=len(series),
                    n_defined=len(values),
                )
    for metric in HEADERS[:-1]:
        tests = []
        for subset, group in subsets.items():
            for baseline in METHODS[1:]:
                deltas = defaultdict(list)
                for row in group:
                    sid = row["id"]
                    a, b = (
                        index[sid, method][metric] for method in (METHODS[0], baseline)
                    )
                    if a is not None and b is not None:
                        deltas[clusters[sid]].append(a - b)
                differences = [mean(values) for values in deltas.values()]
                raw = stats.paired_wilcoxon(differences, [0] * len(differences))
                tests.append(((subset, baseline, metric), len(differences), raw))
        corrected = stats.holm_adjust([raw for _, _, raw in tests])
        for (key, n, raw), adjusted in zip(tests, corrected, strict=True):
            comparisons[key] = dict(n_source_motifs=n, p_raw=raw, p_holm=adjusted)
    return cells, comparisons


def intervals(rows, index, clusters):
    wide = []
    for row in rows:
        r = dict(subset=row["dataset"].title(), cluster=clusters[row["id"]])
        for key in KEYS:
            r["full_" + key] = index[row["id"], METHODS[0]][key]
            r["polyvector_" + key] = index[row["id"], METHODS[2]][key]
            r["delta_" + key] = r["full_" + key] - r["polyvector_" + key]
        wide.append(r)
    ci = []
    for subset in ["All", "Real"]:
        rows = [r for r in wide if subset == "All" or r["subset"] == subset]
        groups, cluster = np.unique([r["cluster"] for r in rows], return_inverse=True)
        n = len(groups)
        assert n == (218 if subset == "All" else 38)
        sizes = np.bincount(cluster)
        diff = np.array([[r["delta_" + k] for k in KEYS] for r in rows])
        sums = np.zeros((n, len(KEYS)))
        np.add.at(sums, cluster, diff)
        rng = np.random.default_rng(SEED)
        means = []
        for _ in range(B // 1000):
            # One draw per source motif, jointly for both methods and all outcomes.
            ids = rng.integers(0, n, size=(1000, n))
            means.append(sums[ids].sum(axis=1) / sizes[ids].sum(axis=1)[:, None])
        lo, hi = np.quantile(np.vstack(means), [0.025, 0.975], axis=0, method="linear")
        for j, k in enumerate(KEYS):
            ci.append(
                dict(
                    subset=subset,
                    metric=k,
                    n_images=len(rows),
                    n_motifs=n,
                    full_mean=np.mean([r["full_" + k] for r in rows]),
                    polyvector_mean=np.mean([r["polyvector_" + k] for r in rows]),
                    full_minus_polyvector=diff[:, j].mean(),
                    ci95_lower=lo[j],
                    ci95_upper=hi[j],
                    bootstrap="paired source-motif cluster percentile, image-weighted",
                    draws=B,
                    seed=SEED,
                )
            )
            print(subset, k, *(round(i, 6) for i in (diff[:, j].mean(), lo[j], hi[j])))
    for values, expected in zip(ci, read("table3_ci.csv"), strict=True):
        for key, value in values.items():
            check(
                value, expected[key] if isinstance(value, str) else float(expected[key])
            )
    save("table3_ci.csv", ci)


def main():
    expected = json.loads((INPUT / "expected.json").read_text(encoding="utf8"))
    data = read("main.csv")
    rows = [r for r in data if r["method"] == METHODS[0]]
    index = {
        (r["id"], r["method"]): {k: float(r[k]) if r[k] else None for k in HEADERS}
        for r in data
    }
    if len(index) != 690 or len(data) != 690 or len(rows) != 230:
        raise ValueError("Incomplete main results")
    clusters = load_clusters(rows)
    cells, tests = aggregate(rows, index, clusters)
    table3 = [dict(subset=s, method=m, metric=k, **v) for (s, m, k), v in cells.items()]
    paired = [
        dict(subset=s, baseline=m, metric=k, **v, stars=significance(k, v["p_holm"]))
        for (s, m, k), v in tests.items()
    ]
    for r in expected["table3"]:
        check(
            cells[r["subset"], r["method"], r["metric"]],
            {k: r[k] for k in ("mean", "sd", "n_total", "n_defined")},
        )
    for r in expected["paired_tests"]:
        check(
            tests[r["subset"], r["baseline"], r["metric"]],
            {k: r[k] for k in ("n_source_motifs", "p_raw", "p_holm")},
        )
    save("table3.csv", table3)
    save("table3_tests.csv", paired)
    intervals(rows, index, clusters)
    print("Verified Table 3, paired tests and confidence intervals in", OUTPUT)


if __name__ == "__main__":
    main()
