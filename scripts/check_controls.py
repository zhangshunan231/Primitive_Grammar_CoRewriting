"""Recompute ablation statistics and operator counts from paired, anonymous records."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from keyfret.experiments.statistics import paired_wilcoxon, holm_adjust

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with (ROOT / "results" / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def compare(row, **computed):
    for k, value in computed.items():
        if not math.isclose(float(row[k]), value, abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError((k, row, value))


def ablations():
    rows = load("table4_per_image.csv")
    refs = load("table4_stats_tests.csv")
    lookup = {(v["id"], v["variant"]): v for v in rows}
    assert len(lookup) == len(rows) == 230 * 11
    by_key = {(v["subset"], v["method"], v["metric"]): v for v in refs}
    assert len(by_key) == len(refs) == 88
    for subset in ("all", "real"):
        sample = [
            v
            for v in rows
            if v["variant"] == "full" and (subset == "all" or v["dataset"] == subset)
        ]
        for metric in (
            "operator_f1",
            "prototype_f1",
            "boundary_f1",
            "free_parameter_count",
        ):
            tests = []
            for method in sorted(set(v["variant"] for v in rows)):
                target = by_key[subset, method, metric]
                values = []
                groups = defaultdict(list)
                for v in sample:
                    x = float(lookup[v["id"], method][metric])
                    values.append(x)
                    groups[v["source_motif_id"]].append(x - float(v[metric]))
                differences = [mean(g) for g in groups.values()]
                compare(
                    target,
                    mean=mean(values),
                    sd=stdev(values),
                    n=len(sample),
                    n_sources=len(groups),
                    delta_source=mean(differences),
                    delta_image=mean(
                        x - float(v[metric]) for x, v in zip(values, sample)
                    ),
                )
                if method != "full":
                    tests.append(
                        (target, paired_wilcoxon(differences, [0.0] * len(groups)))
                    )
            for (target, p), adj in zip(tests, holm_adjust([p for _, p in tests])):
                compare(target, p_raw=p, p_holm=adj)
    print("Verified 88 ablation summaries including 80 paired tests.")


def operators():
    rows = load("operator_per_image.csv")
    assert (
        len({(r["id"], r["method"], r["operator"]) for r in rows}) == len(rows) == 1840
    )
    for target in load("operators.csv"):
        values = {}
        for method, prefix in [("full", "full"), ("sequential_recovery", "seq")]:
            group = [
                x
                for x in rows
                if x["operator"] == target["operator"] and x["method"] == method
            ]
            assert len(group) == 230
            tp, fp, fn = [sum(int(x[k]) for x in group) for k in ("tp", "fp", "fn")]
            compare(
                target, images=sum(int(x["ref"]) > 0 for x in group), reference=tp + fn
            )
            values.update(
                {
                    prefix + "_" + k: z
                    for k, z in zip(
                        ("tp", "fp", "fn", "f1"),
                        (tp, fp, fn, 2 * tp / (2 * tp + fp + fn)),
                    )
                }
            )
        compare(target, **values, delta=values["full_f1"] - values["seq_f1"])
    print("Verified four operator rows with pooled TP, FP, FN and micro F1.")


if __name__ == "__main__":
    ablations()
    operators()
