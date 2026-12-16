"""Replay the geometry-only Real50 selector from archived numeric descriptors."""

from ast import literal_eval
from collections import defaultdict
from pathlib import Path
from statistics import median
from math import hypot, exp, isclose
import csv

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "results" / ("scale_" + name + ".csv")).open(
        encoding="utf8"
    ) as stream:
        return list(csv.DictReader(stream))


def choose(block):
    periods = [z["pitch"] for z in block if z["pitch"] and z["confidence"] >= 0.55]
    median_pitch = median(periods) if periods else None
    for z in block:
        # Weight the fraction of stroke length explained by each repeat by
        # agreement with the robust period, normalized to the input canvas.
        evidence = []
        for fraction, delta, count in z["reps"]:
            if median_pitch:
                residual = hypot(delta[0] - median_pitch, delta[1]) / median_pitch
                match = exp(-0.5 * (residual / 0.12) ** 2)
            else:
                match = 0
            evidence.append(fraction * match)
        # Favor a single coherent repeated motif, retaining secondary parts.
        coherence = 0.7 * max(evidence, default=0) + 0.3 * sum(evidence)
        z.update(
            median_pitch=median_pitch,
            coherence=coherence,
            score=coherence * z["coverage"] - z["loss"],
        )
    return max(block, key=lambda z: (z["score"], -z["loss"]))


def main():
    groups = defaultdict(list)
    for row in read("candidates"):
        for key in ("pitch", "confidence", "coverage", "loss"):
            row[key] = float(row[key]) if row[key] else None
        row["reps"] = literal_eval(row["reps"])
        groups[row["id"]].append(row)
    expected = read("decisions")
    assert len(groups) == len(expected) == 50
    for ref in expected:
        actual = choose(groups[ref["id"]])
        assert actual["size"] == ref["size"] and isclose(
            actual["score"], float(ref["score"]), abs_tol=1e-10
        )
    print(
        "Verified 50 scale decisions using",
        sum(map(len, groups.values())),
        "candidate records.",
    )


if __name__ == "__main__":
    main()
