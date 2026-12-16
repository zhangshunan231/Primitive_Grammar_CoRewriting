"""Score geometric and typed equivalent-reference checks on the formal Synthetic subset."""

import csv
import gzip
import json
from copy import deepcopy
from itertools import product
from statistics import mean
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from keyfret.experiments import metrics
from keyfret.program.serialization import program_from_dict, load_program
from keyfret.program.executor import execute_program
from keyfret.geometry.polyline import stroke_centerlines
from keyfret.render.rasterizer import render_hard
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from dataclasses import dataclass
from functools import cached_property

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "work/bands"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def savecsv(target, data):
    with target.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def paired(a):
    b = deepcopy(a)
    root_id = b["root_id"]
    nodes = b["nodes"]
    main = nodes[root_id]
    first = main["child"]
    dx, dy = main["displacement"]

    def duplicate(key):
        new = key + "_next"
        n = deepcopy(nodes[key])
        if n["type"] == "instance":
            old = n["instance_id"]
            newid = old + "_next"
            item = deepcopy(b["instances"][old])
            item["transform"]["tx"] += dx
            item["transform"]["ty"] += dy
            b["instances"][newid] = item
            n["instance_id"] = newid
        else:
            assert n["type"] == "connect"
            n["children"] = [duplicate(v) for v in n["children"]]
        nodes[new] = n
        return new

    second = duplicate(first)
    nodes["paired_units"] = dict(type="group", children=[first, second])
    main.update(count=2, displacement=[2 * dx, 2 * dy], child="paired_units")
    b["active_cover_ids"] = list(b["instances"])

    # Translation order differs for the grouped copy. Match the original
    # renderer's subpixel rounding at grid lines to within machine precision.
    def raster(data):
        return np.asarray(
            render_hard(program_from_dict(data), width=256, height=256, supersampling=4)
        )

    target = raster(a)
    if not np.array_equal(target, raster(b)):
        for sign in (np.inf, -np.inf):
            c = deepcopy(b)
            for step in range(8):
                for name, v in c["instances"].items():
                    if name.endswith("_next"):
                        v["transform"]["tx"] = float(
                            np.nextafter(v["transform"]["tx"], sign)
                        )
                if np.array_equal(target, raster(c)):
                    print("subpixel rounding", step + 1, sign)
                    return c
        raise ValueError("No numerically equivalent rendering")
    return b


METHODS = ("Full", "Seq", "PolyVector")
POSITIONS = (1, 2, 3)
DICES = (0.75, 0.80, 0.85)
N = 256
EPS = 1e-8  # pixel units, only for numerical roundoff


def segments(paths):
    # Unoriented centreline segments with width, ignoring path IDs, leaf order and grouping.
    for z in paths:
        for line in stroke_centerlines(z.points, z.double_line_spacing):
            for a, b in zip(line, line[1:]):
                ends = sorted([(a.x, a.y), (b.x, b.y)])
                yield np.array([*ends[0], *ends[1], z.stroke_width]) * N


def tiles(segs, d, k):
    # Any segment of minimum projection still available must start a new chain.
    delta = np.array([*d, *d, 0.0]) / k
    order = sorted(range(len(segs)), key=lambda i: segs[i] @ delta)
    pool = set(order)
    for i in order:
        if i not in pool:
            continue
        pool.remove(i)
        for j in range(1, k):
            target = segs[i] + delta * j
            match = next(
                (
                    h
                    for h in order
                    if h in pool and np.max(np.abs(segs[h] - target)) <= EPS
                ),
                None,
            )
            if match is None:
                return False
            pool.remove(match)
    return not pool


def factor(segs, d):
    assert len(segs) > 0 and np.linalg.norm(d) > EPS
    return next(
        k for k in range(len(segs), 0, -1) if len(segs) % k == 0 and tiles(segs, d, k)
    )


def raster(paths):
    im = Image.new("L", (N * 4, N * 4), 255)
    draw = ImageDraw.Draw(im)
    for z in paths:
        for line in stroke_centerlines(z.points, z.double_line_spacing):
            draw.line(
                [(v.x * N * 4, v.y * N * 4) for v in line],
                fill=0,
                width=max(1, round(z.stroke_width * N * 4)),
                joint="curve",
            )
    return np.asarray(im.resize((N, N), Image.Resampling.LANCZOS)) < 128


@dataclass
class Repeat:
    key: str
    count: int
    k: int
    step: np.ndarray
    mask: np.ndarray

    @cached_property
    def distances(self):
        return (
            distance_transform_edt(~self.mask)
            if self.mask.any()
            else np.full(self.mask.shape, np.inf)
        )


def repeats(p):
    full = execute_program(p)
    out = []
    for key, n in p.nodes.items():
        if n.node_type.value != "repeat":
            continue
        paths = [z for z in full if key in z.operator_ancestors]
        # The dataset contains no outer transformations of a Repeat.
        assert paths and all(
            all(
                p.nodes[j].node_type.value in ("compose", "group", "connect")
                for j in z.node_ancestors[: z.node_ancestors.index(key)]
            )
            for z in paths
        )
        child = execute_program(p, root_id=n.children[0])
        d = np.array(n.params["displacement"], float) * N
        k = factor(list(segments(child)), d)
        out.append(Repeat(key, int(n.params["count"]) * k, k, d / k, raster(paths)))
    return out


def compare(x, y):
    err = min(np.linalg.norm(x.step - y.step), np.linalg.norm(x.step + y.step))
    den = int(x.mask.sum() + y.mask.sum())
    a = x.distances[y.mask]
    b = y.distances[x.mask]
    dice = {
        px: float(((a <= px).sum() + (b <= px).sum()) / den) if den else 0.0
        for px in POSITIONS
    }
    return x.count == y.count, float(err), dice


def match(pairs, npred, nref, px, threshold):
    edges = np.zeros((npred, nref), dtype=bool)
    for (i, j), (same, err, dice) in pairs.items():
        edges[i, j] = same and err <= px + EPS and dice[px] >= threshold
    tp = 0
    if edges.any():
        tp = int(
            (
                maximum_bipartite_matching(csr_matrix(edges), perm_type="column") >= 0
            ).sum()
        )
    return tp, 2 * tp / (npred + nref) if npred + nref else 1.0


def selftest():
    d = np.array([6.0, 0.0])
    seg = np.array([2.0, 3.0, 2.0, 4.0, 1.0])
    assert factor([seg + [3, 0, 3, 0, 0], seg], d) == 2
    assert factor([seg + [3, 0, 3, 0, 0.1], seg], d) == 1
    mask = np.zeros((16, 16), bool)
    mask[5, 5] = 1
    x = Repeat("a", 4, 1, d, mask)
    y = Repeat("b", 4, 2, -d, np.roll(mask, 2, axis=0))
    pair = compare(x, y)
    assert pair == (True, 0.0, {1: 0.0, 2: 1.0, 3: 1.0})
    assert match({(0, 0): pair, (1, 0): pair}, 2, 1, 2, 0.80) == (1, 2 / 3)
    assert match({(0, 0): pair, (1, 0): pair, (0, 1): pair}, 2, 2, 2, 0.80) == (2, 1.0)
    y.count = 3
    assert match({(0, 0): compare(x, y)}, 1, 1, 2, 0.80) == (0, 0.0)
    y.count = 4
    y.step = d + [0, 2.01]
    assert match({(0, 0): compare(x, y)}, 1, 1, 2, 0.80) == (0, 0.0)
    assert match({}, 0, 1, 2, 0.80) == (0, 0.0)


def summary(tag, grid, k1, k2):
    savecsv(D / (tag + "_per_image.csv"), grid)
    out = []
    for a, b in sorted(set((x[k1], x[k2]) for x in grid)):
        row = {k1: a, k2: b}
        for m in METHODS:
            sub = [x for x in grid if (x[k1], x[k2], x["method"]) == (a, b, m)]
            assert len(sub) == len(set(x["id"] for x in sub)) == 21
            for letter in "AB":
                row[m + "_" + letter] = mean(x[letter] for x in sub)
        out.append(row)
        print(tag, a, b, *(round(v, 6) for v in list(row.values())[2:]), flush=True)
    savecsv(D / (tag + ".csv"), out)


def run_formal():
    selftest()
    D.mkdir(exist_ok=True, parents=True)
    rows = []
    for q in read(ROOT / "data/synthetic/split.json"):
        a = read(ROOT / q["reference_program"])
        top = a["nodes"][a["root_id"]]
        if top["type"] != "repeat" or top["count"] != 4:
            continue
        rows.append(q)
        dest = D / "references" / q["id"]
        dest.mkdir(exist_ok=True, parents=True)
        for letter, data in [("A", a), ("B", paired(a))]:
            (dest / (letter + ".json")).write_text(
                json.dumps(data, indent=2), encoding="utf8"
            )
    assert len(rows) == 21
    archives = {}
    for m, archive in zip(METHODS, ("synthetic", "sequential", "polyvector")):
        with gzip.open(
            ROOT / "results" / (archive + "_predictions.json.gz"), "rt", encoding="utf8"
        ) as stream:
            archives[m] = json.load(stream)
    geo = []
    typed = []
    diagnostics = []
    periods = []
    for q in rows:
        u = q["id"]
        ref = [
            load_program(D / "references" / u / (letter + ".json")) for letter in "AB"
        ]
        ra, rb = [
            np.asarray(render_hard(z, width=N, height=N, supersampling=4)) for z in ref
        ]
        assert np.array_equal(ra, rb)
        targets = [repeats(z) for z in ref]
        (a,), (b,) = targets
        assert (a.count, a.k, b.count, b.k) == (4, 1, 4, 2)
        assert np.array_equal(a.mask, ra < 128) and np.array_equal(b.mask, rb < 128)
        assert compare(a, b)[1] <= EPS
        periods.append(
            dict(
                id=u,
                A_units=a.count,
                B_units=b.count,
                A_factor=a.k,
                B_factor=b.k,
                A_dx=a.step[0],
                A_dy=a.step[1],
                B_dx=b.step[0],
                B_dy=b.step[1],
                delta=compare(a, b)[1],
                pixel_diff=int((ra != rb).sum()),
            )
        )
        for m in METHODS:
            pred = program_from_dict(archives[m][u])
            hyp = repeats(pred)
            pairs = []
            for letter, tar in zip("AB", targets):
                graph = {
                    (i, j): compare(x, y)
                    for i, x in enumerate(hyp)
                    for j, y in enumerate(tar)
                }
                pairs.append(graph)
                for (i, j), (same, err, ds) in graph.items():
                    x, y = hyp[i], tar[j]
                    diagnostics.append(
                        dict(
                            id=u,
                            method=m,
                            reference=letter,
                            pred_key=x.key,
                            ref_key=y.key,
                            pred_count=x.count,
                            pred_factor=x.k,
                            ref_count=y.count,
                            count_equal=int(same),
                            pred_dx=x.step[0],
                            pred_dy=x.step[1],
                            step_error_px=err,
                            dice1=ds[1],
                            dice2=ds[2],
                            dice3=ds[3],
                        )
                    )
            for px, dice in product(POSITIONS, DICES):
                (ta, ga), (tb, gb) = [
                    match(g, len(hyp), len(z), px, dice) for g, z in zip(pairs, targets)
                ]
                geo.append(
                    dict(
                        id=u,
                        method=m,
                        position_px=px,
                        dice=dice,
                        A=ga,
                        B=gb,
                        equal=int(ga == gb),
                        predicted=len(hyp),
                        reference=len(targets[0]),
                        tp_A=ta,
                        tp_B=tb,
                    )
                )
            for occ, par in product([0.01, 0.015, 0.02, 0.03], [0.01, 0.015, 0.02]):
                both = [
                    metrics.operator_metrics(
                        pred,
                        z,
                        path_tolerance=occ,
                        parameter_tolerance=par,
                        count_tolerance=0,
                        scope_f1_threshold=0.8,
                    )
                    for z in ref
                ]
                v = dict(
                    id=u,
                    method=m,
                    occurrence=occ,
                    operator_param=par,
                    A=both[0]["operator_f1"],
                    B=both[1]["operator_f1"],
                )
                for letter, res in zip("AB", both):
                    for key in [
                        "operator_matches",
                        "predicted_operator_count",
                        "reference_operator_count",
                    ]:
                        v[letter + "_" + key] = res[key]
                typed.append(v)
    assert len(geo) == 567 and len(typed) == 756
    summary("S5", geo, "position_px", "dice")
    summary("S6", typed, "occurrence", "operator_param")
    savecsv(D / "S5_pairs.csv", diagnostics)
    savecsv(D / "S5_periods.csv", periods)
    print("equal", sum(x["equal"] for x in geo), "of", len(geo))
    assert all(x["equal"] for x in geo)
    for name in ("S5", "S6", "S5_per_image", "S6_per_image"):

        def load_csv(p):
            with p.open(encoding="utf8") as stream:
                return list(csv.DictReader(stream))

        assert load_csv(D / (name + ".csv")) == load_csv(
            ROOT / "results" / (name + ".csv")
        ), name
    print("Verified both reference grids and all per-image scores.")


if __name__ == "__main__":
    run_formal()
