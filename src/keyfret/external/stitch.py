"""Cell-local joining of PolyVector fragments after protecting periodic cuts."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from collections import defaultdict

from . import period as base

pv = base.geometry.pv
Point = base.geometry.Point2


def protected(paths, cuts):
    locked = set()
    offset = 0
    for i, _, positions in cuts:
        for k in range(len(positions)):
            j = i + offset + k
            assert paths[j][-1] == paths[j + 1][0]
            locked.update([(j, 1), (j + 1, 0)])
        offset += len(positions)
    return locked


def phase(mask, pitch, width, points, locked):
    # Locate a recurring low-ink separator that cuts few existing paths.
    proj = mask.sum(axis=0).astype(float)
    ink = np.flatnonzero(proj)
    start, end = ink[0], ink[-1] + 1
    density = gaussian_filter1d(proj, max(0.8, 0.2 * width))
    p = int(pitch)
    x = np.arange(p)
    dist = lambda a: abs((a - x + p / 2) % p - p / 2)
    inner = np.arange(start + int(0.45 * p), end - int(0.45 * p))
    cost = np.bincount(inner % p, weights=density[inner], minlength=p)
    cost /= np.maximum(1, np.bincount(inner % p, minlength=p)) * max(1, density.max())
    spans = np.array([(z[:, 0].min(), z[:, 0].max()) for z in points])
    for a, b in spans:
        if 0.08 * p < b - a <= 1.15 * p:
            depth = np.maximum(0, 0.5 * (b - a) - dist((a + b) * 0.5))
            cost += 0.55 * np.minimum(depth / width, 1) * p / (end - start)
    cost += 0.36 * (dist(start) + dist(end)) / p
    if locked:
        cost += 2 * np.mean(
            [np.minimum(1, dist(points[i][-side, 0]) / width) for i, side in locked],
            axis=0,
        )
    return float(np.argmin(cost))


def contained(paths, locked):
    # A one-edge duplicate fully retracing an existing edge carries no new ink.
    index = defaultdict(list)
    for i, z in enumerate(paths):
        for a, b in zip(z, z[1:]):
            x, y = (a.x, b.x) if a.y == b.y else (a.y, b.y)
            key = (0, a.y) if a.y == b.y else (1, a.x)
            index[key].append((min(x, y), max(x, y), i))
    return {
        i
        for group in index.values()
        for x, y, i in group
        if len(paths[i]) == 2
        and (i, 0) not in locked
        and (i, 1) not in locked
        and any(
            j != i
            and a <= x
            and b >= y
            and (b - a > y - x or len(paths[j]) > 2 or j < i)
            for a, b, j in group
        )
    }


def bridge(a, b, u, v, mask, limit):
    # u points out of the first fragment, v into the second.
    gap = b - a
    d = float(np.linalg.norm(gap))
    if d > limit or np.dot(u, v) < 0:
        return None
    if not d:
        return [], 0.0
    if np.dot(u, v) > 0:
        if not np.array_equal(np.sign(gap), u):
            return None
        route = [a, b]
    else:
        if gap @ u < 0 or gap @ v < 0:
            return None
        route = [a, np.where(u != 0, b, a), b]
    for x, y in zip(route, route[1:]):
        pts = np.linspace(x, y, int(np.ceil(2 * np.linalg.norm(y - x))) + 2)
        ix, iy = np.floor(pts).astype(int).T
        if not mask[iy.clip(0, len(mask) - 1), ix.clip(0, mask.shape[1] - 1)].all():
            return None
    return route[1:-1], d


def join(paths, info, mask):
    pitch, width, axis = info["pitch"], info["width_px"], info["axis"]
    locked = protected(paths, info["cuts"])
    log = dict(
        locked_ends=len(locked),
        seam=None,
        joins=[],
        duplicates=[],
        groups=[[i] for i in range(len(paths))],
    )
    if pitch is None or info["correlation"] < 0.45:
        return paths, log
    if axis:
        mask = mask.T
    h, w = mask.shape

    def pix(q):
        return (q.y * w, q.x * h) if axis else (q.x * w, q.y * h)

    def point(x, y):
        return (
            Point(float(y / h), float(x / w))
            if axis
            else Point(float(x / w), float(y / h))
        )

    xy = [np.array(list(map(pix, z))) for z in paths]
    seam = phase(mask, pitch, width, xy, locked)
    log["seam"] = seam
    redundant = contained(paths, locked)
    log["duplicates"] = sorted(redundant)
    ids = [i for i in range(len(paths)) if i not in redundant]
    spans = {i: (xy[i][:, 0].min(), xy[i][:, 0].max()) for i in ids}
    cells = {
        i: int(np.floor((0.5 * (lo + hi) - seam) / pitch))
        for i, (lo, hi) in spans.items()
    }
    ends = [
        (i, s)
        for i in ids
        for s in (0, 1)
        if (i, s) not in locked and paths[i][0] != paths[i][-1]
    ]
    reach = min(0.14 * pitch, max(1.5, 0.95 * width))
    candidates = []
    coords = np.array([xy[i][-s] for i, s in ends]).reshape(-1, 2)
    turns = defaultdict(list)

    def signature(u, v):
        return tuple(sorted((tuple(-u), tuple(v))))

    for z in xy:
        for a, b, c in zip(z, z[1:], z[2:]):
            turns[signature(np.sign(b - a), np.sign(c - b))].append(b)
    for l, r in sorted(cKDTree(coords).query_pairs(reach)):
        i, s = ends[l]
        j, t = ends[r]
        if i == j or cells[i] != cells[j]:
            continue
        a, b = coords[l], coords[r]
        u, v = a - xy[i][1 - 3 * s], xy[j][1 - 3 * t] - b
        la, lb = np.linalg.norm(u), np.linalg.norm(v)
        u, v = np.sign(u), np.sign(v)
        result = bridge(a, b, u, v, mask, reach)
        if result is None:
            continue
        corner, gap = result
        mid = corner[0] if corner else (a + b) * 0.5
        key = signature(u, v)
        turns[key].append(mid)
        candidates.append((i, s, j, t, corner, gap, mid, key, min(la, lb)))
    # Resolve competing branches in favor of substantial, recurrent strokes.
    ranked = []
    for i, s, j, t, corner, gap, mid, key, length in candidates:
        delta = abs(np.array(turns[key]) - mid)
        agreement = np.linalg.norm(delta - [pitch, 0], axis=1).min() < max(
            0.075 * pitch, 0.55 * width
        )
        if length < 0.65 * width and not agreement:
            continue
        if gap > 0 and not agreement and gap > 0.6 * width:
            continue
        merit = 1.3 * agreement + min(1.8, length / width) - 1.2 * gap / reach
        ranked.append((-merit, i, s, j, t, corner, gap))
    owner = {i: i for i in ids}
    groups = {i: [(i, 0)] for i in ids}
    lines = {i: paths[i] for i in ids}
    for _, i, s, j, t, corner, gap in sorted(ranked):
        a, b = owner[i], owner[j]
        if a == b:
            continue
        lo = min(spans[a][0], spans[b][0])
        hi = max(spans[a][1], spans[b][1])
        if hi - lo > 1.06 * pitch:
            continue

        def orient(g, i, s):
            z = groups[g]
            if z[0] == (i, s):
                return z, lines[g]
            if z[-1] == (i, 1 - s):
                return [(k, 1 - d) for k, d in reversed(z)], lines[g][::-1]
            return None, None

        left, x = orient(a, i, s)
        right, y = orient(b, j, t)
        if not left or not right:
            continue
        line = pv._compress_polyline((*reversed(x), *(point(*c) for c in corner), *y))
        if line[0] == line[-1]:
            continue
        if any(
            pv._direction(q, r) % 2 == pv._direction(r, v) % 2
            for q, r, v in zip(line, line[1:], line[2:])
        ):
            continue
        group = [(k, 1 - d) for k, d in reversed(left)] + right
        del groups[a], groups[b]
        g = min(a, b)
        groups[g] = group
        lines[g] = line
        spans[g] = (lo, hi)
        for k, d in group:
            owner[k] = g
        log["joins"].append(
            dict(ends=[i, s, j, t], gap=gap, cell=cells[i], span=float(hi - lo))
        )
    log["groups"] = [[k for k, d in groups[g]] for g in sorted(groups)]
    return tuple(lines[g] for g in sorted(groups)), log


def convert(features, svg, config):
    old, info = base.convert(features, svg, config)
    paths, log = join(old, info, features.foreground >= 0.5)
    info.update(
        **log,
        period_paths=len(old),
        paths=len(paths),
        segments=sum(len(z) - 1 for z in paths),
        n_joins=len(log["joins"]),
        n_bridges=sum(q["gap"] > 0 for q in log["joins"])
    )
    assert len(paths) == len(old) - info["n_joins"] - len(log["duplicates"])
    return paths, info, old
