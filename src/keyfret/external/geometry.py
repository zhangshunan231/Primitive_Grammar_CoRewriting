"""Pixel-space SVG adapter. Only the vectorizer output and foreground are inputs."""

from collections import defaultdict
from math import dist
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from skimage.measure import approximate_polygon
from keyfret.external import polyvector as pv
from keyfret.program.types import Point2


class Components:
    def __init__(self, n):
        self.parents = list(range(n))

    def root(self, i):
        while i != self.parents[i]:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, i, j):
        i, j = self.root(i), self.root(j)
        self.parents[max(i, j)] = min(i, j)


def node_key(x):
    return tuple(np.round(x, 6))


def endpoint_graph(curves, mask, min_length, radius):
    # Preserve vertices shared by the SVG, including tiny edges between
    # larger fragments. Bound the diameter of a contracted group to avoid
    # transitive collapse of many consecutive short edges.
    coords = {}
    edges = []
    for z in curves:
        i, j = [coords.setdefault(node_key(v), len(coords)) for v in (z[0], z[-1])]
        edges.append((i, j, z))
    vertices = np.array(list(coords), float)
    sets = Components(len(coords))
    lo = vertices.copy()
    hi = vertices.copy()
    small = []
    regular = []
    for i, j, z in edges:
        extent = float(np.max(np.ptp(z, axis=0)))
        if extent < min_length:
            small.append((extent, i, j, z))
        else:
            regular.append((i, j, z))
    for size, i, j, z in sorted(small, key=lambda r: r[:3]):
        a, b = sets.root(i), sets.root(j)
        low = np.minimum(lo[a], lo[b])
        high = np.maximum(hi[a], hi[b])
        if np.max(high - low) <= min_length:
            sets.join(i, j)
            lo[sets.root(i)] = low
            hi[sets.root(i)] = high
        else:
            regular.append((i, j, z))
    points = (lo + hi) * 0.5
    adj = defaultdict(list)
    clean = []
    seen = set()
    for i, j, z in regular:
        a, b = sets.root(i), sets.root(j)
        if a == b and np.max(np.ptp(z, axis=0)) < min_length:
            continue
        key = tuple(map(tuple, z))
        if key in seen or key[::-1] in seen:
            continue
        seen.add(key)
        adj[a].append(len(clean))
        adj[b].append(len(clean))
        clean.append((a, b, z))
    # Bridge only isolated mutual neighbours, never a branch or an existing chain.
    keys = sorted(adj)
    if not keys:
        raise ValueError("No nontrivial SVG edges")
    pts = points[keys]
    neighbours = cKDTree(pts).query_ball_point(pts, radius)
    bridged = 0
    for k, nb in enumerate(neighbours):
        if len(nb) != 2:
            continue
        l = next(v for v in nb if v != k)
        if l <= k or len(neighbours[l]) != 2:
            continue
        i, j = keys[k], keys[l]
        if len(adj[i]) != 1 or len(adj[j]) != 1 or adj[i] == adj[j]:
            continue
        line = np.linspace(points[i], points[j], max(3, int(radius * 2) + 1))
        xx, yy = np.floor(line).astype(int).T
        if not mask[yy.clip(0, mask.shape[0] - 1), xx.clip(0, mask.shape[1] - 1)].all():
            continue
        sets.join(i, j)
        points[sets.root(i)] = (points[i] + points[j]) * 0.5
        bridged += 1
    return (
        [(sets.root(i), sets.root(j), z) for i, j, z in clean],
        points,
        bridged,
        len(small),
    )


def trace(edges, points):
    adj = defaultdict(list)
    for k, (i, j, z) in enumerate(edges):
        adj[i].append(k)
        adj[j].append(k)
    used = set()

    def walk(start, k):
        i = start
        parts = []
        while k not in used:
            used.add(k)
            a, b, arr = edges[k]
            forward = a == i
            j = b if forward else a
            seg = (arr if forward else arr[::-1]).copy()
            seg[0], seg[-1] = points[i], points[j]
            parts.append(seg[1:] if parts else seg)
            if len(adj[j]) != 2:
                break
            i = j
            k = next((v for v in adj[i] if v not in used), k)
        return start, j, np.vstack(parts)

    paths = []
    for i in sorted(adj):
        if len(adj[i]) != 2:
            for k in adj[i]:
                if k not in used:
                    paths.append(walk(i, k))
    for k, (i, _, _) in enumerate(edges):
        if k not in used:
            paths.append(walk(i, k))
    assert len(used) == len(edges)
    return paths


def fit(chains, points, tol, shape):
    # Each horizontal segment enforces identical y, each vertical segment
    # identical x. Shared SVG vertices use the same variable across paths.
    vertices = list(points)
    paths = []
    for i, j, z in chains:
        simple = approximate_polygon(z, tolerance=tol)
        if len(simple) < 2:
            continue
        ids = [i]
        for v in simple[1:-1]:
            ids.append(len(vertices))
            vertices.append(v)
        ids.append(j)
        paths.append(ids)
    xy = np.array(vertices, dtype=float)
    sets = [Components(len(xy)) for _ in (0, 1)]
    active = set()
    for ids in paths:
        active.update(ids)
        for i, j in zip(ids, ids[1:]):
            dx, dy = abs(xy[i] - xy[j])
            axis = 1 if dx >= dy else 0
            sets[axis].join(i, j)
    for axis, components in enumerate(sets):
        blocks = defaultdict(list)
        for i in sorted(active):
            blocks[components.root(i)].append(i)
        for group in blocks.values():
            if len(group) > 1:
                xy[group, axis] = np.median(xy[group, axis])
    xy = (xy / np.array(shape[::-1])).clip(0.0, 1.0)
    out = []
    collapsed = 0
    for ids in paths:
        pts = pv._compress_polyline(Point2(*map(float, xy[i])) for i in ids)
        if len(pts) < 2:
            collapsed += 1
            continue
        out.extend(pv._split_backtracking_polyline(pts))
    fixed = tuple(pv._deduplicate_polylines(out))
    if not fixed:
        raise ValueError("No executable paths")
    for line in fixed:
        assert all((a.x == b.x) != (a.y == b.y) for a, b in zip(line, line[1:]))
        assert all(
            pv._direction(a, b) % 2 != pv._direction(b, c) % 2
            for a, b, c in zip(line, line[1:], line[2:])
        )
    return fixed, collapsed


def remove_redundant(chains, mask, width):
    # Keep junction-to-junction chains, loops and independent strokes.
    # Suppress only short terminal traces whose sampled points lie within
    # the ink radius of a longer stroke. Never prune recursively.
    degree = defaultdict(int)
    for i, j, _ in chains:
        degree[i] += 1
        degree[j] += 1
    extents = [max(np.ptp(z, axis=0)) for _, _, z in chains]
    long = [z for (_, _, z), extent in zip(chains, extents) if extent >= width]
    if not long:
        return chains
    ink = distance_transform_edt(mask)
    samples = []
    for z in long:
        for a, b in zip(z, z[1:]):
            samples.append(np.linspace(a, b, 1 + max(1, int(np.ceil(dist(a, b))))))
    points = np.vstack(samples)
    tree = cKDTree(points)
    xx, yy = np.floor(points).astype(int).T
    radii = np.minimum(
        0.5 * width, ink[yy.clip(0, mask.shape[0] - 1), xx.clip(0, mask.shape[1] - 1)]
    )
    keep = []
    for chain, extent in zip(chains, extents):
        i, j, z = chain
        if i != j and min(degree[i], degree[j]) == 1 and extent <= 0.5 * width:
            distances, ids = tree.query(z)
            if np.all(distances <= radii[ids]):
                continue
        keep.append(chain)
    return keep


def convert(features, svg, config):
    raw = pv.load_official_svg_polylines(svg)
    mask = features.foreground >= 0.5
    h, w = mask.shape
    curves = [np.array([(p.x * w, p.y * h) for p in z], float) for z in raw]
    widths = 2 * distance_transform_edt(mask)[features.centerline_mask]
    width = float(np.median(widths)) if len(widths) else 1.0
    minimum = max(config.minimum_segment_length * max(h, w), 0.25 * width)
    radius = max(1.5, config.stitch_endpoint_tolerance * max(h, w))
    tol = max(config.simplify_tolerance_px, 0.25 * width)
    edges, points, bridged, short = endpoint_graph(curves, mask, minimum, radius)
    chains = trace(edges, points)
    kept = remove_redundant(chains, mask, width)
    # Recompute degrees after removing a redundant spur.
    retraced = trace(kept, points) if len(kept) < len(chains) else chains
    paths, collapsed = fit(retraced, points, tol, mask.shape)
    return paths, dict(
        svg_edges=len(raw),
        width_px=width,
        min_extent=minimum,
        simplify_px=tol,
        radius=radius,
        short_edges=short,
        retained_edges=len(edges),
        bridged=bridged,
        chains=len(chains),
        redundant=len(chains) - len(kept),
        retraced=len(retraced),
        collapsed=collapsed,
        paths=len(paths),
        segments=sum(len(z) - 1 for z in paths),
    )
