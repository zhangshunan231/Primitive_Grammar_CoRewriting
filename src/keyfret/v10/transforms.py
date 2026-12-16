from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from keyfret.graph.cover import _canonical_path_frame
from keyfret.graph.primitive_graph import _orthogonal_vertices
from keyfret.preprocess.skeleton import _neighbors, trace_skeleton_chains
from keyfret.program.executor import execute_program
from keyfret.program.nodes import (
    compose_node,
    instance_node,
    reflect_node,
    repeat_node,
    rotate_repeat_node,
)
from keyfret.program.types import (
    InstanceTransform,
    PathPrototype,
    PrimitiveInstance,
    ProgramState,
)
from keyfret.program.validation import validate_program

from .lattice import candidate_periods, candidate_phases

IDENTITY = np.eye(2)
QUARTER = np.asarray([[0, -1], [1, 0]])
ROTATIONS = (IDENTITY, QUARTER, -IDENTITY, -QUARTER)
NEIGHBORS = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Map:
    linear: np.ndarray
    offset: np.ndarray

    def composed(self, before):
        return Map(
            np.einsum("ij,jk->ik", self.linear, before.linear),
            (self.linear * before.offset).sum(axis=1) + self.offset,
        )

    def inverse(self):
        return Map(self.linear.T, -(self.linear.T * self.offset).sum(axis=1))

    def sample(self, image, order=0):
        size = np.asarray(image.shape[::-1], dtype=float)
        grid = self.linear * size[:, None] / size[None, :]
        offset = size * self.offset + 0.5 * grid.sum(axis=1) - 0.5
        return ndimage.affine_transform(
            image, grid[::-1, ::-1], offset[::-1], order=order, mode="constant"
        )


@dataclass(frozen=True)
class Symmetry:
    kind: str
    score: float
    anchor: tuple[float, ...]
    operation: Map
    turns: int = 0
    axis: int = -1


@dataclass(frozen=True)
class Orbit:
    seed: np.ndarray
    maps: tuple[Map, ...]
    score: float
    mask: np.ndarray


def around(matrix, center):
    p = np.asarray(center)
    return Map(matrix, p - (matrix * p).sum(axis=1))


def major_components(foreground):
    mask = foreground >= 0.5
    labels, _ = ndimage.label(mask, structure=NEIGHBORS)
    size = np.bincount(labels.ravel())
    keep = sorted(
        (i for i in range(1, len(size)) if size[i] >= max(18, 0.035 * mask.sum())),
        key=lambda i: (-size[i], i),
    )[:16]
    comps = [labels == i for i in keep]
    dims = np.asarray(mask.shape)
    centers = np.asarray(
        [
            ((np.argwhere(component).mean(axis=0) + 0.5) / dims)[::-1]
            for component in comps
        ]
    )
    return mask, comps, centers


def image_symmetries(foreground, mask, centers):
    h, w = mask.shape
    if len(centers) < 2:
        return []
    coords = np.argwhere(mask)
    box_center = (
        (np.percentile(coords, (1, 99), axis=0).mean(axis=0) + 0.5)
        / np.asarray(mask.shape)
    )[::-1]
    soft = np.clip((foreground - 0.20) / 0.80, 0, 1)
    zoom = min(1.0, 112 / max(mask.shape))
    small = ndimage.zoom(soft, zoom, order=1, prefilter=False) if zoom < 1 else soft
    denom = float(np.sum(small**2))
    candidates = []

    def likeness(operation):
        other = operation.sample(small, order=1)
        return float(2 * np.sum(small * other) / (denom + np.sum(other**2)))

    for axis in (0, 1):
        matrix = IDENTITY.copy()
        matrix[axis, axis] = -1
        coordinates = {round(float(box_center[axis]), 4)}
        for i, a in enumerate(centers):
            for b in centers[i + 1 :]:
                if (
                    abs(a[1 - axis] - b[1 - axis]) <= 0.025
                    and abs(a[axis] - b[axis]) >= 0.06
                ):
                    coordinates.add(round(float((a[axis] + b[axis]) / 2), 4))
        coordinates = {v for v in coordinates if abs(v - box_center[axis]) <= 0.075}
        best = None
        for value in sorted(coordinates):
            for pixel_offset in (0, -1, 1, -2, 2):
                position = value + pixel_offset / (2 * (w, h)[axis])
                point = box_center.copy()
                point[axis] = position
                op = around(matrix, point)
                score = likeness(op)
                if best is None or score > best.score:
                    best = Symmetry(
                        "reflection", score, (float(position),), op, axis=axis
                    )
        if best and best.score >= 0.66:
            candidates.append(best)

    turns = (1, 2) if 0.83 <= w / h <= 1.20 else (2,)
    for quarter_turns in turns:
        matrix = QUARTER if quarter_turns == 1 else -IDENTITY
        inverse = 0.5 * (IDENTITY + QUARTER) if quarter_turns == 1 else 0.5 * IDENTITY
        pool = {tuple(np.round(box_center, 4))}
        for a in centers:
            for b in centers:
                if np.sum((a - b) ** 2) < 0.07**2:
                    continue
                c = (inverse * (b - (matrix * a).sum(axis=1))).sum(axis=1)
                if np.max(abs(c - box_center)) < 0.075:
                    pool.add(tuple(np.round(c, 4)))
        ranked = sorted(((likeness(around(matrix, p)), p) for p in pool), reverse=True)[
            :3
        ]
        best = None
        for _, point in ranked:
            for u in (-1, 0, 1):
                for v in (-1, 0, 1):
                    center = np.asarray(point) + np.asarray([u / w, v / h])
                    op = around(matrix, center)
                    score = likeness(op)
                    if best is None or score > best.score:
                        best = Symmetry(
                            "rotation",
                            score,
                            tuple(map(float, center)),
                            op,
                            turns=quarter_turns,
                        )
        if best and best.score >= (0.68 if quarter_turns == 1 else 0.73):
            candidates.append(best)
    return candidates


def match_orbit(seed, observed, maps):
    aligned = [operation.sample(observed) for operation in maps]
    scores = [float((values & seed).sum()) / seed.sum() for values in aligned]
    if (
        np.mean(scores) < 0.77
        or sum(score >= 0.66 for score in scores) < len(maps) - 1
        or min(scores) < 0.44
    ):
        return None
    # Distinct geometric copies may touch, but should not share most of their area.
    regions = [operation.inverse().sample(seed) for operation in maps]
    if any(
        (left & right).sum() > 0.32 * seed.sum()
        for i, left in enumerate(regions)
        for right in regions[i + 1 :]
    ):
        return None
    return Orbit(seed, tuple(maps), float(np.mean(scores)), np.any(regions, axis=0))


def longest_chain(mask):
    spine = skeletonize(mask)
    points = [tuple(row) for row in np.argwhere(spine)]
    if len(points) < 8:
        return None
    index = {b: i for i, b in enumerate(points)}
    neighbors = [_neighbors(point, spine) for point in points]
    endpoints = [i for i, items in enumerate(neighbors) if len(items) == 1]
    if not endpoints:
        chain = max(trace_skeleton_chains(spine), key=len, default=())
        return chain if len(chain) >= 0.78 * len(points) else None
    rows, columns, weights = [], [], []
    for i, items in enumerate(neighbors):
        for point in items:
            rows.append(i)
            columns.append(index[point])
            weights.append(np.hypot(*(np.asarray(points[i]) - point)))
    graph = csr_matrix((weights, (rows, columns)), shape=(len(points), len(points)))
    distances, pred = dijkstra(graph, indices=endpoints, return_predecessors=True)
    distances[~np.isfinite(distances)] = -1
    a, b = np.unravel_index(distances.argmax(), distances.shape)
    chain = [points[b]]
    while b != endpoints[a]:
        b = pred[a, b]
        chain.append(points[b])
    return chain if len(chain) >= 0.78 * len(points) else None


def prototype(orbit, foreground):
    votes = np.stack(
        [operation.sample(foreground, order=1) for operation in orbit.maps]
    )
    neighborhood = ndimage.binary_dilation(orbit.seed, iterations=4)
    consensus = (np.median(votes, axis=0) >= 0.5) & neighborhood
    chain = longest_chain(consensus)
    if chain is None:
        chain = longest_chain(orbit.seed)
    if chain is None:
        return None
    vertices = _orthogonal_vertices(tuple(chain), consensus.shape, 1.45)
    if len(vertices) < 2:
        return None
    values = ndimage.distance_transform_edt(consensus)[tuple(np.asarray(chain).T)]
    width = max(1.0, 2 * float(np.median(values))) / max(consensus.shape)
    return vertices, width


def assemble(base_paths, orbits, foreground, symmetry, displacement=None):
    descriptions = [prototype(orbit, foreground) for orbit in orbits]
    if any(item is None for item in descriptions):
        return None
    occupied = ndimage.binary_dilation(
        np.any([o.mask for o in orbits], axis=0), iterations=4
    )
    h, w = occupied.shape
    state = ProgramState({}, {}, {}, "root")

    def add_path(points, width, spacing=None):
        directions, lengths, origin, rotation, reflection = _canonical_path_frame(
            points
        )
        if not lengths or any(length < 1e-8 for length in lengths):
            return None
        index = len(state.prototypes)
        proto_id, instance_id, node_id = f"p{index}", f"i{index}", f"n{index}"
        state.prototypes[proto_id] = PathPrototype(
            proto_id, directions, lengths, width, spacing
        )
        state.instances[instance_id] = PrimitiveInstance(
            instance_id,
            proto_id,
            InstanceTransform(origin.x, origin.y, rotation, reflection),
        )
        state.nodes[node_id] = instance_node(node_id, instance_id)
        return node_id

    def covered(path):
        pixels = np.asarray(
            [(point.y * h - 0.5, point.x * w - 0.5) for point in path.points]
        )
        samples = np.concatenate(
            [
                np.linspace(
                    a, b, max(2, ceil(float(np.sqrt(np.sum((a - b) ** 2)))) + 1)
                )
                for a, b in zip(pixels, pixels[1:])
            ]
        )
        return float(
            np.mean(
                ndimage.map_coordinates(occupied, samples.T, order=0, mode="constant")
            )
        )

    residual = [
        add_path(p.points, p.stroke_width, p.double_line_spacing)
        for p in base_paths
        if covered(p) < 0.73
    ]
    primary = [add_path(points, width) for points, width in descriptions]
    if any(node is None for node in primary):
        return None
    if len(primary) > 1:
        state.nodes["unit"] = compose_node("unit", primary)
        unit = "unit"
    else:
        unit = primary[0]
    if symmetry.kind == "rotation":
        state.nodes["relation"] = rotate_repeat_node(
            "relation",
            unit,
            count=len(orbits[0].maps),
            center=symmetry.anchor,
            step_quarter_turns=symmetry.turns,
        )
        structured = ["relation"]
    else:
        axis = "vertical" if symmetry.axis == 0 else "horizontal"
        initial = state.instances[state.nodes[primary[0]].params["instance_id"]]
        state.instances["mirrored_instance"] = replace(initial, id="mirrored_instance")
        mirror_source = "mirrored_source"
        state.nodes[mirror_source] = instance_node(mirror_source, "mirrored_instance")
        if displacement is None:
            structured = [unit, "relation"]
        else:
            n = len(orbits[0].maps) // 2
            state.nodes["main_lane"] = repeat_node(
                "main_lane", unit, count=n, displacement=displacement
            )
            state.nodes["mirrored_lane"] = repeat_node(
                "mirrored_lane", mirror_source, count=n, displacement=displacement
            )
            mirror_source = "mirrored_lane"
            structured = ["main_lane", "relation"]
        state.nodes["relation"] = reflect_node(
            "relation", mirror_source, axis=axis, value=symmetry.anchor[0]
        )
    state.nodes["root"] = compose_node(
        "root", (*[node for node in residual if node], *structured)
    )
    return state if not validate_program(state) else None


def axis_periods(features, axis, mask):
    ink = np.clip((features.foreground - 0.24) / 0.76, 0, 1)
    spine = features.centerline_mask
    if axis == 1:
        mask, ink, spine = mask.T, ink.T, spine.T
    start, stop = map(int, np.percentile(np.nonzero(mask)[1], (1, 99)))
    return [
        step
        for step, score in candidate_periods(ink, spine, start, stop)
        if score >= 0.57
    ][:2]


def mirrored_tracks(symmetry, components, features, mask):
    axis = 1 - symmetry.axis
    shape = np.asarray(mask.shape[::-1])
    result = []
    for step in axis_periods(features, axis, mask):
        displacement = IDENTITY[axis] * step / shape[axis]
        # A continuous lane can contain several instances in one component.
        # In that case the same transformation test is applied to proposed
        # single-period partitions of the observed lane.
        long_axis = np.indices(mask.shape)[1 - axis]
        foreground = features.foreground if axis == 0 else features.foreground.T
        ink = np.clip((foreground - 0.24) / 0.76, 0, 1)
        first, last = map(int, np.percentile(long_axis[mask], (1, 99)))
        phases = candidate_phases(ink, step, first, last)
        seeds = []
        for component in components:
            extent = long_axis[component]
            if np.ptp(extent) <= 1.35 * step:
                seeds.append(component)
                continue
            for phase in phases:
                for start in range(phase, shape[axis] - step + 1, step):
                    tile = component & (long_axis >= start) & (long_axis < start + step)
                    if tile.sum() >= 0.65 * component.sum() * step / np.ptp(extent):
                        seeds.append(tile)
        for seed in seeds:
            possible = {}
            for index in range(-int(shape[axis] / step), int(shape[axis] / step) + 1):
                move = Map(IDENTITY, displacement * index)
                mirror = symmetry.operation.composed(move)
                scores = [
                    np.mean(operation.sample(mask)[seed])
                    for operation in (move, mirror)
                ]
                if min(scores) >= 0.50 and np.mean(scores) >= 0.66:
                    possible[index] = move, mirror
            if 0 not in possible:
                continue
            left = right = 0
            while left - 1 in possible:
                left -= 1
            while right + 1 in possible:
                right += 1
            if right - left < 2:
                continue
            origin = possible[left][0]
            start_seed = origin.inverse().sample(seed)
            maps = tuple(
                operation.composed(origin.inverse())
                for i in range(left, right + 1)
                for operation in possible[i]
            )
            orbit = match_orbit(start_seed, mask, maps)
            if orbit is not None:
                result.append((orbit, tuple(map(float, displacement))))
    return sorted(
        result, key=lambda x: (int((x[0].mask & mask).sum()), x[0].score), reverse=True
    )


def propose_symmetries(base, features):
    foreground = features.foreground
    mask, components, centers = major_components(foreground)
    if len(components) < 2:
        return [], []
    paths = execute_program(base)
    symmetries = image_symmetries(foreground, mask, centers)
    candidates = []
    for symmetry in symmetries:
        models = []
        if symmetry.kind == "rotation":
            unit_turns = symmetry.turns
            transforms = tuple(
                around(ROTATIONS[(step * unit_turns) % 4], symmetry.anchor)
                for step in range(4 // unit_turns)
            )
            orbits = [
                orbit
                for seed in components
                if (orbit := match_orbit(seed, mask, transforms)) is not None
            ]
            orbits.sort(
                key=lambda orbit: ((orbit.mask & mask).sum(), orbit.score), reverse=True
            )
            for seed_orbit in orbits[:4]:
                cluster = [seed_orbit]
                covered = seed_orbit.mask.copy()
                for orbit in orbits:
                    if (covered & orbit.mask).sum() <= 0.15 * orbit.mask.sum():
                        cluster.append(orbit)
                        covered |= orbit.mask
                models.append((cluster, None))
        else:
            for orbit, displacement in mirrored_tracks(
                symmetry, components, features, mask
            )[:4]:
                models.append(([orbit], displacement))
            orbits = [
                orbit
                for seed in components
                if (
                    orbit := match_orbit(
                        seed, mask, (Map(IDENTITY, np.zeros(2)), symmetry.operation)
                    )
                )
                is not None
            ]
            orbits.sort(key=lambda orbit: (orbit.mask.sum(), orbit.score), reverse=True)
            models.extend(([orbit], None) for orbit in orbits[:2])
        for orbits, displacement in models:
            program = assemble(paths, orbits, foreground, symmetry, displacement)
            if program is not None:
                candidates.append(
                    (
                        program,
                        {
                            "kind": symmetry.kind
                            if displacement is None
                            else "mirrored_repeat",
                            "symmetry": symmetry.score,
                            "anchor": symmetry.anchor,
                            "coverage": float(
                                (
                                    np.any([orbit.mask for orbit in orbits], axis=0)
                                    & mask
                                ).sum()
                                / mask.sum()
                            ),
                        },
                    )
                )
    candidates.sort(
        key=lambda item: (item[1]["coverage"], item[1]["symmetry"]), reverse=True
    )
    return candidates[:10], [
        {
            "kind": s.kind,
            "score": s.score,
            "anchor": s.anchor,
            "axis": s.axis,
            "turns": s.turns,
        }
        for s in symmetries
    ]
