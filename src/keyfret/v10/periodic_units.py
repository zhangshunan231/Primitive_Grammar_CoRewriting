from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from keyfret.experiments.metrics import primitive_boundary_points
from keyfret.graph.cover import _canonical_path_frame
from keyfret.graph.primitive_graph import _orthogonal_vertices
from keyfret.program.canonicalize import canonicalize_program
from keyfret.program.executor import execute_program
from keyfret.program.nodes import compose_node, instance_node, reflect_node, repeat_node
from keyfret.program.types import (
    InstanceTransform,
    NodeType,
    PathPrototype,
    Point2,
    PrimitiveInstance,
    ProgramState,
)
from keyfret.program.validation import validate_program
from keyfret.render.rasterizer import render_hard

from .transforms import longest_chain


@dataclass(frozen=True)
class Band:
    vertical: bool
    bounds: tuple[tuple[int, int], ...]
    centers: np.ndarray
    patches: tuple[np.ndarray, ...]
    pitch: float
    cell_size: int
    similarity: float
    alternating_similarity: float

    @property
    def count(self):
        return len(self.bounds) // self.cell_size


def dice(a, b):
    return (
        2 * np.count_nonzero(a & b) / max(np.count_nonzero(a) + np.count_nonzero(b), 1)
    )


def symmetry_score(a, b, flip=False):
    target = b[:, ::-1] if flip else b
    return max(dice(a, np.roll(target, shift, axis=1)) for shift in (-1, 0, 1))


def identify_band(foreground):
    mask = foreground >= 0.5
    y, x = np.where(mask)
    if not len(x):
        return None
    x_span, y_span = np.ptp(x) + 1, np.ptp(y) + 1
    if max(x_span, y_span) < 1.6 * min(x_span, y_span):
        return None
    vertical = y_span > x_span
    oriented = mask.T if vertical else mask
    # Discard only tiny components before using empty projection columns as
    # boundaries. Each band unit can contain several independent paths.
    labels, _ = ndimage.label(oriented, structure=np.ones((3, 3)))
    size = np.bincount(labels.ravel())
    keep = size >= max(5, 0.0015 * oriented.sum())
    keep[0] = False
    oriented = keep[labels]
    columns = oriented.any(axis=0)
    boundaries = np.flatnonzero(np.diff(np.r_[False, columns, False]))
    bounds = tuple(zip(boundaries[::2], boundaries[1::2]))
    if not 3 <= len(bounds) <= 16 or min(right - left for left, right in bounds) < 5:
        return None
    centers = np.asarray([(left + right) / 2 for left, right in bounds])
    max_width = max(right - left for left, right in bounds)
    width = max_width + 8
    patches = []
    for left, right in bounds:
        tile = np.zeros((oriented.shape[0], width), dtype=bool)
        offset = (width - (right - left)) // 2
        tile[:, offset : offset + right - left] = oriented[:, left:right]
        patches.append(tile)
    patches = tuple(patches)
    cell_size = 1
    translations = [
        symmetry_score(a, b) for a, b in zip(patches[:-1], patches[1:], strict=True)
    ]
    similarity = min(translations)
    alternating_similarity = 0.0
    if len(bounds) % 2 == 0:
        pairs = [
            symmetry_score(patches[i], patches[i + 1], flip=True)
            for i in range(0, len(patches), 2)
        ]
        whole_cell = [
            symmetry_score(a, b) for a, b in zip(patches[:-2], patches[2:], strict=True)
        ]
        alternating_similarity = min(pairs)
        reflection_advantage = float(np.mean(pairs) - np.mean(translations[::2]))
        if (
            alternating_similarity >= 0.82
            and min(whole_cell) >= 0.82
            and reflection_advantage >= 0.035
        ):
            cell_size = 2
            similarity = min(whole_cell)
    intervals = centers[cell_size:] - centers[:-cell_size]
    pitch = float(np.mean(intervals))
    similarity_floor = 0.82 if cell_size == 2 else 0.87
    if similarity < similarity_floor or np.max(np.abs(intervals - pitch)) > max(
        2, 0.035 * pitch
    ):
        return None
    return Band(
        vertical,
        bounds,
        centers,
        patches,
        pitch,
        cell_size,
        similarity,
        alternating_similarity,
    )


def geometries_from_program(program, band, shape):
    sx, sy = shape[::-1]
    dimension = sy if band.vertical else sx
    paths = list(execute_program(program))
    for index, (left, right) in enumerate(band.bounds):
        shift = (band.centers[0] - band.centers[index]) / dimension
        mirrored = band.cell_size == 2 and index % 2 == 1
        template = []
        for path in paths:
            coordinate = np.asarray(
                [p.y if band.vertical else p.x for p in path.points]
            )
            if (
                coordinate.min() * dimension < left - 0.75
                or coordinate.max() * dimension > right + 0.75
            ):
                continue
            if mirrored:
                coordinate = (
                    band.centers[0] + band.centers[index]
                ) / dimension - coordinate
            else:
                coordinate += shift
            points = tuple(
                Point2(p.x, q) if band.vertical else Point2(q, p.y)
                for p, q in zip(path.points, coordinate, strict=True)
            )
            template.append((points, path.stroke_width, path.double_line_spacing))
        if template:
            yield template


def geometries_from_mask(foreground, band):
    oriented = foreground.T if band.vertical else foreground
    first = band.centers[0]
    length = max(foreground.shape)
    # Trace the best supported consensus and then each complete observed seed.
    votes = np.stack(
        [
            np.flip(x, axis=1) if band.cell_size == 2 and index % 2 else x
            for index, x in enumerate(band.patches)
        ]
    )
    patches = [np.mean(votes, axis=0) >= 0.5, *votes]
    for patch in patches:
        labels, _ = ndimage.label(patch, structure=np.ones((3, 3)))
        template = []
        for index, region in enumerate(ndimage.find_objects(labels), 1):
            part = labels == index
            if region is None or part.sum() < max(7, 0.04 * patch.sum()):
                continue
            chain = longest_chain(part)
            if chain is None:
                continue
            vertices = _orthogonal_vertices(tuple(chain), part.shape, 1.3)
            if len(vertices) < 2:
                continue
            # The aligned patches carry cross-band coordinates unchanged.
            mapped = []
            for item in vertices:
                x = (
                    item.x * part.shape[1] + first - part.shape[1] / 2
                ) / oriented.shape[1]
                y = item.y
                mapped.append(Point2(y, x) if band.vertical else Point2(x, y))
            distance = ndimage.distance_transform_edt(part)
            thickness = float(np.median(distance[tuple(np.asarray(chain).T)]))
            template.append(
                (tuple(mapped), max(1.0, 2 * thickness - 0.5) / length, None)
            )
        if template:
            yield template


def build_program(template, band, shape):
    dimension = shape[0] if band.vertical else shape[1]
    state = ProgramState({}, {}, {}, "root")
    children = []
    for i, (points, width, spacing) in enumerate(template):
        directions, lengths, origin, rotation, reflection = _canonical_path_frame(
            points
        )
        if not lengths or min(lengths) <= 1e-8:
            return None
        prototype_id, instance_id, node_id = f"p{i}", f"i{i}", f"n{i}"
        state.prototypes[prototype_id] = PathPrototype(
            prototype_id, directions, lengths, width, spacing
        )
        state.instances[instance_id] = PrimitiveInstance(
            instance_id,
            prototype_id,
            InstanceTransform(origin.x, origin.y, rotation, reflection),
        )
        state.nodes[node_id] = instance_node(node_id, instance_id)
        children.append(node_id)
    state.nodes["source"] = compose_node("source", children)
    unit = "source"
    if band.cell_size == 2:
        # A visible source and its reflected copy form the repeating cell. Copy
        # the source tree nodes so the program remains a tree.
        for i, node_id in enumerate(children):
            state.nodes[f"mirror_n{i}"] = replace(
                state.nodes[node_id], id=f"mirror_n{i}"
            )
        state.nodes["mirror_source"] = compose_node(
            "mirror_source", [f"mirror_n{i}" for i in range(len(children))]
        )
        axis = "horizontal" if band.vertical else "vertical"
        value = float(np.mean(band.centers[:2]) / dimension)
        state.nodes["mirror"] = reflect_node(
            "mirror", "mirror_source", axis=axis, value=value
        )
        state.nodes["pair"] = compose_node("pair", ("source", "mirror"))
        unit = "pair"
    step = band.pitch / dimension
    displacement = (0.0, step) if band.vertical else (step, 0.0)
    state.nodes["root"] = repeat_node(
        "root", unit, count=band.count, displacement=displacement
    )
    if validate_program(state):
        return None
    return canonicalize_program(state)


def repeat_sizes(state, band, shape):
    result = []
    for node in state.nodes.values():
        if node.node_type is not NodeType.REPEAT:
            continue
        x, y = node.params["displacement"]
        principal, cross = (y, x) if band.vertical else (x, y)
        dimension = shape[0] if band.vertical else shape[1]
        if abs(principal) > 2 * abs(cross):
            result.append((node.params["count"], abs(principal) * dimension))
    return result


def observed_fit(state, observed):
    image = render_hard(
        state, width=observed.shape[1], height=observed.shape[0], supersampling=2
    )
    return dice(np.asarray(image) < 128, observed)


def visible_program_endpoints(state, features):
    scale = np.asarray(features.foreground.shape[::-1])
    observed = (
        np.asarray([(point.x, point.y) for point in features.endpoints]).reshape(-1, 2)
        * scale
    )
    predicted = primitive_boundary_points(state) * scale
    if not observed.size:
        return np.empty((0, 2), dtype=float)
    return predicted[cKDTree(observed).query(predicted)[0] <= 3]


def better_band_program(current, base_loader, features):
    band = identify_band(features.foreground)
    if band is None:
        return current, None
    shape = features.foreground.shape
    observed = features.foreground >= 0.5
    current_fit = observed_fit(current, observed)
    repeats = repeat_sizes(current, band, shape)
    has_reflect = any(
        node.node_type is NodeType.REFLECT for node in current.nodes.values()
    )
    matches = lambda step: abs(step - band.pitch) <= max(2, 0.04 * band.pitch)
    if any(count == band.count and matches(step) for count, step in repeats) and (
        band.cell_size == 1 or has_reflect
    ):
        return current, None
    halve = any(
        count == 2 * band.count and matches(2 * step) for count, step in repeats
    )
    if halve:
        base = base_loader()
        if any(
            count == band.count and matches(step)
            for count, step in repeat_sizes(base, band, shape)
        ):
            base_fit = observed_fit(base, observed)
            if base_fit >= max(0.82, current_fit - 0.065):
                return base, {
                    "rule": "retain_image_supported_full_period",
                    "fit_before": current_fit,
                    "fit_after": base_fit,
                }
    if band.cell_size == 1 and has_reflect:
        return current, None
    fit_floor = max(0.78, current_fit - (0.08 if band.cell_size == 2 else 0.045))
    anchors = visible_program_endpoints(current, features)
    thin_pair = (
        band.cell_size == 2
        and len(anchors) >= 4
        and observed.sum() / max(np.count_nonzero(features.centerline_mask), 1) <= 2.2
    )
    if thin_pair:
        # A subpixel shift can change exact pixel overlap substantially for
        # a one-pixel stroke. Require improved overlap and retained end points.
        fit_floor = current_fit + 0.02
    best = None
    for template in (
        *geometries_from_program(current, band, shape),
        *geometries_from_mask(features.foreground, band),
    ):
        candidate = build_program(template, band, shape)
        if candidate is None:
            continue
        distance = cKDTree(
            primitive_boundary_points(candidate) * np.asarray(shape[::-1])
        ).query(anchors)[0]
        if thin_pair and np.mean(distance <= 3) < 0.85:
            continue
        endpoint_cost = 0.0
        if band.cell_size == 1 and len(anchors) >= 4:
            if np.mean(distance <= 3) < 0.75:
                continue
            endpoint_cost = 0.05 * float(np.minimum(distance / 4, 1).mean())
        for factor in (0.82, 1.0, 1.18):
            variant = replace(
                candidate,
                prototypes={
                    key: replace(proto, stroke_width=proto.stroke_width * factor)
                    for key, proto in candidate.prototypes.items()
                },
            )
            fit = observed_fit(variant, observed)
            rank = fit - endpoint_cost
            if fit >= fit_floor and (best is None or rank > best[0]):
                best = (rank, fit, variant)
    if best is None:
        return current, None
    _, fit, candidate = best
    return canonicalize_program(candidate), {
        "rule": "repeat_a_reflected_pair"
        if band.cell_size == 2
        else "repeat_matching_image_units",
        "count": band.count,
        "pitch_px": band.pitch,
        "raster_similarity_across_units": band.similarity,
        "fit_before": current_fit,
        "fit_after": fit,
    }
