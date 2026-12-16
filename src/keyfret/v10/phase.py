"""Propose a terminal-anchored Repeat on a continuous rectilinear band."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import islice

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.morphology import skeletonize

from keyfret.graph.cover import _canonical_path_frame, build_atomic_reference_program
from keyfret.graph.primitive_graph import _orthogonal_vertices
from keyfret.preprocess.skeleton import trace_skeleton_chains
from keyfret.program.canonicalize import canonicalize_program, count_operators
from keyfret.program.executor import execute_program
from keyfret.program.nodes import instance_node, repeat_node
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
from keyfret.search.objective import ProgramObjective
from keyfret.search.pipeline import (
    observation_target,
    select_raster_equivalent_candidate,
)


def complete_trails(mask):
    """Try both traversals of cycles created by foreground contacts."""
    chains = trace_skeleton_chains(skeletonize(mask))
    if not 1 <= len(chains) <= 12:
        return
    adjacency = defaultdict(list)
    for index, chain in enumerate(chains):
        adjacency[chain[0]].append((index, chain))
        adjacency[chain[-1]].append((index, chain[::-1]))
    terminals = sorted(point for point, edges in adjacency.items() if len(edges) % 2)
    if len(terminals) != 2:
        return

    def visit(path, used):
        if len(used) == len(chains):
            yield path
            return
        for index, chain in adjacency[path[-1]]:
            if index not in used:
                yield from visit(path + chain[1:], used | {index})

    yield from visit((terminals[0],), set())


def raster_mask(program, shape):
    height, width = shape
    return (
        np.asarray(render_hard(program, width=width, height=height, supersampling=2))
        < 128
    )


def dice(left, right):
    return 2 * np.count_nonzero(left & right) / max(1, int(left.sum() + right.sum()))


def terminal_support(observed, predicted, program):
    displacement = program.nodes[program.root_id].params["displacement"]
    if abs(displacement[1]) > abs(displacement[0]):
        observed, predicted = observed.T, predicted.T
    visible = np.flatnonzero(observed.any(axis=0))
    proposed = np.flatnonzero(predicted.any(axis=0))
    start = min(visible[0], proposed[0])
    stop = max(visible[-1], proposed[-1])
    (prototype,) = program.prototypes.values()
    width = max(2, round(1.1 * prototype.stroke_width * min(observed.shape)))
    ends = (
        slice(max(0, start - 1), start + width),
        slice(max(0, stop - width + 1), stop + 2),
    )
    return tuple(dice(observed[:, end], predicted[:, end]) for end in ends)


def center_segments(vertices, mask):
    """Center each orthogonal segment on a robust interior ink cross section."""
    height, width = mask.shape
    points = np.asarray(
        [(point.x * width - 0.5, point.y * height - 0.5) for point in vertices]
    )
    centered = points.copy()
    for index, (start, stop) in enumerate(zip(points[:-1], points[1:], strict=True)):
        axis = int(np.argmax(np.abs(stop - start)))
        other = 1 - axis
        oriented = mask if axis == 0 else mask.T
        center = round(start[other])
        positions = np.unique(
            np.rint(np.linspace(start[axis], stop[axis], 13)[3:-3]).astype(int)
        )
        midpoints = []
        for position in positions:
            line = oriented[:, position]
            if not line[center]:
                continue
            background = np.flatnonzero(~line)
            lo = background[background < center].max(initial=-1) + 1
            hi = background[background > center].min(initial=len(line)) - 1
            midpoint = 0.5 * (lo + hi)
            if abs(midpoint - center) <= 3:
                midpoints.append(midpoint)
        if midpoints:
            centered[index : index + 2, other] = np.median(midpoints)
    return centered


def build_candidate(points, count, displacement, width):
    directions, lengths, origin, rotation, reflection = _canonical_path_frame(
        tuple(points)
    )
    if len(lengths) < 3 or min(lengths) < 1e-7:
        return None
    prototype = PathPrototype("unit", directions, lengths, width)
    instance = PrimitiveInstance(
        "unit", "unit", InstanceTransform(origin.x, origin.y, rotation, reflection)
    )
    nodes = {
        "unit": instance_node("unit", "unit"),
        "repeat": repeat_node("repeat", "unit", count=count, displacement=displacement),
    }
    program = ProgramState({"unit": prototype}, {"unit": instance}, nodes, "repeat")
    return canonicalize_program(program) if not validate_program(program) else None


def refit_shared_path(program, observed):
    """Move one shared line at a time, evaluating its complete repeat."""
    repeat = program.nodes[program.root_id]
    (path,) = execute_program(program, root_id=repeat.children[0])
    displacement = np.asarray(repeat.params["displacement"])
    repeat_axis = int(np.argmax(abs(displacement)))
    size = np.asarray(observed.shape[::-1])
    scale = 2 * size
    width = max(1, round(path.stroke_width * min(scale)))
    points = np.asarray([(p.x, p.y) for p in path.points])
    initial = points.copy()
    direction = np.diff(points, axis=0)
    axes = np.argmax(abs(direction), axis=1)
    segments = np.arange(len(axes))
    signs = np.sign(direction[segments, axes])

    def overlap(vertices):
        canvas = Image.new("L", tuple(scale), color=255)
        draw = ImageDraw.Draw(canvas)
        for slot in range(repeat.params["count"]):
            draw.line(
                [tuple(p) for p in (vertices + slot * displacement) * scale],
                fill=0,
                width=width,
                joint="curve",
            )
        return dice(
            observed,
            np.asarray(canvas.resize(tuple(size), Image.Resampling.LANCZOS)) < 128,
        )

    best = overlap(points)
    for distance_px in (1.0, 0.5):
        for segment, direction_axis in enumerate(axes):
            across = 1 - direction_axis
            if across == repeat_axis and segment in (0, len(axes) - 1):
                continue
            original = points
            for sign in (-1, 1):
                candidate = original.copy()
                candidate[segment : segment + 2, across] += (
                    sign * distance_px / size[across]
                )
                changes = np.diff(candidate, axis=0)
                if np.any(signs * changes[segments, axes] * size[axes] < 0.75):
                    continue
                if np.any(abs(candidate - initial) * size > 1.5 + 1e-7):
                    continue
                fit = overlap(candidate)
                if fit > best + 1e-8:
                    points, best = candidate, fit
    new = build_candidate(
        tuple(Point2(*p) for p in points),
        repeat.params["count"],
        displacement,
        path.stroke_width,
    )
    return new, best


def phase_candidates(base, features):
    repeats = [
        node for node in base.nodes.values() if node.node_type is NodeType.REPEAT
    ]
    if len(repeats) != 1 or count_operators(base) != 1:
        return
    repeat = repeats[0]
    paths = execute_program(base)
    if not any(repeat.id not in path.operator_ancestors for path in paths):
        return
    if any(path.double_line_spacing is not None for path in paths):
        return
    axis = int(np.argmax(np.abs(repeat.params["displacement"])))
    cross_axis = 1 - axis
    displacement = np.asarray(repeat.params["displacement"], dtype=float)
    if abs(displacement[cross_axis]) > 1e-8:
        return
    oriented = features.foreground if axis == 0 else features.foreground.T
    spine = features.centerline_mask if axis == 0 else features.centerline_mask.T
    height, width = oriented.shape
    step = abs(displacement[axis]) * width
    if step < 12 or repeat.params["count"] < 3:
        return
    columns = spine.any(axis=0)
    support = np.flatnonzero(columns)
    if not len(support):
        return
    first, last = support[[0, -1]]
    if first < 5 or last > width - 6 or not columns[first : last + 1].all():
        return
    count = int(round((last - first) / step))
    if abs(last - first - count * step) > 3 or count not in (
        repeat.params["count"],
        repeat.params["count"] + 1,
    ):
        return

    pitch = (last - first) / count
    typical_width = float(np.median([path.stroke_width for path in paths]))
    width_px = typical_width * min(height, width)
    padding = int(np.clip(np.ceil(width_px / 2) + 2, 3, 9))
    cap = min(round(pitch / 4), padding + 3)
    positions = np.r_[
        np.arange(-padding, 0),
        np.linspace(0, pitch, round(pitch) + 1),
        pitch + np.arange(1, padding + 1),
    ]
    coords = np.broadcast_to(np.arange(height)[:, None], (height, len(positions)))
    for shift in (0, -1, 1, -2, 2):
        x = first + shift + np.arange(count)[:, None] * pitch + positions
        tiles = np.stack(
            [
                ndimage.map_coordinates(
                    oriented, [coords, np.broadcast_to(row, coords.shape)], order=1
                )
                for row in x
            ]
        )
        shared = np.median(tiles, axis=0)
        middle = slice(padding + cap, -padding - cap)
        if (
            not shared[:, middle].size
            or min(
                dice(tile[:, middle] >= 0.5, shared[:, middle] >= 0.5) for tile in tiles
            )
            < 0.84
        ):
            continue
        # Interior seams may contain strokes contributed by the next copy. The
        # visible outside seams delimit what can be included in one whole cell.
        shared[:, : padding + cap] = tiles[0, :, : padding + cap]
        shared[:, -padding - cap :] = tiles[-1, :, -padding - cap :]
        mask = shared >= 0.5
        for trail in islice(complete_trails(mask), 12):
            vertices = _orthogonal_vertices(trail, shared.shape, 1.25)
            if len(vertices) < 4:
                continue
            points = center_segments(vertices, mask)
            points[:, 0] = np.interp(points[:, 0], np.arange(len(positions)), positions)
            points[:, 1] = (points[:, 1] + 0.5) / height
            if points[-1, 0] < points[0, 0]:
                points = points[::-1].copy()
            start, stop = points[[0, -1], 0]
            if abs(start) > 4 or abs(stop - pitch) > 4:
                continue
            if abs(points[-1, 1] - points[0, 1]) * height > 4:
                continue
            points[:, 0] = (
                first
                + shift
                + 0.5
                + start
                + (points[:, 0] - start) * pitch / (stop - start)
            ) / width
            delta = (pitch / width, 0) if axis == 0 else (0, pitch / width)
            geometry = tuple(
                Point2(*(row if axis == 0 else row[::-1])) for row in points
            )
            for factor in (0.76, 0.88, 1, 1.12, 1.24):
                candidate = build_candidate(
                    geometry, count, delta, typical_width * factor
                )
                if candidate is not None:
                    yield (
                        candidate,
                        {
                            "count": count,
                            "previous_count": repeat.params["count"],
                            "pitch_px": pitch,
                            "phase_shift_px": shift,
                        },
                    )


def select_phase_program(base, features, graph_factory, recovery, *, tracker=None):
    remaining = tracker.remaining(recovery.final_rerank_resolution) if tracker else None
    if remaining is not None and remaining < 2:
        return base, {"selected": False, "reason": "rerank_budget"}
    observed = features.foreground >= 0.5
    shape = observed.shape
    ranked = []
    baseline_dice = None
    evaluated = set()
    for program, record in phase_candidates(base, features):
        (prototype,) = program.prototypes.values()
        (instance,) = program.instances.values()
        key = (
            prototype.directions,
            prototype.lengths,
            prototype.stroke_width,
            instance.transform,
            record["pitch_px"],
            record["count"],
        )
        if key in evaluated:
            continue
        evaluated.add(key)
        if baseline_dice is None:
            baseline_dice = dice(observed, raster_mask(base, shape))
        overlap = dice(observed, raster_mask(program, shape))
        ranked.append((overlap, program, record))
    if not ranked:
        return base, {"selected": False, "proposed": len(evaluated), "eligible": 0}
    ranked.sort(key=lambda row: -row[0])
    alternatives = []
    for overlap, program, record in ranked[:3]:
        if overlap < 0.75:
            continue
        fitted, fit = refit_shared_path(program, observed)
        if fitted is not None and fit > overlap + 1e-6:
            alternatives.append((fit, fitted, {**record, "refit": True}))
    floor = max(0.82, baseline_dice - 0.025)
    eligible = sorted(
        [item for item in alternatives + ranked if item[0] >= floor],
        key=lambda row: -row[0],
    )
    audit = {
        "selected": False,
        "proposed": len(evaluated),
        "eligible": len(eligible),
        "dice_before": baseline_dice,
        "best_proposal_dice": max(item[0] for item in alternatives + ranked),
    }
    if not eligible:
        return base, audit
    candidates = []
    for fit, program, record in eligible:
        ends = terminal_support(observed, raster_mask(program, shape), program)
        if min(ends) >= 2 / 3:
            candidates.append((fit, program, {**record, "terminal_dice": ends}))
            if len(candidates) == 5:
                break
    audit["terminal_eligible"] = len(candidates)
    if not candidates:
        return base, audit
    if remaining is not None:
        candidates = candidates[: remaining - 1]
    objective = ProgramObjective(
        observation_target(features),
        build_atomic_reference_program(graph_factory()),
        tracker=tracker,
        config=replace(recovery.objective, resolution=recovery.final_rerank_resolution),
    )
    scored = [objective(base), *(objective(program) for _, program, _ in candidates)]
    selected, _ = select_raster_equivalent_candidate(scored, recovery)
    if selected:
        overlap, _, metadata = candidates[selected - 1]
        audit.update(metadata, selected=True, dice_after=overlap)
    return scored[selected] if selected else base, audit
