from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from keyfret.graph import period_bundle
from keyfret.graph.cover import build_period_cover
from keyfret.graph.period_cell import BasicPeriod
from keyfret.graph.primitive_graph import CandidateKind, _make_candidate
from keyfret.program.executor import execute_program
from keyfret.program.types import NodeType, Point2


def witnesses(event):
    """Return original row/column coordinates for target and intact donors."""
    shifts = {0: (0, 0)}
    for vote in event["votes"]:
        if vote["connected"]:
            shift = vote["shift_yx"]
            # The vertical closing branch recorded votes in its transposed view.
            shifts[vote["cell"]] = tuple(
                shift[::-1] if event["direction"] == "vertical" else shift
            )
    return shifts


def pixel_points(points, shape):
    h, w = shape
    return np.asarray([(point.y * h - 0.5, point.x * w - 0.5) for point in points])


def normalized_points(pixels, shape):
    h, w = shape
    return tuple(Point2((x + 0.5) / w, (y + 0.5) / h) for y, x in pixels)


def samples(points):
    return np.concatenate(
        [
            np.linspace(start, end, max(2, 1 + int(np.ceil(np.max(abs(end - start))))))
            for start, end in zip(points, points[1:])
        ],
        axis=0,
    )


def crosses(points, event, shift=(0, 0)):
    bounds = np.asarray(event["bbox_yx"], dtype=float).reshape(2, 2)
    if event["direction"] == "vertical":
        bounds = bounds[::-1]
        points = points[:, ::-1]
        shift = shift[::-1]
    (top, bottom), (left, right) = bounds + np.asarray(shift)[:, None]
    for a, b in zip(points, points[1:]):
        if abs(a[0] - b[0]) > 0.5 or not top - 1.5 <= (a[0] + b[0]) / 2 <= bottom + 0.5:
            continue
        if min(a[1], b[1]) <= left - 0.75 and max(a[1], b[1]) >= right - 0.25:
            return True
    return False


def repeat_claims_witnesses(program, event, period, shape):
    axis = 0 if period["axis"] == "y" else 1
    h, w = shape
    shifts = witnesses(event)
    paths = [
        (path, pixel_points(path.points, shape)) for path in execute_program(program)
    ]
    for node in program.nodes.values():
        if node.node_type is not NodeType.REPEAT:
            continue
        dx, dy = node.params["displacement"]
        displacement = (dy * h, dx * w)
        if (
            abs(abs(displacement[axis]) - period["pitch"]) > 3
            or abs(displacement[1 - axis]) > 2
        ):
            continue
        owned = [
            (path, points)
            for path, points in paths
            if node.id in path.operator_ancestors
        ]
        for leaf in {path.source_leaf_id for path, _ in owned}:
            occurrences = [
                points for path, points in owned if path.source_leaf_id == leaf
            ]
            if len(occurrences) < len(shifts):
                continue
            missing = np.asarray(
                [
                    [not crosses(points, event, shift) for points in occurrences]
                    for shift in shifts.values()
                ]
            )
            rows, columns = linear_sum_assignment(missing)
            if not missing[rows, columns].any():
                return True
    return False


def exemplar_paths(graph, features, event, period):
    shape = graph.image_shape
    axis = 0 if period["axis"] == "y" else 1
    pitch = period["pitch"]
    shifts = witnesses(event)
    raw_skeleton_distance = ndimage.distance_transform_edt(~features.centerline_mask)
    atom_rasters = {
        atom_id: samples(pixel_points(graph.candidates[atom_id].points, shape))
        for atom_id in graph.atomic_ids
    }
    hypotheses = []
    seen = set()
    slots, coordinates = zip(*sorted(shifts.items()), strict=True)
    centered = np.asarray(slots, dtype=float) - np.mean(slots)
    step = float(
        np.sum(centered * np.asarray(coordinates)[:, axis]) / np.sum(centered**2)
    )
    if abs(step - pitch) > 2 or slots != tuple(range(slots[0], slots[-1] + 1)):
        return []
    for candidate_id in graph.path_ids:
        candidate = graph.candidates[candidate_id]
        points = pixel_points(candidate.points, shape)
        if len(points) < 4 or np.ptp(points[:, axis]) > 1.25 * pitch:
            continue
        if any(
            left.value % 2 == right.value % 2
            for left, right in zip(candidate.directions, candidate.directions[1:])
        ):
            continue
        for slot, shift in shifts.items():
            if slot == 0 or not crosses(points, event, shift):
                continue
            template = points - np.asarray(shift)
            center = samples(template)
            support = [
                np.mean(
                    ndimage.map_coordinates(
                        raw_skeleton_distance,
                        (center + offset).T,
                        order=1,
                        mode="constant",
                        cval=100.0,
                    )
                    <= 2.5
                )
                for offset in coordinates
            ]
            if min(support) < 0.90:
                continue
            signature = tuple(map(tuple, np.round(template)))
            signature = min(signature, signature[::-1])
            if signature in seen:
                continue
            seen.add(signature)
            length = float(np.linalg.norm(np.diff(template, axis=0), axis=1).sum())
            hypotheses.append(
                (length * float(np.mean(support)), template, candidate.stroke_width)
            )

    result = []
    for quality, template, width in sorted(
        hypotheses, key=lambda row: row[0], reverse=True
    ):
        copies = []
        consumed = set()
        for index, slot in enumerate(slots):
            shift = np.zeros(2)
            shift[axis] = slot * step
            pixels = template + shift
            tree = cKDTree(samples(pixels))
            atoms = tuple(
                atom_id
                for atom_id, raster in atom_rasters.items()
                if atom_id not in consumed
                and np.mean(tree.query(raster)[0] <= 2.25) >= 0.9
            )
            if not atoms:
                break
            consumed.update(atoms)
            copies.append(
                _make_candidate(
                    f"witness_path_{index:02}",
                    CandidateKind.PATH,
                    normalized_points(pixels, shape),
                    atoms,
                    features.foreground,
                    features.edge_map,
                    width * max(shape),
                )
            )
        if len(copies) != len(slots):
            continue
        if any(
            all(a.atom_ids == b.atom_ids for a, b in zip(copies, old, strict=True))
            for _, old, _ in result
        ):
            continue
        result.append((quality, copies, step))
        if len(result) == 4:
            break
    return result


def propose(graph, features, cover_config, events, period):
    programs = []
    for event in events:
        for quality, copies, step in exemplar_paths(graph, features, event, period):
            candidates = dict(graph.candidates, **{path.id: path for path in copies})
            candidate_graph = replace(graph, candidates=candidates)
            axis = 0 if period["axis"] == "y" else 1
            cover = build_period_cover(
                candidate_graph,
                cover_config,
                BasicPeriod(
                    period["axis"],
                    step / graph.image_shape[axis],
                    tuple(path.id for path in copies),
                    0.0,
                ),
            )
            if cover is None:
                continue
            # Keep the witnessed path as the Repeat child. Other visible paths
            # enter the cover independently and can support different operators.
            program = period_bundle.build_period_bundle(
                candidate_graph, cover, allow_core_only=True, include_auxiliary=False
            )
            if program is not None:
                programs.append((program, quality))
    return programs[:4]
