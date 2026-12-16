from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from keyfret.program.canonicalize import canonicalize_program
from keyfret.program.executor import execute_program
from keyfret.program.types import NodeType, ProgramNode
from keyfret.render.rasterizer import render_hard
from keyfret.rewrite.repeat_extension import (
    ExtendRepeatOperator,
    _sample_path,
    generate_repeat_extension_proposals,
)
from keyfret.rewrite.utils import replace_sibling_set_with_node, unique_id

COMPOSITIONS = {NodeType.COMPOSE, NodeType.GROUP}
PIXELS = 256
TERMINAL_RADIUS = 3.0


def raster_error_increase(before, after, foreground):
    height, width = foreground.shape
    renders = [
        np.asarray(render_hard(program, width=width, height=height, supersampling=2))
        < 128
        for program in (before, after)
    ]
    difference = renders[1].astype(np.int8) - renders[0].astype(np.int8)
    return float(
        (difference * (1 - 2 * foreground)).sum() / max(float(foreground.sum()), 1)
    )


def finish(state, category, targets):
    state.energy = None
    state.loss_terms = {}
    state.parent_state_id = state.structural_signature
    state.rewrite_record = {"rewrite_type": category, "target_ids": list(targets)}
    state = canonicalize_program(state)
    state.active_cover_ids.intersection_update(state.instances)
    return state


def terminal_endpoints_agree(expected, observed, radius):
    endpoints = expected[[0, -1]]
    for alignment in (observed[[0, -1]], observed[[-1, 0]]):
        if np.max(np.linalg.norm(endpoints - alignment, axis=1)) <= radius:
            return True
    return False


def direct_extensions(state):
    operation = ExtendRepeatOperator()
    proposals = generate_repeat_extension_proposals(
        state, position_tolerance=2 / PIXELS
    )
    for proposal in proposals:
        repeat = state.nodes[proposal.target_ids[0]]
        (seed,) = execute_program(state, root_id=repeat.children[0])
        points = _sample_path(seed) * PIXELS
        step = np.asarray(repeat.params["displacement"]) * PIXELS
        supported = True
        for node_id, slot in zip(
            proposal.target_ids[1:], proposal.metadata["terminal_indices"], strict=True
        ):
            leaf = state.nodes[node_id]
            instance = state.instances[str(leaf.params["instance_id"])]
            (leaf_path,) = execute_program(state, root_id=node_id)
            if instance.boundary_truncated or not terminal_endpoints_agree(
                points + slot * step, _sample_path(leaf_path) * PIXELS, 2.0
            ):
                supported = False
                break
        if supported and operation.check_preconditions(state, proposal):
            yield (
                len(proposal.target_ids) - 1,
                proposal.metadata["fit_error"] * PIXELS,
                finish(
                    operation.apply(state, proposal),
                    "extend_observed_repeat",
                    proposal.target_ids,
                ),
            )


def fragment_groups(state, parent, repeat):
    groups = {}
    for sibling in parent.children:
        if sibling == repeat.id:
            continue
        node = state.nodes[sibling]
        if node.node_type is not NodeType.INSTANCE and not (
            node.node_type is NodeType.CONNECT
            and all(
                state.nodes[child].node_type is NodeType.INSTANCE
                for child in node.children
            )
        ):
            continue
        paths = execute_program(state, root_id=sibling)
        instances = [state.instances[path.source_instance_id] for path in paths]
        if not any(instance.boundary_truncated for instance in instances):
            groups[sibling] = (
                paths,
                np.concatenate([_sample_path(path) for path in paths]) * PIXELS,
            )
    return groups


def fragmented_extensions(state, foreground):
    for parent in state.nodes.values():
        if parent.node_type not in COMPOSITIONS:
            continue
        for repeat_id in parent.children:
            repeat = state.nodes[repeat_id]
            if repeat.node_type is not NodeType.REPEAT:
                continue
            (child,) = repeat.children
            seed_node = state.nodes[child]
            if seed_node.node_type is not NodeType.INSTANCE:
                continue
            instance = state.instances[str(seed_node.params["instance_id"])]
            if (
                instance.boundary_truncated
                or instance.visible_segment_range is not None
            ):
                continue
            (seed,) = execute_program(state, root_id=child)
            points = _sample_path(seed) * PIXELS
            step = np.asarray(repeat.params["displacement"]) * PIXELS
            groups = fragment_groups(state, parent, repeat)
            for slot in (-1, repeat.params["count"]):
                expected = points + slot * step
                tree = cKDTree(expected)
                compatible = [
                    (node_id, shapes, samples)
                    for node_id, (shapes, samples) in groups.items()
                    if all(
                        abs(path.stroke_width - seed.stroke_width)
                        <= 0.35 * seed.stroke_width
                        and path.double_line_spacing == seed.double_line_spacing
                        for path in shapes
                    )
                    and np.mean(tree.query(samples)[0] <= TERMINAL_RADIUS) >= 0.8
                ]
                if sum(len(shapes) for _, shapes, _ in compatible) < 2:
                    continue
                union = np.concatenate([samples for _, _, samples in compatible])
                distance = cKDTree(union).query(expected)[0]
                if (
                    np.mean(distance <= TERMINAL_RADIUS) < 0.85
                    or max(distance[0], distance[-1]) > 4.5
                ):
                    continue
                height, width = foreground.shape
                coords_x, coords_y = (expected / PIXELS * [width, height] - 0.5).T
                foreground_support = ndimage.map_coordinates(
                    foreground, [coords_y, coords_x], order=1
                )
                if np.mean(foreground_support >= 0.5) < 0.9:
                    continue
                target_ids = (repeat.id, *(node_id for node_id, _, _ in compatible))
                result = deepcopy(state)
                transform = instance.transform
                if slot == -1:
                    transform = replace(
                        transform,
                        tx=transform.tx - step[0] / PIXELS,
                        ty=transform.ty - step[1] / PIXELS,
                    )
                new_instance_id = unique_id(result.instances, "inst_repeated_terminal")
                affected_instances = [
                    state.instances[path.source_instance_id]
                    for _, paths, _ in compatible
                    for path in paths
                ]
                support = tuple(
                    dict.fromkeys(
                        source
                        for part in [instance, *affected_instances]
                        for source in part.source_support_ids
                    )
                )
                result.instances[new_instance_id] = replace(
                    instance,
                    id=new_instance_id,
                    transform=transform,
                    source_support_ids=support,
                )
                result.nodes[child] = replace(
                    seed_node, params={"instance_id": new_instance_id}
                )
                parameters = dict(
                    repeat.params,
                    count=repeat.params["count"] + 1,
                    origin=[
                        transform.tx + transform.residual_dx,
                        transform.ty + transform.residual_dy,
                    ],
                )
                replacement = ProgramNode(
                    unique_id(result.nodes, "node_repeated_terminal"),
                    NodeType.REPEAT,
                    (child,),
                    parameters,
                )
                replace_sibling_set_with_node(result, target_ids, replacement)
                yield (
                    1,
                    float(distance.mean()),
                    finish(result, "extend_repeat_over_fragments", target_ids),
                )


def separate_straight_lane(state):
    """Keep distinct periodic paths in separate operators when their shape and support differ."""
    for repeat in state.nodes.values():
        if repeat.node_type is not NodeType.REPEAT or repeat.params["count"] < 3:
            continue
        cell = state.nodes[repeat.children[0]]
        if cell.node_type not in COMPOSITIONS or len(cell.children) != 2:
            continue
        if any(
            state.nodes[child].node_type is not NodeType.INSTANCE
            for child in cell.children
        ):
            continue
        paths = [execute_program(state, root_id=child)[0] for child in cell.children]
        motif, line = sorted(paths, key=lambda path: len(path.points), reverse=True)
        if len(motif.points) < 6 or len(line.points) != 2:
            continue
        motif_points, line_points = [
            _sample_path(path) * PIXELS for path in (motif, line)
        ]
        motif_length = np.linalg.norm(np.diff(motif_points, axis=0), axis=1).sum()
        line_length = np.linalg.norm(line_points[0] - line_points[-1])
        if motif_length < 3 * line_length:
            continue
        vector = line_points[-1] - line_points[0]
        step = np.asarray(repeat.params["displacement"]) * PIXELS
        cross = vector[0] * step[1] - vector[1] * step[0]
        if abs(cross) > 0.05 * np.linalg.norm(vector) * np.linalg.norm(step):
            continue
        distance = cKDTree(motif_points).query(line_points)[0]
        if (
            float(distance.min()) < 2
            or float(distance[[0, -1]].min())
            < 0.9 * min(motif.stroke_width, line.stroke_width) * PIXELS
        ):
            continue
        result = deepcopy(state)
        motif_id, line_id = [
            unique_id(result.nodes, f"{repeat.id}_{kind}") for kind in ("motif", "line")
        ]
        for node_id, path in zip((motif_id, line_id), (motif, line), strict=True):
            result.nodes[node_id] = ProgramNode(
                node_id, NodeType.REPEAT, (path.source_leaf_id,), dict(repeat.params)
            )
        result.nodes[repeat.id] = ProgramNode(
            repeat.id, NodeType.COMPOSE, (motif_id, line_id)
        )
        yield finish(result, "separate_straight_repeat_lane", (repeat.id, cell.id))


def refine(state, foreground):
    program = state
    changes = []
    while True:
        candidates = [
            *direct_extensions(program),
            *fragmented_extensions(program, foreground),
        ]
        eligible = [
            (count, raster_error_increase(state, item, foreground), error, item)
            for count, error, item in candidates
        ]
        eligible = [item for item in eligible if item[1] <= 0.005]
        if not eligible:
            break
        _, error_increase, _, program = min(
            eligible, key=lambda item: (-item[0], item[1], item[2])
        )
        changes.append(
            dict(program.rewrite_record, raster_error_increase=error_increase)
        )
    for candidate in separate_straight_lane(program):
        error_increase = raster_error_increase(program, candidate, foreground)
        if abs(error_increase) < 1e-10:
            program = candidate
            changes.append(
                dict(program.rewrite_record, raster_error_increase=error_increase)
            )
            break
    return program, changes
