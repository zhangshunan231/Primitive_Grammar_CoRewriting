"""Fit extra observed path families into a single multi-path repeat cell."""

from __future__ import annotations

from dataclasses import replace
from statistics import median

from keyfret.graph.cover import (
    InitialCover,
    _canonical_path_frame,
    _has_only_right_angle_turns,
    build_initial_program,
)
from keyfret.graph.period_cell import _anchor, _congruent_paths
from keyfret.graph.primitive_graph import PrimitiveCandidate, PrimitiveGraph
from keyfret.program.nodes import compose_node, instance_node, repeat_node
from keyfret.program.types import (
    InstanceTransform,
    PathPrototype,
    Point2,
    PrimitiveInstance,
    ProgramState,
)
from keyfret.program.validation import validate_program


def _auxiliary_tracks(
    graph: PrimitiveGraph,
    cover: InitialCover,
    core: tuple[PrimitiveCandidate, ...],
    axis: int,
    step: float,
) -> list[tuple[PrimitiveCandidate, ...]]:
    core_ids = {path.id for path in core}
    available_atoms = {
        atom
        for candidate_id in cover.candidate_ids
        if candidate_id not in core_ids
        for atom in graph.candidates[candidate_id].atom_ids
    }
    candidates = [
        path
        for path in graph.candidates.values()
        if available_atoms.issuperset(path.atom_ids)
        and path.support_pixels
        and _has_only_right_angle_turns(path)
    ]
    pixel = 1.0 / max(graph.image_shape)
    anchors = {path.id: _anchor(path) for path in candidates}
    atoms = {path.id: set(path.atom_ids) for path in candidates}
    possible = []
    for seed in candidates:
        anchor = anchors[seed.id]
        track = [seed]
        used = atoms[seed.id].copy()
        for index in range(1, len(core)):
            expected = anchor[axis] + index * step
            match = min(
                (
                    path
                    for path in candidates
                    if not used.intersection(atoms[path.id])
                    and abs(anchors[path.id][axis] - expected) <= 3 * pixel
                    and abs(anchors[path.id][1 - axis] - anchor[1 - axis]) <= 2 * pixel
                    and _congruent_paths(seed, path, pixel)
                ),
                key=lambda path: (abs(anchors[path.id][axis] - expected), path.id),
                default=None,
            )
            if match is None:
                break
            track.append(match)
            used.update(atoms[match.id])
        if len(track) == len(core):
            possible.append((tuple(track), used))

    covered = set().union(*(path.support_pixels for path in core))
    selected = []
    while possible:
        track, used = max(
            possible,
            key=lambda item: (
                len((frozenset().union(*(p.support_pixels for p in item[0])) & graph.foreground_pixels) - covered),
                len(item[1]),
            ),
        )
        possible.remove((track, used))
        if not all(graph.foreground_pixels.intersection(path.support_pixels - covered) for path in track):
            continue
        selected.append(track)
        possible = [(paths, pool) for paths, pool in possible if not used.intersection(pool)]
        covered.update(*(path.support_pixels for path in track))
    return selected


def _fit_track(
    track: tuple[PrimitiveCandidate, ...], displacement: tuple[float, float]
) -> tuple[Point2, ...]:
    template = track[0].points
    aligned = [template]
    for index, path in enumerate(track[1:], 1):
        dx, dy = (index * value for value in displacement)
        points = tuple(Point2(point.x - dx, point.y - dy) for point in path.points)
        aligned.append(
            min(
                (points, points[::-1]),
                key=lambda option: sum(
                    (a.x - b.x) ** 2 + (a.y - b.y) ** 2
                    for a, b in zip(template, option, strict=True)
                ),
            )
        )
    return tuple(
        Point2(float(median(point.x for point in observations)), float(median(point.y for point in observations)))
        for observations in zip(*aligned, strict=True)
    )


def build_period_bundle(
    graph: PrimitiveGraph, cover: InitialCover, *, allow_core_only: bool = False, include_auxiliary: bool = True
) -> ProgramState | None:
    """Return one observed bundle seed, retaining the nonperiodic leftovers."""
    period = cover.basic_period
    if period is None:
        return None
    core = tuple(graph.candidates[candidate_id] for candidate_id in period.candidate_ids)
    axis = 0 if period.axis == "x" else 1
    positions = [_anchor(path)[axis] for path in core]
    slopes = [
        (b - a) / (j - i)
        for i, a in enumerate(positions)
        for j, b in enumerate(positions)
        if j > i
    ]
    step = float(median(slopes))
    displacement = (step, 0.0) if axis == 0 else (0.0, step)
    auxiliary = _auxiliary_tracks(graph, cover, core, axis, step) if include_auxiliary else []
    if not auxiliary and not allow_core_only:
        return None

    tracks = [core, *auxiliary]
    consumed = {atom for track in tracks for path in track for atom in path.atom_ids}
    remaining = []
    for candidate_id in cover.candidate_ids:
        atoms = graph.candidates[candidate_id].atom_ids
        unused = tuple(atom for atom in atoms if atom not in consumed)
        if unused == atoms:
            remaining.append(candidate_id)
        else:
            remaining.extend(unused)
    if remaining:
        state = build_initial_program(graph, replace(cover, candidate_ids=tuple(dict.fromkeys(remaining))))
        independent = state.nodes[state.root_id].children
    else:
        state = ProgramState({}, {}, {}, "root")
        independent = ()

    children = []
    for index, track in enumerate(tracks):
        directions, lengths, origin, turns, reflection = _canonical_path_frame(_fit_track(track, displacement))
        if any(length <= 1e-8 for length in lengths):
            return None
        if any(left.value % 2 == right.value % 2 for left, right in zip(directions, directions[1:])):
            return None
        prototype_id = f"period_proto_{index}"
        instance_id = f"period_inst_{index}"
        node_id = f"period_path_{index}"
        spacing = track[0].double_line_spacing
        state.prototypes[prototype_id] = PathPrototype(
            prototype_id, directions, lengths, float(median(path.stroke_width for path in track)), spacing
        )
        state.instances[instance_id] = PrimitiveInstance(
            instance_id,
            prototype_id,
            InstanceTransform(origin.x, origin.y, turns, reflection),
            tuple(dict.fromkeys(atom for path in track for atom in path.atom_ids)),
        )
        state.nodes[node_id] = instance_node(node_id, instance_id)
        children.append(node_id)
    child = children[0]
    if len(children) > 1:
        child = "period_cell"
        state.nodes[child] = compose_node(child, children)
    state.nodes["period_repeat"] = repeat_node(
        "period_repeat", child, count=len(core), displacement=displacement
    )
    state.nodes[state.root_id] = compose_node(state.root_id, (*independent, "period_repeat"))
    state.active_cover_ids.update(path.id for track in tracks for path in track)
    validate_program(state, raise_on_error=True)
    return state
