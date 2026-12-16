"""Construction of overcomplete atomic-segment and path candidates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from collections import defaultdict
from itertools import combinations
from math import ceil, hypot

import numpy as np
from scipy import ndimage
from skimage.measure import approximate_polygon
from skimage.draw import line as draw_line

from keyfret.graph.relations import RelationEdge, RelationType, infer_relations
from keyfret.preprocess.pipeline import ObservationFeatures
from keyfret.program.types import AxisDirection, Point2


class CandidateKind(Enum):
    ATOMIC_SEGMENT = "atomic_segment"
    PATH = "path"


@dataclass(frozen=True)
class PrimitiveCandidate:
    id: str
    kind: CandidateKind
    points: tuple[Point2, ...]
    directions: tuple[AxisDirection, ...]
    lengths: tuple[float, ...]
    stroke_width: float
    double_line_spacing: float | None
    support_pixels: frozenset[int]
    foreground_support: float
    edge_consistency: float
    confidence: float
    atom_ids: tuple[str, ...]
    breakpoint_indices: tuple[int, ...]
    overlaps: tuple[str, ...] = ()
    # A conservative observation annotation.  This does not imply shape
    # completion; it only records that the visible path ends at the crop
    # boundary and may therefore be a truncated occurrence.
    boundary_truncated: bool = False
    boundary_sides: tuple[str, ...] = ()
    boundary_touching: bool = False


@dataclass(frozen=True)
class PrimitiveGraphConfig:
    min_segment_length: float = 0.01
    endpoint_tolerance: float = 0.015
    width_relative_tolerance: float = 0.35
    relation_score_threshold: float = 0.35
    max_path_atoms: int = 8
    simplify_tolerance_px: float = 1.5
    max_periodic_path_atoms: int = 14
    max_periodic_path_candidates: int = 192
    max_periodic_trails: int = 20000
    max_periodic_trails_per_signature: int = 128
    max_periodic_family_combinations: int = 50000
    periodic_max_atomic_segments: int = 64
    periodic_min_atoms: int = 4
    periodic_min_occurrences: int = 3


@dataclass(frozen=True)
class PrimitiveGraph:
    image_shape: tuple[int, int]
    candidates: dict[str, PrimitiveCandidate]
    atomic_ids: tuple[str, ...]
    path_ids: tuple[str, ...]
    relations: tuple[RelationEdge, ...]
    foreground_pixels: frozenset[int]
    periodic_groups: tuple[tuple[str, ...], ...] = ()

    def relation_edges(
        self, candidate_id: str, relation_type: RelationType | None = None
    ) -> tuple[RelationEdge, ...]:
        return tuple(
            edge
            for edge in self.relations
            if candidate_id in (edge.source_id, edge.target_id)
            and (relation_type is None or edge.relation_type is relation_type)
        )


def _direction(left: Point2, right: Point2) -> AxisDirection:
    dx, dy = right.x - left.x, right.y - left.y
    if abs(dx) >= abs(dy):
        return AxisDirection.RIGHT if dx >= 0 else AxisDirection.LEFT
    return AxisDirection.DOWN if dy >= 0 else AxisDirection.UP


def _orthogonal_vertices(
    chain: tuple[tuple[int, int], ...],
    shape: tuple[int, int],
    tolerance_px: float,
) -> tuple[Point2, ...]:
    coordinates = np.asarray(chain, dtype=np.float64)
    simplified = approximate_polygon(coordinates, tolerance=tolerance_px)
    height, width = shape
    raw = [Point2((column + 0.5) / width, (row + 0.5) / height) for row, column in simplified]
    if len(raw) < 2:
        raw = [
            Point2((chain[0][1] + 0.5) / width, (chain[0][0] + 0.5) / height),
            Point2((chain[-1][1] + 0.5) / width, (chain[-1][0] + 0.5) / height),
        ]
    points = [raw[0]]
    for target in raw[1:]:
        current = points[-1]
        if abs(target.x - current.x) >= abs(target.y - current.y):
            candidate = Point2(target.x, current.y)
        else:
            candidate = Point2(current.x, target.y)
        if hypot(candidate.x - current.x, candidate.y - current.y) > 1e-8:
            direction = _direction(current, candidate)
            if len(points) >= 2 and _direction(points[-2], current) is direction:
                points[-1] = candidate
            else:
                points.append(candidate)
    return tuple(points)


def _raster_support(
    points: tuple[Point2, ...],
    binary_foreground: np.ndarray,
    width_pixels: float,
) -> tuple[frozenset[int], float, np.ndarray]:
    height, width = binary_foreground.shape
    center = np.zeros_like(binary_foreground, dtype=bool)
    for start, end in zip(points, points[1:]):
        row0 = int(np.clip(round(start.y * height - 0.5), 0, height - 1))
        col0 = int(np.clip(round(start.x * width - 0.5), 0, width - 1))
        row1 = int(np.clip(round(end.y * height - 0.5), 0, height - 1))
        col1 = int(np.clip(round(end.x * width - 0.5), 0, width - 1))
        rr, cc = draw_line(row0, col0, row1, col1)
        center[rr, cc] = True
    # Half a pixel of support slack absorbs antialiasing, round caps, and the
    # centerline's discrete placement between pixel centers.
    radius = max(1, int(ceil(width_pixels / 2.0 + 0.5)))
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    footprint = xx * xx + yy * yy <= radius * radius
    raster = ndimage.binary_dilation(center, structure=footprint)
    intersection = raster & binary_foreground
    support = frozenset(int(value) for value in np.flatnonzero(intersection))
    ratio = float(intersection.sum() / max(1, raster.sum()))
    return support, ratio, center


def _make_candidate(
    candidate_id: str,
    kind: CandidateKind,
    points: tuple[Point2, ...],
    atom_ids: tuple[str, ...],
    foreground: np.ndarray,
    edge_map: np.ndarray,
    width_pixels: float,
) -> PrimitiveCandidate:
    directions = tuple(_direction(left, right) for left, right in zip(points, points[1:]))
    lengths = tuple(hypot(right.x - left.x, right.y - left.y) for left, right in zip(points, points[1:]))
    support, foreground_support, center = _raster_support(points, foreground >= 0.5, width_pixels)
    center_values = foreground[center]
    center_support = float(center_values.mean()) if center_values.size else 0.0
    boundary_values = edge_map[ndimage.binary_dilation(center) & ~center]
    edge_consistency = float(boundary_values.mean()) if boundary_values.size else 0.0
    confidence = float(np.clip(0.55 * foreground_support + 0.35 * center_support + 0.1 * edge_consistency, 0, 1))
    height, width = foreground.shape
    foreground_pixels = np.argwhere(foreground >= 0.5)
    if foreground_pixels.size:
        row_min, col_min = foreground_pixels.min(axis=0)
        row_max, col_max = foreground_pixels.max(axis=0)
    else:
        row_min, col_min, row_max, col_max = 0, 0, height - 1, width - 1
    # Use the observed foreground bounding box rather than the canvas border:
    # a cropped ornament normally occupies only a subwindow of the raster.
    # Interior gaps are deliberately not treated as truncation.
    boundary_tolerance = 2.5
    sides: list[str] = []
    for point in (points[0], points[-1]):
        px = point.x * width - 0.5
        py = point.y * height - 0.5
        if abs(px - col_min) <= boundary_tolerance:
            sides.append("left")
        if abs(px - col_max) <= boundary_tolerance:
            sides.append("right")
        if abs(py - row_min) <= boundary_tolerance:
            sides.append("top")
        if abs(py - row_max) <= boundary_tolerance:
            sides.append("bottom")
    boundary_sides = tuple(dict.fromkeys(sides))
    return PrimitiveCandidate(
        id=candidate_id,
        kind=kind,
        points=points,
        directions=directions,
        lengths=lengths,
        stroke_width=max(width_pixels / max(foreground.shape), 1.0 / max(foreground.shape)),
        double_line_spacing=None,
        support_pixels=support,
        foreground_support=foreground_support,
        edge_consistency=edge_consistency,
        confidence=confidence,
        atom_ids=atom_ids,
        breakpoint_indices=tuple(range(1, len(points) - 1)),
        boundary_truncated=False,
        boundary_sides=boundary_sides,
        boundary_touching=bool(boundary_sides),
    )


@dataclass(frozen=True)
class _PathTrail:
    atom_ids: tuple[str, ...]
    points: tuple[Point2, ...]
    directions: tuple[AxisDirection, ...]
    lengths: tuple[float, ...]
    support_pixels: frozenset[int]


def _reverse_direction(direction: AxisDirection) -> AxisDirection:
    return AxisDirection((direction.value + 2) % 4)


def _looks_like_single_branch_splice(
    directions: tuple[AxisDirection, ...],
) -> bool:
    """Identify one-off handedness reversals caused by crossing a junction."""

    turns = [
        (right.value - left.value) % 4
        for left, right in zip(directions, directions[1:])
    ]
    if len(turns) < 5 or any(turn not in (1, 3) for turn in turns):
        return False
    runs: list[list[int]] = []
    for turn in turns:
        if not runs or runs[-1][-1] != turn:
            runs.append([turn])
        else:
            runs[-1].append(turn)
    return len(runs) == 2 and min(len(run) for run in runs) >= 2


def _collapse_collinear_points(
    raw_points: tuple[Point2, ...] | list[Point2],
) -> tuple[Point2, ...]:
    collapsed = [raw_points[0]]
    for target in raw_points[1:]:
        current = collapsed[-1]
        point = (
            Point2(target.x, current.y)
            if abs(target.x - current.x) >= abs(target.y - current.y)
            else Point2(current.x, target.y)
        )
        if hypot(point.x - current.x, point.y - current.y) <= 1e-8:
            continue
        if (
            len(collapsed) >= 2
            and _direction(collapsed[-2], current)
            is _direction(current, point)
        ):
            collapsed[-1] = point
        else:
            collapsed.append(point)
    return tuple(collapsed)


def _straighten_repeated_junction_turns(
    points: tuple[Point2, ...],
) -> tuple[Point2, ...]:
    """Switch a twice-visited four-way junction to its unique straight pairing."""

    result = list(points)
    for first in range(1, len(result) - 2):
        for second in range(first + 2, len(result) - 1):
            if (
                hypot(
                    result[first].x - result[second].x,
                    result[first].y - result[second].y,
                )
                > 1e-8
            ):
                continue
            incoming_first = _direction(
                result[first - 1],
                result[first],
            )
            straight_after_first = _direction(
                result[first],
                result[second - 1],
            )
            incoming_second = _direction(
                result[first + 1],
                result[first],
            )
            straight_after_second = _direction(
                result[second],
                result[second + 1],
            )
            if (
                incoming_first is not straight_after_first
                or incoming_second is not straight_after_second
            ):
                continue
            result = (
                result[: first + 1]
                + list(reversed(result[first + 1 : second]))
                + result[second:]
            )
            return _collapse_collinear_points(result)
    return points


def _canonical_trail(
    states: tuple[tuple[str, int], ...],
    candidates: dict[str, PrimitiveCandidate],
) -> _PathTrail:
    raw_points = (candidates[states[0][0]].points[states[0][1]],) + tuple(
        candidates[atom_id].points[1 - entering_side]
        for atom_id, entering_side in states
    )
    points = _straighten_repeated_junction_turns(
        _collapse_collinear_points(raw_points)
    )
    atom_ids = tuple(atom_id for atom_id, _ in states)
    directions = tuple(_direction(left, right) for left, right in zip(points, points[1:]))
    lengths = tuple(
        hypot(right.x - left.x, right.y - left.y)
        for left, right in zip(points, points[1:])
    )
    reversed_directions = tuple(
        _reverse_direction(direction) for direction in reversed(directions)
    )
    if tuple(direction.value for direction in reversed_directions) < tuple(
        direction.value for direction in directions
    ):
        points = tuple(reversed(points))
        atom_ids = tuple(reversed(atom_ids))
        directions = reversed_directions
        lengths = tuple(reversed(lengths))
    support = frozenset().union(
        *(candidates[atom_id].support_pixels for atom_id in atom_ids)
    )
    return _PathTrail(atom_ids, points, directions, lengths, support)


def _trail_length_error(left: _PathTrail, right: _PathTrail) -> float:
    a = np.asarray(left.lengths, dtype=np.float64)
    b = np.asarray(right.lengths, dtype=np.float64)
    scale = max(float(np.mean(a)), float(np.mean(b)), 1e-8)
    return float(np.mean(np.abs(a - b)) / scale)


def _periodic_cross_chain_trails(
    candidates: dict[str, PrimitiveCandidate],
    atomic_ids: list[str],
    foreground_pixels: frozenset[int],
    config: PrimitiveGraphConfig,
) -> tuple[tuple[_PathTrail, ...], ...]:
    """Find long, regularly translated trails that pass through junctions.

    Skeleton tracing deliberately stops at junctions.  Repeated ornaments can
    nevertheless use a junction as an interior point, and adjacent instances
    can share physical stroke support.  This routine enumerates simple trails
    over the atomic endpoint graph, then keeps only trails participating in a
    regular translation family.  The periodic filter prevents the full
    combinatorial trail set from entering relation inference.
    """

    if (
        config.max_periodic_path_candidates <= 0
        or config.periodic_min_occurrences < 3
        or len(atomic_ids) < config.periodic_min_occurrences
    ):
        return ()
    endpoint_adjacency: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for atom_id in atomic_ids:
        atom = candidates[atom_id]
        for side, point in enumerate(atom.points):
            neighbors: list[tuple[str, int]] = []
            for other_id in atomic_ids:
                if other_id == atom_id:
                    continue
                other = candidates[other_id]
                for other_side, other_point in enumerate(other.points):
                    if (
                        hypot(point.x - other_point.x, point.y - other_point.y)
                        <= config.endpoint_tolerance
                    ):
                        neighbors.append((other_id, other_side))
            endpoint_adjacency[(atom_id, side)] = neighbors

    groups: dict[tuple[int, ...], list[_PathTrail]] = defaultdict(list)
    seen: set[tuple[str, ...]] = set()
    enumerated_trails = 0
    limit_reached = False
    for atom_id in atomic_ids:
        for entering_side in (0, 1):
            stack = [((atom_id, entering_side),)]
            while stack:
                states = stack.pop()
                trail_ids = tuple(item[0] for item in states)
                signature = min(trail_ids, tuple(reversed(trail_ids)))
                if len(states) >= config.periodic_min_atoms and signature not in seen:
                    seen.add(signature)
                    enumerated_trails += 1
                    if enumerated_trails > config.max_periodic_trails:
                        limit_reached = True
                        break
                    # Within-chain windows are already generated exhaustively.
                    chain_ids = {
                        candidate_id.split("_")[1]
                        for candidate_id in trail_ids
                        if candidate_id.startswith("seg_")
                    }
                    if len(chain_ids) > 1:
                        trail = _canonical_trail(states, candidates)
                        if any(
                            left.value % 2 == right.value % 2
                            for left, right in zip(
                                trail.directions,
                                trail.directions[1:],
                            )
                        ):
                            # Same-axis reversals are graph walks through a
                            # junction, not valid orthogonal path turns.
                            continue
                        if _looks_like_single_branch_splice(trail.directions):
                            # A persistent turn in one handedness followed by
                            # one persistent turn in the other is typically a
                            # graph walk that jumped from a motif into a rail
                            # at a high-degree skeleton junction.
                            continue
                        key = tuple(direction.value for direction in trail.directions)
                        groups[key].append(trail)
                if len(states) >= config.max_periodic_path_atoms:
                    continue
                last_id, last_entering = states[-1]
                last_direction = _direction(
                    candidates[last_id].points[last_entering],
                    candidates[last_id].points[1 - last_entering],
                )
                continuations = []
                for next_id, next_entering in endpoint_adjacency[
                    (last_id, 1 - last_entering)
                ]:
                    if next_id not in trail_ids:
                        next_direction = _direction(
                            candidates[next_id].points[next_entering],
                            candidates[next_id].points[1 - next_entering],
                        )
                        if next_direction is _reverse_direction(last_direction):
                            continue
                        continuations.append(
                            (
                                next_direction is last_direction,
                                next_id,
                                next_entering,
                            )
                        )
                # The stack is LIFO, so straight-through continuations are
                # appended last.  At a four-way skeleton junction this
                # exposes the path continuity of a self-crossing motif before
                # turn-at-junction alternatives exhaust the trail budget.
                for _, next_id, next_entering in sorted(continuations):
                    stack.append(states + ((next_id, next_entering),))
            if limit_reached:
                break
        if limit_reached:
            break

    universe_size = max(1, len(foreground_pixels))
    ranked_by_length: dict[int, list[tuple[float, tuple[_PathTrail, ...]]]] = defaultdict(list)
    occurrence_count = config.periodic_min_occurrences
    combination_budget = max(0, config.max_periodic_family_combinations)
    if combination_budget == 0:
        return ()
    eligible_groups: list[tuple[tuple[int, ...], list[_PathTrail]]] = []
    per_signature_limit = max(0, config.max_periodic_trails_per_signature)
    if per_signature_limit == 0:
        return ()
    for signature, raw_trails in sorted(groups.items()):
        trails = sorted(
            raw_trails,
            key=lambda trail: (
                trail.points[0].x,
                trail.points[0].y,
                trail.atom_ids,
            ),
        )
        if len(trails) > per_signature_limit:
            # Retain a deterministic spatially distributed subset instead of
            # taking only the first paths near one end of a repeated band.
            indices = [
                index * (len(trails) - 1) // (per_signature_limit - 1)
                for index in range(per_signature_limit)
            ] if per_signature_limit > 1 else [0]
            trails = [trails[index] for index in indices]
        if len(trails) >= occurrence_count:
            eligible_groups.append((signature, trails))

    combinations_evaluated = 0
    for group_index, (_, trails) in enumerate(eligible_groups):
        if len(trails) < occurrence_count:
            continue
        remaining_budget = combination_budget - combinations_evaluated
        if remaining_budget <= 0:
            break
        groups_remaining = len(eligible_groups) - group_index
        group_budget = max(1, remaining_budget // max(1, groups_remaining))
        for combination_index, indices in enumerate(
            combinations(range(len(trails)), occurrence_count)
        ):
            if combination_index >= group_budget:
                break
            combinations_evaluated += 1
            family = tuple(trails[index] for index in indices)
            pair_errors = [
                _trail_length_error(left, right)
                for left, right in combinations(family, 2)
            ]
            length_error = max(pair_errors, default=0.0)
            if length_error > config.width_relative_tolerance:
                continue
            positions = np.asarray(
                [(trail.points[0].x, trail.points[0].y) for trail in family],
                dtype=np.float64,
            )
            farthest = max(
                combinations(range(len(family)), 2),
                key=lambda pair: float(np.linalg.norm(positions[pair[1]] - positions[pair[0]])),
            )
            axis = positions[farthest[1]] - positions[farthest[0]]
            axis_length = float(np.linalg.norm(axis))
            if axis_length < 2.0 * config.endpoint_tolerance:
                continue
            order = np.argsort(positions @ axis)
            ordered_positions = positions[order]
            steps = np.diff(ordered_positions, axis=0)
            mean_step = np.mean(steps, axis=0)
            regularity = max(
                (float(np.linalg.norm(step - mean_step)) for step in steps),
                default=0.0,
            )
            if regularity > config.endpoint_tolerance:
                continue
            ordered_family = tuple(family[int(index)] for index in order)
            # A triple establishes the lattice.  Extend it in both directions
            # so boundary instances are not lost merely because combinations
            # enumerate fixed-size subsets.
            origin = ordered_positions[0]
            step_norm_squared = float(mean_step @ mean_step)
            lattice: dict[int, _PathTrail] = {
                index: trail for index, trail in enumerate(ordered_family)
            }
            lattice_error: dict[int, float] = {
                index: max(
                    _trail_length_error(trail, other)
                    for other in ordered_family
                )
                for index, trail in enumerate(ordered_family)
            }
            for trail in trails:
                error = max(
                    _trail_length_error(trail, other)
                    for other in ordered_family
                )
                if error > config.width_relative_tolerance:
                    continue
                position = np.asarray(
                    (trail.points[0].x, trail.points[0].y),
                    dtype=np.float64,
                )
                lattice_index = int(
                    round(float((position - origin) @ mean_step) / step_norm_squared)
                )
                residual = float(
                    np.linalg.norm(
                        position - (origin + lattice_index * mean_step)
                    )
                )
                if residual > config.endpoint_tolerance:
                    continue
                if (
                    lattice_index not in lattice
                    or error < lattice_error[lattice_index]
                ):
                    lattice[lattice_index] = trail
                    lattice_error[lattice_index] = error
            ordered_family = tuple(
                lattice[index] for index in sorted(lattice)
            )
            union = frozenset().union(
                *(trail.support_pixels for trail in ordered_family)
            )
            assignments = sum(len(trail.support_pixels) for trail in ordered_family)
            coverage = len(union) / universe_size
            duplicate_ratio = max(0, assignments - len(union)) / universe_size
            unit_points = np.asarray(
                [(point.x, point.y) for point in ordered_family[0].points],
                dtype=np.float64,
            )
            unit_axis = mean_step / max(float(np.linalg.norm(mean_step)), 1e-8)
            projected_extent = max(float(np.ptp(unit_points @ unit_axis)), 1e-8)
            tiling_error = abs(float(np.linalg.norm(mean_step)) / projected_extent - 1.0)
            score = (
                len(ordered_family[0].atom_ids)
                + 3.0 * coverage
                - duplicate_ratio
                - 2.0 * tiling_error
                - 4.0 * length_error
                - 10.0 * regularity
            )
            ranked_by_length[len(ordered_family[0].atom_ids)].append(
                (score, ordered_family)
            )

    # Preserve several hypotheses at every scale.  A globally ranked cutoff
    # otherwise lets numerous short subpaths of one strong pattern crowd out
    # its complete primitive boundary.
    selected_families: list[tuple[_PathTrail, ...]] = []
    selected_signatures: set[tuple[tuple[str, ...], ...]] = set()
    per_length_limit = max(
        1,
        config.max_periodic_path_candidates
        // max(1, config.max_periodic_path_atoms * occurrence_count),
    )
    for atom_count in sorted(ranked_by_length, reverse=True):
        for _, family in sorted(ranked_by_length[atom_count], key=lambda item: item[0], reverse=True):
            signature = tuple(sorted(trail.atom_ids for trail in family))
            if signature in selected_signatures:
                continue
            selected_signatures.add(signature)
            selected_families.append(family)
            if sum(len(item) for item in selected_families) >= config.max_periodic_path_candidates:
                break
            if sum(
                len(item[0].atom_ids) == atom_count for item in selected_families
            ) >= per_length_limit:
                break
        if sum(len(item) for item in selected_families) >= config.max_periodic_path_candidates:
            break
    return tuple(selected_families)


def build_overcomplete_graph(
    features: ObservationFeatures,
    config: PrimitiveGraphConfig | None = None,
) -> PrimitiveGraph:
    resolved = config or PrimitiveGraphConfig()
    binary = features.foreground >= 0.5
    pixel_distance = ndimage.distance_transform_edt(binary)
    candidates: dict[str, PrimitiveCandidate] = {}
    atomic_ids: list[str] = []
    path_ids: list[str] = []
    chains_atoms: list[list[str]] = []

    for chain_index, chain in enumerate(features.skeleton_chains):
        vertices = _orthogonal_vertices(chain, binary.shape, resolved.simplify_tolerance_px)
        if len(vertices) < 2:
            continue
        widths = [pixel_distance[pixel] * 2.0 for pixel in chain if pixel_distance[pixel] > 0]
        width_pixels = float(np.median(widths)) if widths else 1.0
        chain_atom_ids: list[str] = []
        for segment_index, (start, end) in enumerate(zip(vertices, vertices[1:])):
            length = hypot(end.x - start.x, end.y - start.y)
            if length < resolved.min_segment_length:
                continue
            atom_id = f"seg_{chain_index:04d}_{segment_index:02d}"
            candidate = _make_candidate(
                atom_id,
                CandidateKind.ATOMIC_SEGMENT,
                (start, end),
                (atom_id,),
                features.foreground,
                features.edge_map,
                width_pixels,
            )
            candidates[atom_id] = candidate
            atomic_ids.append(atom_id)
            chain_atom_ids.append(atom_id)
        if chain_atom_ids:
            chains_atoms.append(chain_atom_ids)

    for chain_index, atom_ids in enumerate(chains_atoms):
        for start in range(len(atom_ids)):
            maximum = min(len(atom_ids), start + resolved.max_path_atoms)
            for end in range(start + 2, maximum + 1):
                selected = tuple(atom_ids[start:end])
                atoms = [candidates[atom_id] for atom_id in selected]
                points = (atoms[0].points[0],) + tuple(atom.points[-1] for atom in atoms)
                path_id = f"path_{chain_index:04d}_{start:02d}_{end:02d}"
                candidate = _make_candidate(
                    path_id,
                    CandidateKind.PATH,
                    points,
                    selected,
                    features.foreground,
                    features.edge_map,
                    float(np.median([atom.stroke_width * max(binary.shape) for atom in atoms])),
                )
                candidates[path_id] = candidate
                path_ids.append(path_id)

    periodic_groups: list[tuple[str, ...]] = []
    periodic_families = (
        _periodic_cross_chain_trails(
            candidates,
            atomic_ids,
            frozenset(int(value) for value in np.flatnonzero(binary)),
            resolved,
        )
        if (
            len(features.junctions) >= resolved.periodic_min_occurrences
            and len(atomic_ids) <= resolved.periodic_max_atomic_segments
        )
        else ()
    )
    trail_to_id: dict[tuple[str, ...], str] = {}
    for family_index, family in enumerate(periodic_families):
        group_ids: list[str] = []
        for member_index, trail in enumerate(family):
            trail_signature = min(trail.atom_ids, tuple(reversed(trail.atom_ids)))
            path_id = trail_to_id.get(trail_signature)
            if path_id is None:
                path_id = f"periodic_{family_index:04d}_{member_index:02d}"
                atoms = [candidates[atom_id] for atom_id in trail.atom_ids]
                candidate = _make_candidate(
                    path_id,
                    CandidateKind.PATH,
                    trail.points,
                    trail.atom_ids,
                    features.foreground,
                    features.edge_map,
                    float(
                        np.median(
                            [atom.stroke_width * max(binary.shape) for atom in atoms]
                        )
                    ),
                )
                candidates[path_id] = candidate
                path_ids.append(path_id)
                trail_to_id[trail_signature] = path_id
            group_ids.append(path_id)
        if len(set(group_ids)) >= resolved.periodic_min_occurrences:
            periodic_groups.append(tuple(group_ids))

    # Record overlap neighborhoods before relation inference.
    for candidate_id, candidate in list(candidates.items()):
        overlaps = tuple(
            other_id
            for other_id, other in candidates.items()
            if other_id != candidate_id and bool(candidate.support_pixels & other.support_pixels)
        )
        candidates[candidate_id] = replace(candidate, overlaps=overlaps)

    relations: list[RelationEdge] = []
    for left_id, right_id in combinations(candidates, 2):
        relations.extend(
            infer_relations(
                candidates[left_id],
                candidates[right_id],
                endpoint_tolerance=resolved.endpoint_tolerance,
                score_threshold=resolved.relation_score_threshold,
            )
        )
    return PrimitiveGraph(
        image_shape=binary.shape,
        candidates=candidates,
        atomic_ids=tuple(atomic_ids),
        path_ids=tuple(path_ids),
        relations=tuple(relations),
        foreground_pixels=frozenset(int(value) for value in np.flatnonzero(binary)),
        periodic_groups=tuple(periodic_groups),
    )


def refresh_local_relations(
    graph: PrimitiveGraph,
    candidate_ids: tuple[str, ...] | list[str] | set[str],
    config: PrimitiveGraphConfig | None = None,
) -> PrimitiveGraph:
    """Recompute only relation edges incident to changed existing candidates."""

    resolved = config or PrimitiveGraphConfig()
    targets = {candidate_id for candidate_id in candidate_ids if candidate_id in graph.candidates}
    if not targets:
        return graph
    retained = [
        edge
        for edge in graph.relations
        if edge.source_id not in targets and edge.target_id not in targets
    ]
    pairs = {
        tuple(sorted((target, other_id)))
        for target in targets
        for other_id in graph.candidates
        if target != other_id
    }
    refreshed: list[RelationEdge] = []
    for left_id, right_id in sorted(pairs):
        refreshed.extend(
            infer_relations(
                graph.candidates[left_id],
                graph.candidates[right_id],
                endpoint_tolerance=resolved.endpoint_tolerance,
                score_threshold=resolved.relation_score_threshold,
            )
        )
    return replace(graph, relations=tuple(retained + refreshed))
