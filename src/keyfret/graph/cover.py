"""Diverse greedy initial covers and flat initial-program construction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

from keyfret.graph.period_cell import BasicPeriod, select_basic_period
from keyfret.graph.primitive_graph import PrimitiveCandidate, PrimitiveGraph
from keyfret.graph.relations import RelationType
from keyfret.program.nodes import compose_node, instance_node
from keyfret.program.types import (
    AxisDirection,
    InstanceTransform,
    PathPrototype,
    Point2,
    PrimitiveInstance,
    ProgramState,
)
from keyfret.program.validation import validate_program


@dataclass(frozen=True)
class CoverConfig:
    count: int = 4
    uncovered_weight: float = 3.0
    duplicate_weight: float = 1.0
    candidate_count_weight: float = 0.05
    target_coverage: float = 0.98
    use_basic_period: bool = False


@dataclass(frozen=True)
class InitialCover:
    id: str
    candidate_ids: tuple[str, ...]
    coverage: float
    duplicate_ratio: float
    cost: float
    basic_period: BasicPeriod | None = None

    @property
    def signature(self) -> tuple[str, ...]:
        return tuple(sorted(self.candidate_ids))


_BOUNDARY_PARTIAL_MIN_VISIBLE_RATIO = 0.20
_BOUNDARY_PARTIAL_RELATIVE_TOLERANCE = 0.35


def _rotate_vector(x: float, y: float, quarter_turns: int) -> tuple[float, float]:
    for _ in range(quarter_turns % 4):
        x, y = -y, x
    return x, y


def _canonical_path_frame(
    points: tuple[Point2, ...],
) -> tuple[
    tuple[AxisDirection, ...],
    tuple[float, ...],
    Point2,
    int,
    bool,
]:
    """Choose a traversal- and dihedral-invariant local path frame."""

    if len(points) < 2:
        raise ValueError("a canonical path frame requires at least two points")
    best = None
    for sequence in (points, tuple(reversed(points))):
        origin = sequence[0]
        vectors = tuple(
            (point.x - origin.x, point.y - origin.y) for point in sequence
        )
        for reflected in (False, True):
            for quarter_turns in range(4):
                local_points = []
                for x, y in vectors:
                    x, y = _rotate_vector(x, y, -quarter_turns)
                    if reflected:
                        x = -x
                    local_points.append((x, y))
                directions = []
                lengths = []
                for left, right in zip(local_points, local_points[1:]):
                    dx, dy = right[0] - left[0], right[1] - left[1]
                    if abs(dx) >= abs(dy):
                        direction = (
                            AxisDirection.RIGHT if dx >= 0 else AxisDirection.LEFT
                        )
                        length = abs(dx)
                    else:
                        direction = (
                            AxisDirection.DOWN if dy >= 0 else AxisDirection.UP
                        )
                        length = abs(dy)
                    directions.append(direction)
                    lengths.append(length)
                scale = max(sum(lengths), 1e-12)
                key = (
                    tuple(direction.value for direction in directions),
                    tuple(round(length / scale, 8) for length in lengths),
                    reflected,
                    quarter_turns,
                )
                candidate = (
                    key,
                    tuple(directions),
                    tuple(lengths),
                    origin,
                    quarter_turns,
                    reflected,
                )
                if best is None or candidate[0] < best[0]:
                    best = candidate
    assert best is not None
    return best[1], best[2], best[3], best[4], best[5]


def _has_only_right_angle_turns(candidate: PrimitiveCandidate) -> bool:
    return all(
        left.value % 2 != right.value % 2
        for left, right in zip(candidate.directions, candidate.directions[1:])
    )


def _expand_invalid_cover_paths(
    graph: PrimitiveGraph,
    candidate_ids: tuple[str, ...],
) -> tuple[str, ...]:
    """Fall back to atomic segments when a traced path contains a U-turn."""

    expanded: list[str] = []
    seen: set[str] = set()
    for candidate_id in candidate_ids:
        candidate = graph.candidates[candidate_id]
        replacements = (
            (candidate_id,)
            if _has_only_right_angle_turns(candidate)
            else candidate.atom_ids
        )
        for replacement in replacements:
            if replacement not in seen:
                expanded.append(replacement)
                seen.add(replacement)
    return tuple(expanded)


def _local_prototype_points(prototype: PathPrototype) -> tuple[Point2, ...]:
    points = [Point2(0.0, 0.0)]
    for direction, length in zip(prototype.directions, prototype.lengths):
        dx, dy = direction.vector
        previous = points[-1]
        points.append(Point2(previous.x + dx * length, previous.y + dy * length))
    return tuple(points)


def _transform_vector(vector: Point2, transform: InstanceTransform) -> tuple[float, float]:
    x = -vector.x if transform.reflected else vector.x
    return _rotate_vector(x, vector.y, transform.quarter_turns)


def _boundary_match_range(
    partial: PathPrototype,
    full: PathPrototype,
) -> tuple[int, float] | None:
    """Return a prefix/suffix segment range when a partial path is reliable."""
    count = len(partial.directions)
    if count < 1 or count >= len(full.directions):
        return None
    visible_ratio = sum(partial.lengths) / max(sum(full.lengths), 1e-8)
    if visible_ratio < _BOUNDARY_PARTIAL_MIN_VISIBLE_RATIO:
        return None
    width_error = abs(partial.stroke_width - full.stroke_width) / max(
        partial.stroke_width, full.stroke_width, 1e-8
    )
    if width_error > _BOUNDARY_PARTIAL_RELATIVE_TOLERANCE:
        return None
    options: list[tuple[float, int]] = []
    for start in (0, len(full.directions) - count):
        if partial.directions != full.directions[start : start + count]:
            continue
        errors = [
            abs(left - right) / max(abs(left), abs(right), 1e-8)
            for left, right in zip(
                partial.lengths, full.lengths[start : start + count]
            )
        ]
        error = max([width_error, *errors], default=0.0)
        if error <= _BOUNDARY_PARTIAL_RELATIVE_TOLERANCE:
            options.append((error, start))
    if not options:
        return None
    error, start = min(options)
    return start, error


def _assign_boundary_fragments(
    prototypes: dict[str, PathPrototype],
    instances: dict[str, PrimitiveInstance],
) -> None:
    """Assign sufficiently supported crop fragments to complete prototypes.

    This is intentionally observation-level: no hidden geometry is added.
    Rendering uses ``visible_segment_range`` to keep only the observed prefix
    or suffix, while the instance references the complete prototype geometry.
    """
    complete = [
        instance
        for instance in instances.values()
        if not instance.boundary_truncated and instance.visible_segment_range is None
    ]
    for instance in tuple(instances.values()):
        if not instance.boundary_touching or instance.visible_segment_range is not None:
            continue
        partial = prototypes[instance.prototype_id]
        best: tuple[float, PrimitiveInstance, int] | None = None
        for reference in complete:
            if reference.id == instance.id:
                continue
            full = prototypes[reference.prototype_id]
            matched = _boundary_match_range(partial, full)
            if matched is None:
                continue
            start, error = matched
            candidate = (error, reference, start)
            if best is None or candidate[:1] < best[:1]:
                best = candidate
        if best is None:
            continue
        _, reference, start = best
        full = prototypes[reference.prototype_id]
        new_transform = instance.transform
        if start > 0:
            local_offset = _local_prototype_points(full)[start]
            offset_x, offset_y = _transform_vector(local_offset, instance.transform)
            new_transform = replace(
                instance.transform,
                tx=instance.transform.tx - offset_x,
                ty=instance.transform.ty - offset_y,
            )
        instances[instance.id] = replace(
            instance,
            prototype_id=reference.prototype_id,
            transform=new_transform,
            boundary_truncated=True,
            visible_segment_range=(start, start + len(partial.directions)),
        )


def annotate_boundary_instances(
    state: ProgramState,
    boundary_box: tuple[float, float, float, float] | None = None,
) -> None:
    """Mark leaf instances whose expanded endpoints touch the pattern bbox."""
    tolerance = 0.02
    if boundary_box is None:
        boundary_box = (0.0, 0.0, 1.0, 1.0)
    x_min, y_min, x_max, y_max = boundary_box
    for instance_id, instance in tuple(state.instances.items()):
        if instance.boundary_truncated or instance.visible_segment_range is not None:
            continue
        prototype = state.prototypes.get(instance.prototype_id)
        if prototype is None:
            continue
        local = _local_prototype_points(prototype)
        transformed = []
        for point in (local[0], local[-1]):
            dx, dy = _transform_vector(point, instance.transform)
            transformed.append(
                Point2(
                    instance.transform.tx + instance.transform.residual_dx + dx,
                    instance.transform.ty + instance.transform.residual_dy + dy,
                )
            )
        sides: list[str] = []
        for point in transformed:
            if abs(point.x - x_min) <= tolerance:
                sides.append("left")
            if abs(point.x - x_max) <= tolerance:
                sides.append("right")
            if abs(point.y - y_min) <= tolerance:
                sides.append("top")
            if abs(point.y - y_max) <= tolerance:
                sides.append("bottom")
        if sides:
            state.instances[instance_id] = replace(
                instance,
                boundary_touching=True,
                boundary_sides=tuple(dict.fromkeys(sides)),
            )


def assign_boundary_fragments(state: ProgramState) -> None:
    """Apply conservative prefix/suffix matching to marked leaf instances."""
    before = tuple(
        (
            instance.id,
            instance.prototype_id,
            instance.boundary_truncated,
            instance.visible_segment_range,
        )
        for instance in state.instances.values()
    )
    _assign_boundary_fragments(state.prototypes, state.instances)
    after = tuple(
        (
            instance.id,
            instance.prototype_id,
            instance.boundary_truncated,
            instance.visible_segment_range,
        )
        for instance in state.instances.values()
    )
    if before != after:
        # This helper is called from the beam proposal generator.  Clearing
        # the score here would make the current parent state invalid before
        # BeamSearch can evaluate its children.  The child is rescored after
        # each rewrite; only the structural signature needs invalidation.
        state.structural_signature = None


def _greedy_cover(
    graph: PrimitiveGraph,
    config: CoverConfig,
    *,
    forbidden: frozenset[str] = frozenset(),
    required: tuple[str, ...] = (),
) -> InitialCover | None:
    universe = graph.foreground_pixels
    if not universe:
        return None
    selected = [
        candidate_id
        for candidate_id in required
        if candidate_id in graph.candidates
        and candidate_id not in forbidden
        and graph.candidates[candidate_id].support_pixels
    ]
    covered = set().union(
        *(graph.candidates[candidate_id].support_pixels for candidate_id in selected)
    ) if selected else set()
    total_assignments = sum(
        len(graph.candidates[candidate_id].support_pixels)
        for candidate_id in selected
    )
    explained_duplicate_assignments = max(0, total_assignments - len(covered))
    candidates = [
        candidate
        for candidate_id, candidate in graph.candidates.items()
        if candidate_id not in forbidden and candidate.support_pixels
    ]

    while len(covered) / len(universe) < config.target_coverage:
        best = None
        best_score = 0.0
        for candidate in candidates:
            if candidate.id in selected:
                continue
            support = set(candidate.support_pixels)
            new_pixels = len(support - covered)
            overlap = len(support & covered)
            if new_pixels == 0:
                continue
            benefit = (
                config.uncovered_weight * new_pixels
                - config.duplicate_weight * overlap
            ) / len(universe)
            cost = config.candidate_count_weight + 0.05 * (1.0 - candidate.confidence)
            score = benefit / max(cost, 1e-8)
            # Prefer longer coherent paths on exact ties.
            tie_break = (len(candidate.atom_ids), candidate.confidence)
            if best is None or score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and tie_break > best[1]
            ):
                best = (candidate, tie_break)
                best_score = score
        if best is None or best_score <= 0:
            break
        candidate = best[0]
        selected.append(candidate.id)
        total_assignments += len(candidate.support_pixels)
        covered.update(candidate.support_pixels)

    coverage = len(covered & set(universe)) / len(universe)
    if not selected:
        return None
    duplicate = max(0, total_assignments - len(covered)) / len(universe)
    unexplained_duplicate = max(
        0.0,
        duplicate - explained_duplicate_assignments / len(universe),
    )
    cost = (
        config.uncovered_weight * (1.0 - coverage)
        + config.duplicate_weight * unexplained_duplicate
        + config.candidate_count_weight * len(selected)
    )
    return InitialCover("", tuple(selected), coverage, duplicate, cost)


def _continuous_periodic_partitions(
    graph: PrimitiveGraph,
    *,
    minimum_occurrences: int = 3,
) -> tuple[tuple[str, ...], ...]:
    """Find equal-topology path partitions along a continuous atomic chain.

    A connected ornament often produces one long skeleton chain, so the
    cross-chain periodic detector has no separate components to group.  The
    overcomplete graph nevertheless contains translated path windows.  This
    routine identifies maximal, non-overlapping windows whose atom intervals
    are consecutive and whose adjacent members have translation evidence.
    """

    atomic_order = {candidate_id: index for index, candidate_id in enumerate(graph.atomic_ids)}
    translation_scores = {
        frozenset((edge.source_id, edge.target_id)): edge.score
        for edge in graph.relations
        if edge.relation_type is RelationType.TRANSLATION_MATCH
    }
    grouped: dict[tuple[int, tuple[AxisDirection, ...]], list[tuple[int, PrimitiveCandidate]]] = {}
    for candidate in graph.candidates.values():
        if len(candidate.atom_ids) < 4:
            continue
        try:
            positions = [atomic_order[atom_id] for atom_id in candidate.atom_ids]
        except KeyError:
            continue
        start = min(positions)
        if sorted(positions) != list(range(start, start + len(positions))):
            continue
        key = (len(candidate.atom_ids), candidate.directions)
        grouped.setdefault(key, []).append((start, candidate))

    ranked: list[tuple[int, float, int, tuple[str, ...]]] = []
    for (atom_count, _), members in grouped.items():
        by_start = {start: candidate for start, candidate in members}
        for start in sorted(by_start):
            # Only emit the maximal sequence for a given phase offset.
            if start - atom_count in by_start:
                continue
            sequence: list[PrimitiveCandidate] = []
            cursor = start
            while cursor in by_start:
                sequence.append(by_start[cursor])
                cursor += atom_count
            if len(sequence) < minimum_occurrences:
                continue
            pair_scores = [
                translation_scores.get(frozenset((left.id, right.id)), 0.0)
                for left, right in zip(sequence, sequence[1:])
            ]
            if not pair_scores or min(pair_scores) <= 0.0:
                continue
            ranked.append(
                (
                    len(sequence) * atom_count,
                    sum(pair_scores) / len(pair_scores),
                    -start,
                    tuple(candidate.id for candidate in sequence),
                )
            )

    ranked.sort(reverse=True)
    seen: set[tuple[str, ...]] = set()
    result = []
    for _, _, _, sequence in ranked:
        signature = tuple(sorted(sequence))
        if signature in seen:
            continue
        seen.add(signature)
        result.append(sequence)
    return tuple(result)


def build_period_cover(
    graph: PrimitiveGraph, config: CoverConfig, period: BasicPeriod
) -> InitialCover | None:
    unit_ids = frozenset(period.candidate_ids)
    unit_atoms = {atom for item in unit_ids for atom in graph.candidates[item].atom_ids}
    forbidden = frozenset(
        item.id
        for item in graph.candidates.values()
        if item.id not in unit_ids and unit_atoms.intersection(item.atom_ids)
    )
    cover = _greedy_cover(graph, config, required=period.candidate_ids, forbidden=forbidden)
    return replace(cover, basic_period=period) if cover is not None else None


def generate_initial_covers(
    graph: PrimitiveGraph,
    config: CoverConfig | None = None,
) -> tuple[InitialCover, ...]:
    """Generate diverse covers by repeated greedy set cover with exclusions."""

    resolved = config or CoverConfig()
    if resolved.count < 1:
        raise ValueError("cover count must be positive")
    primary = _greedy_cover(graph, resolved)
    if primary is None:
        return ()
    pool = [primary]
    # Repeated primitives can legitimately overlap in raster support.  Seed a
    # cover with every detected periodic family before filling its residual;
    # an ordinary set-cover objective would suppress these alternatives after
    # the first instance covers the shared stroke.
    # Continuous single-chain ornaments require a complementary periodic
    # lane: translated units are consecutive windows of the same chain rather
    # than separate periodic components.
    families = (*graph.periodic_groups, *_continuous_periodic_partitions(graph))
    for group in families:
        periodic = _greedy_cover(graph, resolved, required=group)
        if periodic is not None:
            pool.append(periodic)
    unique_pool: dict[tuple[str, ...], InitialCover] = {}
    for cover in pool:
        previous = unique_pool.get(cover.signature)
        if previous is None or cover.cost < previous.cost:
            unique_pool[cover.signature] = cover
    pool = list(unique_pool.values())
    # Single exclusions provide the strongest structural alternatives. Pair
    # exclusions are used only when more diversity is requested.
    exclusions = [(candidate_id,) for candidate_id in primary.candidate_ids]
    exclusions.extend(combinations(primary.candidate_ids, 2))
    signatures = {cover.signature for cover in pool}
    for excluded in exclusions:
        alternative = _greedy_cover(graph, resolved, forbidden=frozenset(excluded))
        if alternative is None or alternative.signature in signatures:
            continue
        signatures.add(alternative.signature)
        pool.append(alternative)
        if len(pool) >= max(resolved.count * 3, resolved.count):
            break
    pool.sort(key=lambda cover: (cover.cost, -cover.coverage, len(cover.candidate_ids)))
    if resolved.use_basic_period:
        basic_period = select_basic_period(
            graph,
            (group for group in families if all(_has_only_right_angle_turns(graph.candidates[i]) for i in group)),
        )
        if basic_period is not None:
            # Keep residual candidates from crossing or recutting an accepted
            # periodic unit in this cover. The other covers explore freely.
            anchored = build_period_cover(graph, resolved, basic_period)
            if anchored is not None:
                pool = [
                    anchored,
                    *(cover for cover in pool if cover.signature != anchored.signature),
                ]
    return tuple(
        replace(cover, id=f"cover_{index:03d}")
        for index, cover in enumerate(pool[: resolved.count])
    )


def build_initial_program(
    graph: PrimitiveGraph,
    cover: InitialCover,
    *,
    allow_boundary_fragment_sharing: bool = True,
) -> ProgramState:
    """Initialize path prototypes and optionally share those of cropped fragments."""

    prototypes: dict[str, PathPrototype] = {}
    instances: dict[str, PrimitiveInstance] = {}
    nodes = {}
    children: list[str] = []
    program_candidate_ids = _expand_invalid_cover_paths(
        graph,
        cover.candidate_ids,
    )
    for index, candidate_id in enumerate(program_candidate_ids):
        candidate = graph.candidates[candidate_id]
        prototype_id = f"proto_{index:04d}"
        instance_id = f"inst_{index:04d}"
        node_id = f"node_{index:04d}"
        directions, lengths, origin, quarter_turns, reflected = (
            _canonical_path_frame(candidate.points)
        )
        prototypes[prototype_id] = PathPrototype(
            id=prototype_id,
            directions=directions,
            lengths=lengths,
            stroke_width=candidate.stroke_width,
            double_line_spacing=candidate.double_line_spacing,
        )
        instances[instance_id] = PrimitiveInstance(
            id=instance_id,
            prototype_id=prototype_id,
            transform=InstanceTransform(
                tx=origin.x,
                ty=origin.y,
                quarter_turns=quarter_turns,
                reflected=reflected,
            ),
            source_support_ids=candidate.atom_ids,
            boundary_truncated=False,
            boundary_sides=candidate.boundary_sides,
            boundary_touching=candidate.boundary_touching,
        )
        nodes[node_id] = instance_node(node_id, instance_id)
        children.append(node_id)
    if allow_boundary_fragment_sharing:
        _assign_boundary_fragments(prototypes, instances)
    nodes["root"] = compose_node("root", children)
    state = ProgramState(
        prototypes=prototypes,
        instances=instances,
        nodes=nodes,
        root_id="root",
        active_cover_ids=set(program_candidate_ids),
        primitive_graph_version=1,
    )
    validate_program(state, raise_on_error=True)
    return state


def build_atomic_reference_program(graph: PrimitiveGraph) -> ProgramState:
    cover = InitialCover(
        id="atomic_reference",
        candidate_ids=graph.atomic_ids,
        coverage=1.0,
        duplicate_ratio=0.0,
        cost=0.0,
    )
    return build_initial_program(graph, cover)
