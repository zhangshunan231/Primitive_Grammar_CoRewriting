"""End-to-end M5 recovery assembled from M1--M4 components."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import time

import torch

from keyfret.graph.cover import (
    InitialCover,
    annotate_boundary_instances,
    assign_boundary_fragments,
    build_atomic_reference_program,
    build_initial_program,
)
from keyfret.graph.primitive_graph import PrimitiveGraph
from keyfret.graph.period_bundle import build_period_bundle
from keyfret.optimize import OptimizationConfig, OptimizationTarget, optimize_continuous
from keyfret.preprocess.pipeline import ObservationFeatures
from keyfret.program.canonicalize import count_free_parameters
from keyfret.program.types import NodeType, ProgramState
from keyfret.rewrite import generate_m4_proposals
from keyfret.rewrite.base import RewriteProposal, apply_rewrite
from keyfret.rewrite.repeat_extension import generate_repeat_extension_proposals
from keyfret.rewrite.proposals import (
    PROTOTYPE_RELATIVE_TOLERANCE,
    generate_tie_proposals,
)
from keyfret.rewrite.symmetry import (
    generate_final_reflect_factorings,
    generate_final_rotate_factorings,
)
from keyfret.search.beam import (
    BeamSearch,
    BeamSearchConfig,
    BeamSearchResult,
    SearchStatistics,
)
from keyfret.search.objective import ObjectiveConfig, ProgramObjective, ScoreTracker
from keyfret.search.trace import SearchTrace


_DECOMPOSITION_REWRITES = frozenset({"split", "merge"})
_PROTOTYPE_REWRITES = frozenset({"tie", "untie", "reassignment"})
_RELATION_REWRITES = frozenset(
    {
        "repeat",
        "grid_repeat",
        "extend_repeat",
        "reflect",
        "reflected_repeat",
        "rotate_repeat",
        "nest",
    }
)
_REWRITE_MODES = frozenset(
    {
        "coupled",
        "fixed",
        "decomposition_only",
        "grammar_only",
        "sequential",
        "sequential_fixed",
    }
)


@dataclass(frozen=True)
class RecoveryConfig:
    beam: BeamSearchConfig = field(default_factory=BeamSearchConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    initial_optimization_steps: int = 8
    proposal_optimization_steps: int = 8
    final_optimization_steps: int = 32
    optimization_resolution: int = 64
    learning_rate: float = 0.005
    gradient_clip_norm: float = 5.0
    early_stop_delta: float = 1e-5
    position_tolerance: float = 0.015
    geometry_tolerance: float = 0.020
    rewrite_mode: str = "coupled"
    allow_prototype_rewrites: bool = True
    initialize_fixed_prototype_assignments: bool = False
    greedy_per_initial_cover: bool = False
    gate_coupled_decomposition: bool = True
    merge_min_cheap_score: float = 0.35
    final_rerank_resolution: int = 192
    raster_equivalence_absolute: float = 0.004
    raster_equivalence_relative: float = 0.02
    structural_equivalence_margin: float = 0.0
    selection_prototype_cost: float = 1.0
    selection_relation_reward: float = 0.25
    final_reflect_factoring: bool = False
    final_rotate_factoring: bool = False
    sequential_decomposition_depth: int | None = None
    use_period_bundle: bool = False
    allow_repeat_extension: bool = False
    allow_boundary_fragment_sharing: bool = True


def _relation_support_score(state: ProgramState) -> float:
    support = 0.0
    for node in state.nodes.values():
        if node.node_type in (NodeType.REPEAT, NodeType.NEST, NodeType.ROTATE_REPEAT):
            support += max(1, int(node.params.get("count", 2)) - 1)
        elif node.node_type is NodeType.REFLECT:
            support += 1.0
        elif node.node_type is NodeType.CONNECT:
            # Connect has no continuous parameters and therefore does not
            # reduce ``count_free_parameters``.  Without an explicit support
            # term, a raster-equivalent Compose always wins the final tie
            # break solely because Connect contributes operator complexity.
            # Proposals are already gated by terminal proximity and foreground
            # support, so retain that evidence during final selection.
            support += max(
                0.0,
                min(1.0, float(node.params.get("support_score", 0.0))),
            )
    return support


def _selection_score(state: ProgramState, config: RecoveryConfig) -> float:
    return (
        float(count_free_parameters(state))
        + config.selection_prototype_cost * len(state.prototypes)
        - config.selection_relation_reward * _relation_support_score(state)
    )


def _uses_structural_equivalence_margin(state: ProgramState) -> bool:
    """Identify globally constrained relations whose fit already has a geometry gate."""

    for node in state.nodes.values():
        if (
            node.node_type is NodeType.CONNECT
            and float(node.params.get("support_score", 0.0)) >= 0.5
        ):
            # Endpoint-supported connections can incur a small raster change
            # after snapping or an adjacent Merge.  They are nevertheless a
            # valid structural alternative when the connection evidence is
            # strong and the resulting program is more compact.
            return True
        if node.node_type is NodeType.ROTATE_REPEAT:
            return True
        if (
            node.node_type is NodeType.REPEAT
            and len(node.children) == 1
            and state.nodes[node.children[0]].node_type is NodeType.REPEAT
        ):
            return True
        if (
            node.node_type is NodeType.REFLECT
            and len(node.children) == 1
            and state.nodes[node.children[0]].node_type is NodeType.REPEAT
        ):
            return True
    return False


def select_raster_equivalent_candidate(
    states: list[ProgramState] | tuple[ProgramState, ...],
    config: RecoveryConfig,
) -> tuple[int, list[dict[str, float | bool | str]]]:
    if not states:
        raise ValueError("final reranking requires at least one candidate")
    reconstructions = [
        float(state.loss_terms.get("reconstruction", float("inf"))) for state in states
    ]
    best_reconstruction = min(reconstructions)
    margin = max(
        config.raster_equivalence_absolute,
        config.raster_equivalence_relative * max(abs(best_reconstruction), 1e-12),
    )
    records: list[dict[str, float | bool | str]] = []
    eligible_indices: list[int] = []
    for index, (state, reconstruction) in enumerate(zip(states, reconstructions)):
        candidate_margin = (
            max(margin, config.structural_equivalence_margin)
            if _uses_structural_equivalence_margin(state)
            else margin
        )
        eligible = reconstruction <= best_reconstruction + candidate_margin
        if eligible:
            eligible_indices.append(index)
        records.append(
            {
                "signature": state.structural_signature or "",
                "reconstruction": reconstruction,
                "eligible": eligible,
                "equivalence_margin": candidate_margin,
                "free_parameter_count": float(count_free_parameters(state)),
                "prototype_count": float(len(state.prototypes)),
                "relation_support": _relation_support_score(state),
                "selection_score": _selection_score(state, config),
            }
        )
    selected = min(
        eligible_indices,
        key=lambda index: (
            float(records[index]["selection_score"]),
            reconstructions[index],
            float(states[index].energy or float("inf")),
            str(records[index]["signature"]),
        ),
    )
    return selected, records


def _split_has_reuse_potential(
    state: ProgramState,
    proposal: RewriteProposal,
) -> bool:
    if len(proposal.target_ids) != 1:
        return False
    node = state.nodes.get(proposal.target_ids[0])
    split_index = proposal.metadata.get("split_index")
    if (
        node is None
        or node.node_type is not NodeType.INSTANCE
        or not isinstance(split_index, int)
    ):
        return False
    instance = state.instances[node.params["instance_id"]]
    prototype = state.prototypes[instance.prototype_id]
    if not 0 < split_index < len(prototype.directions):
        return False
    full = prototype.directions
    pieces = {full[:split_index], full[split_index:]}
    for other in state.instances.values():
        if other.id == instance.id:
            continue
        other_directions = state.prototypes[other.prototype_id].directions
        if other_directions == full or other_directions in pieces:
            return True
    return False


def _proposal_target_instance_ids(
    state: ProgramState,
    proposal: RewriteProposal,
) -> set[str]:
    """Resolve mixed node/instance proposal targets to instance identifiers."""

    instance_ids: set[str] = set()
    for target_id in proposal.target_ids:
        if target_id in state.instances:
            instance_ids.add(target_id)
            continue
        node = state.nodes.get(target_id)
        if node is not None and node.node_type is NodeType.INSTANCE:
            instance_ids.add(str(node.params["instance_id"]))
    return instance_ids


def _merge_shape_signature(
    state: ProgramState,
    proposal: RewriteProposal,
) -> tuple[tuple[int, ...], tuple[float, ...]] | None:
    """Return a scale-normalized description of an ordered Merge result."""

    if len(proposal.target_ids) != 2:
        return None
    nodes = [state.nodes.get(target_id) for target_id in proposal.target_ids]
    if any(node is None or node.node_type is not NodeType.INSTANCE for node in nodes):
        return None
    left_node, right_node = nodes
    assert left_node is not None and right_node is not None
    left_instance = state.instances[str(left_node.params["instance_id"])]
    right_instance = state.instances[str(right_node.params["instance_id"])]
    left = state.prototypes[left_instance.prototype_id]
    right = state.prototypes[right_instance.prototype_id]
    directions = list(left.directions)
    lengths = list(left.lengths)
    right_start = 0
    if directions[-1] is right.directions[0]:
        lengths[-1] += right.lengths[0]
        right_start = 1
    directions.extend(right.directions[right_start:])
    lengths.extend(right.lengths[right_start:])
    scale = max(sum(lengths), 1e-12)
    return (
        tuple(int(direction.value) for direction in directions),
        tuple(round(float(length) / scale, 2) for length in lengths),
    )


def _merge_has_grammar_gain(
    state: ProgramState,
    proposal: RewriteProposal,
    proposals: list[RewriteProposal],
    config: RecoveryConfig,
) -> bool:
    """Require a Merge to expose evidence for reusable procedural structure.

    A single endpoint-continuous merge is not sufficient: otherwise a long
    raster path is always rewarded for using one prototype.  A merge is kept
    when another disjoint merge would form the same reusable shape, or when
    applying it immediately exposes a supported Tie/Repeat/symmetry proposal.
    """

    signature = _merge_shape_signature(state, proposal)
    if signature is None:
        return False
    targets = set(proposal.target_ids)
    for other in proposals:
        if (
            other is proposal
            or other.rewrite_type != "merge"
            or other.cheap_score < config.merge_min_cheap_score
            or targets.intersection(other.target_ids)
        ):
            continue
        if _merge_shape_signature(state, other) == signature:
            return True

    try:
        child = apply_rewrite(state, proposal)
    except (ValueError, RuntimeError):
        return False
    new_instances = set(child.instances).difference(state.instances)
    if not new_instances:
        return False
    grammar_rewrites = _RELATION_REWRITES
    if config.allow_prototype_rewrites:
        grammar_rewrites |= frozenset({"tie", "reassignment"})
    child_proposals = generate_m4_proposals(
        child,
        include_m3=True,
        position_tolerance=config.position_tolerance,
        geometry_tolerance=config.geometry_tolerance,
    )
    return any(
        child_proposal.rewrite_type in grammar_rewrites
        and child_proposal.cheap_score >= config.merge_min_cheap_score
        and bool(
            new_instances.intersection(
                _proposal_target_instance_ids(child, child_proposal)
            )
        )
        for child_proposal in child_proposals
    )


def _gate_coupled_decomposition_proposals(
    state: ProgramState,
    proposals: list[RewriteProposal],
    config: RecoveryConfig,
) -> list[RewriteProposal]:
    if not config.gate_coupled_decomposition:
        return proposals
    grammar_rewrites = _RELATION_REWRITES
    if config.allow_prototype_rewrites:
        grammar_rewrites |= frozenset({"tie", "reassignment"})
    protected_instances = {
        instance_id
        for proposal in proposals
        if proposal.rewrite_type in grammar_rewrites
        for instance_id in _proposal_target_instance_ids(state, proposal)
    }
    retained: list[RewriteProposal] = []
    for proposal in proposals:
        if proposal.rewrite_type == "split":
            if _split_has_reuse_potential(state, proposal):
                retained.append(proposal)
            continue
        if proposal.rewrite_type == "merge":
            if proposal.cheap_score < config.merge_min_cheap_score:
                continue
            if protected_instances.intersection(
                _proposal_target_instance_ids(state, proposal)
            ):
                continue
            if not _merge_has_grammar_gain(
                state,
                proposal,
                proposals,
                config,
            ):
                continue
        retained.append(proposal)
    return retained


def _phase_trace(
    phase: str,
    result: BeamSearchResult,
) -> list[dict]:
    return [{"phase": phase, **record} for record in result.trace.records]


def _combine_sequential_results(
    decomposition: BeamSearchResult,
    grammar: BeamSearchResult,
    *,
    first_phase: str = "decomposition",
) -> BeamSearchResult:
    trace = SearchTrace(
        [
            {"event": "phase_started", "phase": first_phase},
            *_phase_trace(first_phase, decomposition),
            {"event": "phase_started", "phase": "grammar"},
            *_phase_trace("grammar", grammar),
        ]
    )
    left = decomposition.statistics
    right = grammar.statistics
    statistics = type(left)(
        generated_proposals=left.generated_proposals + right.generated_proposals,
        applied_proposals=left.applied_proposals + right.applied_proposals,
        rejected_proposals=left.rejected_proposals + right.rejected_proposals,
        deduplicated_states=left.deduplicated_states + right.deduplicated_states,
        dominated_states=left.dominated_states + right.dominated_states,
        peak_state_count=max(left.peak_state_count, right.peak_state_count),
        final_depth=left.final_depth + right.final_depth,
        termination_reason=(
            f"decomposition:{left.termination_reason};grammar:{right.termination_reason}"
        ),
        initial_program_runtime_seconds=(
            left.initial_program_runtime_seconds + right.initial_program_runtime_seconds
        ),
        initial_state_runtime_seconds=(
            left.initial_state_runtime_seconds + right.initial_state_runtime_seconds
        ),
        proposal_generation_runtime_seconds=(
            left.proposal_generation_runtime_seconds
            + right.proposal_generation_runtime_seconds
        ),
        rewrite_evaluation_runtime_seconds=(
            left.rewrite_evaluation_runtime_seconds
            + right.rewrite_evaluation_runtime_seconds
        ),
        beam_selection_runtime_seconds=(
            left.beam_selection_runtime_seconds + right.beam_selection_runtime_seconds
        ),
        final_state_runtime_seconds=(
            left.final_state_runtime_seconds + right.final_state_runtime_seconds
        ),
        final_rerank_runtime_seconds=(
            left.final_rerank_runtime_seconds + right.final_rerank_runtime_seconds
        ),
    )
    return BeamSearchResult(
        best_state=grammar.best_state,
        beam=grammar.beam,
        trace=trace,
        statistics=statistics,
    )


def _combine_independent_cover_results(
    results: list[BeamSearchResult],
) -> BeamSearchResult:
    if not results:
        raise ValueError("per-cover greedy search requires at least one result")
    trace = SearchTrace()
    for cover_index, result in enumerate(results):
        trace.append("cover_trajectory_started", initial_cover_index=cover_index)
        trace.records.extend(
            {
                "initial_cover_index": cover_index,
                **record,
            }
            for record in result.trace.records
        )
        trace.append("cover_trajectory_finished", initial_cover_index=cover_index)
    statistics = SearchStatistics(
        generated_proposals=sum(
            result.statistics.generated_proposals for result in results
        ),
        applied_proposals=sum(
            result.statistics.applied_proposals for result in results
        ),
        rejected_proposals=sum(
            result.statistics.rejected_proposals for result in results
        ),
        deduplicated_states=sum(
            result.statistics.deduplicated_states for result in results
        ),
        dominated_states=sum(result.statistics.dominated_states for result in results),
        peak_state_count=max(result.statistics.peak_state_count for result in results),
        final_depth=max(result.statistics.final_depth for result in results),
        termination_reason="per_cover:"
        + ";".join(result.statistics.termination_reason for result in results),
        initial_program_runtime_seconds=sum(
            result.statistics.initial_program_runtime_seconds for result in results
        ),
        initial_state_runtime_seconds=sum(
            result.statistics.initial_state_runtime_seconds for result in results
        ),
        proposal_generation_runtime_seconds=sum(
            result.statistics.proposal_generation_runtime_seconds for result in results
        ),
        rewrite_evaluation_runtime_seconds=sum(
            result.statistics.rewrite_evaluation_runtime_seconds for result in results
        ),
        beam_selection_runtime_seconds=sum(
            result.statistics.beam_selection_runtime_seconds for result in results
        ),
        final_state_runtime_seconds=sum(
            result.statistics.final_state_runtime_seconds for result in results
        ),
        final_rerank_runtime_seconds=sum(
            result.statistics.final_rerank_runtime_seconds for result in results
        ),
    )
    beam = tuple(state for result in results for state in result.beam)
    best_state = min(
        (result.best_state for result in results),
        key=lambda state: (
            float(state.energy if state.energy is not None else float("inf")),
            state.structural_signature or "",
        ),
    )
    return BeamSearchResult(
        best_state=best_state,
        beam=beam,
        trace=trace,
        statistics=statistics,
    )


def observation_target(features: ObservationFeatures) -> OptimizationTarget:
    return OptimizationTarget(
        foreground=torch.from_numpy(features.foreground),
        edge=torch.from_numpy(features.edge_map),
        centerline_points=torch.from_numpy(features.centerline_points),
        centerline_distance=torch.from_numpy(features.centerline_distance),
    )


def initialize_fixed_prototype_assignments(
    state: ProgramState,
    *,
    minimum_similarity: float = 0.35,
) -> ProgramState:
    """Cluster initial instances once, before beam search, then freeze them."""

    def shapes_compatible(proposal: RewriteProposal) -> bool:
        prototypes = [
            state.prototypes[state.instances[instance_id].prototype_id]
            for instance_id in proposal.target_ids
        ]
        fields = [
            [prototype.lengths[index] for prototype in prototypes]
            for index in range(len(prototypes[0].lengths))
        ]
        fields.append([prototype.stroke_width for prototype in prototypes])
        if prototypes[0].double_line_spacing is not None:
            fields.append(
                [
                    float(prototype.double_line_spacing)
                    for prototype in prototypes
                    if prototype.double_line_spacing is not None
                ]
            )
        return all(
            max(values) - min(values)
            <= PROTOTYPE_RELATIVE_TOLERANCE * max(sum(values) / len(values), 1e-8)
            for values in fields
        )

    candidates = sorted(
        (
            proposal
            for proposal in generate_tie_proposals(state)
            if proposal.metadata.get("mode", "full") == "full"
            and proposal.cheap_score >= minimum_similarity
            and shapes_compatible(proposal)
        ),
        key=lambda proposal: (
            -proposal.cheap_score,
            -len(proposal.target_ids),
            proposal.target_ids,
            proposal.proposal_id,
        ),
    )
    result = state
    assigned: set[str] = set()
    cluster_index = 0
    for proposal in candidates:
        available = tuple(
            instance_id
            for instance_id in proposal.target_ids
            if instance_id not in assigned
        )
        if len(available) < 2:
            continue
        fixed_proposal = replace(
            proposal,
            proposal_id=f"initial_fixed_tie:{cluster_index:04d}",
            target_ids=available,
            metadata={
                **proposal.metadata,
                "initial_fixed_assignment": True,
            },
        )
        result = apply_rewrite(result, fixed_proposal)
        assigned.update(available)
        cluster_index += 1
    result.search_depth = 0
    result.parent_state_id = None
    result.rewrite_record = None
    return result


def recover_program(
    features: ObservationFeatures,
    graph: PrimitiveGraph,
    covers: tuple[InitialCover, ...] | list[InitialCover],
    *,
    config: RecoveryConfig | None = None,
    device: torch.device | str = "cpu",
    initial_program_hypotheses: tuple[ProgramState, ...] = (),
    independent_score_budget: tuple[int, int] | None = None,
    tracker: ScoreTracker | None = None,
    reuse_terminal_score: bool = False,
    exclude_assignment_rewrites: bool = False,
    skip_infeasible_reflections: bool = False,
) -> BeamSearchResult:
    resolved = config or RecoveryConfig()
    if reuse_terminal_score and (
        independent_score_budget is None or resolved.final_optimization_steps
    ):
        raise ValueError(
            "Terminal reuse requires a matched budget and zero final optimization steps"
        )
    if independent_score_budget is not None and (
        not resolved.greedy_per_initial_cover
        or resolved.beam.beam_width not in ((1, 4) if reuse_terminal_score else (1,))
        or resolved.rewrite_mode != "fixed"
        or independent_score_budget[1] < 1
    ):
        raise ValueError(
            "Per-start budgets require an independent fixed-cover search with a supported width"
        )
    if not covers:
        raise ValueError("recovery requires at least one initial cover")
    if resolved.rewrite_mode not in _REWRITE_MODES:
        raise ValueError(
            f"unknown rewrite mode {resolved.rewrite_mode!r}; "
            f"expected one of {sorted(_REWRITE_MODES)}"
        )
    target = observation_target(features)
    foreground_pixels = torch.nonzero(target.foreground >= 0.5, as_tuple=False)
    if foreground_pixels.numel():
        row_min, col_min = foreground_pixels.min(dim=0).values.tolist()
        row_max, col_max = foreground_pixels.max(dim=0).values.tolist()
        image_height, image_width = features.foreground.shape
        pattern_boundary_box = (
            (float(col_min) + 0.5) / image_width,
            (float(row_min) + 0.5) / image_height,
            (float(col_max) + 0.5) / image_width,
            (float(row_max) + 0.5) / image_height,
        )
    else:
        pattern_boundary_box = (0.0, 0.0, 1.0, 1.0)
    reference = build_atomic_reference_program(graph)
    objective = ProgramObjective(
        target,
        reference,
        config=resolved.objective,
        tracker=tracker,
        device=device,
    )
    default_step_counts = {
        "initial": resolved.initial_optimization_steps,
        "proposal": resolved.proposal_optimization_steps,
        "final": resolved.final_optimization_steps,
    }

    def make_optimizer(step_counts: dict[str, int]):
        def optimize(state: ProgramState, mode: str) -> ProgramState:
            steps = max(0, int(step_counts[mode]))
            if steps == 0:
                return state
            result = optimize_continuous(
                state,
                target,
                config=OptimizationConfig(
                    learning_rate=resolved.learning_rate,
                    stages=((resolved.optimization_resolution, steps),),
                    gradient_clip_norm=resolved.gradient_clip_norm,
                    early_stop_patience=max(1, steps),
                    early_stop_delta=resolved.early_stop_delta,
                    edge_temperature=resolved.objective.edge_temperature,
                    centerline_temperature=resolved.objective.centerline_temperature,
                    image_weight=resolved.objective.image_weight,
                    edge_weight=resolved.objective.edge_weight,
                    center_distance_weight=resolved.objective.center_distance_weight,
                    connection_weight=resolved.objective.connection_weight,
                    residual_weight=resolved.objective.residual_weight,
                    bounds_weight=resolved.objective.bounds_weight,
                    samples_per_segment=resolved.objective.samples_per_segment,
                ),
                device=device,
            )
            return result.state

        return optimize

    def make_proposals(mode: str):
        def proposals(state: ProgramState):
            # A split may create a short leaf after initialization.  Re-run
            # the same conservative boundary test before proposing grammar
            # rewrites so that only genuinely cropped fragments can be
            # assigned to a complete prototype.
            annotate_boundary_instances(state, pattern_boundary_box)
            if resolved.allow_boundary_fragment_sharing:
                assign_boundary_fragments(state)
            generated = generate_m4_proposals(
                state,
                include_m3=True,
                position_tolerance=resolved.position_tolerance,
                geometry_tolerance=resolved.geometry_tolerance,
            )
            # This control retains geometry normalization in other proposal types.
            if exclude_assignment_rewrites:
                generated = [
                    p for p in generated if p.rewrite_type not in _PROTOTYPE_REWRITES
                ]
            if resolved.allow_repeat_extension and mode != "decomposition_only":
                generated.extend(
                    generate_repeat_extension_proposals(
                        state,
                        position_tolerance=resolved.position_tolerance,
                    )
                )
            if not resolved.allow_prototype_rewrites:
                generated = [
                    proposal
                    for proposal in generated
                    if proposal.rewrite_type not in _PROTOTYPE_REWRITES
                    and not (
                        not resolved.initialize_fixed_prototype_assignments
                        and bool(
                            proposal.metadata.get("normalize_source_geometry", False)
                        )
                    )
                ]
            if mode == "coupled":
                return _gate_coupled_decomposition_proposals(
                    state,
                    generated,
                    resolved,
                )
            if mode in {"fixed", "grammar_only"}:
                return [
                    proposal
                    for proposal in generated
                    if proposal.rewrite_type not in _DECOMPOSITION_REWRITES
                ]
            if mode == "decomposition_only":
                return [
                    proposal
                    for proposal in generated
                    if proposal.rewrite_type in _DECOMPOSITION_REWRITES
                ]
            raise ValueError(f"unsupported proposal mode {mode!r}")

        return proposals

    def run_phase(
        initial_states: list[ProgramState],
        *,
        mode: str,
        beam: BeamSearchConfig,
        step_counts: dict[str, int],
        proposal_evaluation_limit: int | None = None,
    ) -> BeamSearchResult:
        engine = BeamSearch(
            make_proposals(mode),
            objective,
            config=beam,
            optimizer=make_optimizer(step_counts),
            proposal_evaluation_limit=proposal_evaluation_limit,
            reuse_terminal_score=reuse_terminal_score,
        )
        return engine.run(initial_states)

    def rerank_final(result: BeamSearchResult) -> BeamSearchResult:
        if resolved.final_rerank_resolution <= 0:
            return result
        rerank_started = time.perf_counter()
        rerank_objective = ProgramObjective(
            target,
            reference,
            tracker=tracker,
            config=replace(
                resolved.objective,
                resolution=resolved.final_rerank_resolution,
            ),
            device=device,
        )
        rerank_states = list(result.beam)
        if (
            independent_score_budget is not None
            and len(rerank_states) > independent_score_budget[1]
        ):
            rerank_states.sort(
                key=lambda state: (state.energy, state.structural_signature or "")
            )
            rerank_states = rerank_states[: independent_score_budget[1]]
        terminal_states = tuple(rerank_states)
        factoring_count = 0
        rotate_factoring_count = 0
        if resolved.final_reflect_factoring:
            existing_signatures = {
                state.structural_signature for state in rerank_states
            }
            for state in terminal_states:
                for factored in generate_final_reflect_factorings(
                    state,
                    skip_infeasible=skip_infeasible_reflections,
                    geometry_tolerance=resolved.geometry_tolerance,
                ):
                    if factored.structural_signature in existing_signatures:
                        continue
                    existing_signatures.add(factored.structural_signature)
                    rerank_states.append(factored)
                    factoring_count += 1
        if resolved.final_rotate_factoring:
            existing_signatures = {
                state.structural_signature for state in rerank_states
            }
            for state in terminal_states:
                for factored in generate_final_rotate_factorings(
                    state,
                    geometry_tolerance=resolved.geometry_tolerance,
                ):
                    if factored.structural_signature in existing_signatures:
                        continue
                    existing_signatures.add(factored.structural_signature)
                    rerank_states.append(factored)
                    rotate_factoring_count += 1
        if independent_score_budget is not None:
            rerank_states = rerank_states[: independent_score_budget[1]]
        rescored = tuple(rerank_objective(state) for state in rerank_states)
        selected_index, records = select_raster_equivalent_candidate(
            rescored,
            resolved,
        )
        for index, record in enumerate(records):
            record["selected"] = index == selected_index
        result.trace.append(
            "final_rerank",
            resolution=resolved.final_rerank_resolution,
            raster_equivalence_absolute=resolved.raster_equivalence_absolute,
            raster_equivalence_relative=resolved.raster_equivalence_relative,
            reflect_factoring_enabled=resolved.final_reflect_factoring,
            reflect_factoring_candidates=factoring_count,
            rotate_factoring_enabled=resolved.final_rotate_factoring,
            rotate_factoring_candidates=rotate_factoring_count,
            candidates=records,
        )
        return BeamSearchResult(
            best_state=rescored[selected_index],
            beam=rescored,
            trace=result.trace,
            statistics=replace(
                result.statistics,
                final_rerank_runtime_seconds=(
                    result.statistics.final_rerank_runtime_seconds
                    + time.perf_counter()
                    - rerank_started
                ),
            ),
        )

    initial_program_started = time.perf_counter()
    initial_states = []
    for cover in covers:
        bundled = (
            build_period_bundle(graph, cover) if resolved.use_period_bundle else None
        )
        initial_states.append(
            bundled
            if bundled is not None
            else build_initial_program(
                graph,
                cover,
                allow_boundary_fragment_sharing=resolved.allow_boundary_fragment_sharing,
            )
        )
    initial_states.extend(initial_program_hypotheses)
    if resolved.initialize_fixed_prototype_assignments:
        initial_states = [
            initialize_fixed_prototype_assignments(
                state,
                minimum_similarity=resolved.merge_min_cheap_score,
            )
            for state in initial_states
        ]
    initial_program_runtime_seconds = time.perf_counter() - initial_program_started

    def with_initial_program_runtime(result: BeamSearchResult) -> BeamSearchResult:
        return replace(
            result,
            statistics=replace(
                result.statistics,
                initial_program_runtime_seconds=(
                    result.statistics.initial_program_runtime_seconds
                    + initial_program_runtime_seconds
                ),
            ),
        )

    if resolved.rewrite_mode not in {"sequential", "sequential_fixed"}:
        if resolved.greedy_per_initial_cover:
            limits = [None] * len(initial_states)
            if independent_score_budget is not None:
                available = independent_score_budget[0] - (
                    1 if reuse_terminal_score else 2
                ) * len(initial_states)
                if available < 0:
                    raise ValueError(
                        "Budget cannot cover the mandatory scores for every start"
                    )
                quota, remainder = divmod(available, len(initial_states))
                limits = [
                    quota + int(index < remainder)
                    for index in range(len(initial_states))
                ]
            trajectories = [
                run_phase(
                    [state],
                    mode=resolved.rewrite_mode,
                    beam=resolved.beam,
                    step_counts=default_step_counts,
                    proposal_evaluation_limit=limit,
                )
                for state, limit in zip(initial_states, limits, strict=True)
            ]
            return with_initial_program_runtime(
                rerank_final(_combine_independent_cover_results(trajectories))
            )
        return with_initial_program_runtime(
            rerank_final(
                run_phase(
                    initial_states,
                    mode=resolved.rewrite_mode,
                    beam=resolved.beam,
                    step_counts=default_step_counts,
                )
            )
        )

    if resolved.rewrite_mode == "sequential_fixed":
        primitive_selection = run_phase(
            initial_states,
            mode="fixed",
            beam=replace(resolved.beam, beam_width=1, max_depth=0),
            step_counts={
                "initial": resolved.initial_optimization_steps,
                "proposal": 0,
                "final": 0,
            },
        )
        grammar = run_phase(
            list(primitive_selection.beam),
            mode="grammar_only",
            beam=resolved.beam,
            step_counts={
                "initial": 0,
                "proposal": resolved.proposal_optimization_steps,
                "final": resolved.final_optimization_steps,
            },
        )
        return with_initial_program_runtime(
            rerank_final(
                _combine_sequential_results(
                    primitive_selection,
                    grammar,
                    first_phase="primitive_selection",
                )
            )
        )

    total_depth = resolved.beam.max_depth
    requested = resolved.sequential_decomposition_depth
    decomposition_depth = (
        max(0, min(total_depth, int(requested)))
        if requested is not None
        else (max(1, total_depth // 4) if total_depth > 0 else 0)
    )
    grammar_depth = max(0, total_depth - decomposition_depth)
    decomposition = run_phase(
        initial_states,
        mode="decomposition_only",
        beam=replace(resolved.beam, max_depth=decomposition_depth),
        step_counts={
            "initial": resolved.initial_optimization_steps,
            "proposal": resolved.proposal_optimization_steps,
            "final": 0,
        },
    )
    grammar = run_phase(
        list(decomposition.beam),
        mode="grammar_only",
        beam=replace(resolved.beam, max_depth=grammar_depth),
        step_counts={
            "initial": 0,
            "proposal": resolved.proposal_optimization_steps,
            "final": resolved.final_optimization_steps,
        },
    )
    return with_initial_program_runtime(
        rerank_final(_combine_sequential_results(decomposition, grammar))
    )
