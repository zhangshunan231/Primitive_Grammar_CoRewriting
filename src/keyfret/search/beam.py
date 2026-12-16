"""Deterministic beam search over immutable program rewrites."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
import random
import time
from typing import Callable, Iterable

import numpy as np
import torch

from keyfret.program.canonicalize import (
    GRAMMAR_OPERATOR_TYPES,
    canonicalize_program,
    structural_signature,
)
from keyfret.program.types import NodeType, ProgramState
from keyfret.program.validation import validate_program
from keyfret.rewrite.base import RewriteError, RewriteProposal, apply_rewrite
from keyfret.search.proposal_ranker import PreRankConfig, pre_rank_and_cap
from keyfret.search.trace import SearchTrace


ProposalGenerator = Callable[[ProgramState], list[RewriteProposal]]
StateEvaluator = Callable[[ProgramState], ProgramState]
StateOptimizer = Callable[[ProgramState, str], ProgramState]
RewriteFunction = Callable[[ProgramState, RewriteProposal], ProgramState]


@dataclass(frozen=True)
class BeamSearchConfig:
    beam_width: int = 8
    max_depth: int = 20
    patience: int = 4
    min_gain: float = 1e-4
    max_nodes: int = 256
    seed: int = 42
    dominance_pruning: bool = True
    tabu_horizon: int = 2
    reserve_rewrite_lanes: bool = False
    procedural_lane_energy_margin: float = 0.015
    pre_rank: PreRankConfig = PreRankConfig()


@dataclass(frozen=True)
class BeamEntry:
    state_id: str
    state: ProgramState
    history: tuple[tuple[str, tuple[str, ...]], ...] = ()
    rewrite_families: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SearchStatistics:
    generated_proposals: int
    applied_proposals: int
    rejected_proposals: int
    deduplicated_states: int
    dominated_states: int
    peak_state_count: int
    final_depth: int
    termination_reason: str
    initial_program_runtime_seconds: float = 0.0
    initial_state_runtime_seconds: float = 0.0
    proposal_generation_runtime_seconds: float = 0.0
    rewrite_evaluation_runtime_seconds: float = 0.0
    beam_selection_runtime_seconds: float = 0.0
    final_state_runtime_seconds: float = 0.0
    final_rerank_runtime_seconds: float = 0.0


@dataclass(frozen=True)
class BeamSearchResult:
    best_state: ProgramState
    beam: tuple[ProgramState, ...]
    trace: SearchTrace
    statistics: SearchStatistics


def _energy(state: ProgramState) -> float:
    if state.energy is None or not isfinite(float(state.energy)):
        raise ValueError("a searched state must have a finite energy")
    return float(state.energy)


def _complexity(state: ProgramState) -> float:
    return float(state.loss_terms.get("complexity", float("inf")))


def _reconstruction(state: ProgramState) -> float:
    return float(state.loss_terms.get("reconstruction", _energy(state)))


def _grammar_signature(state: ProgramState) -> tuple[str, ...]:
    return tuple(
        sorted(
            node.node_type.value
            for node in state.nodes.values()
            if node.node_type in GRAMMAR_OPERATOR_TYPES
        )
    )


def _deduplicate(entries: Iterable[BeamEntry]) -> tuple[list[BeamEntry], int]:
    best: dict[str, BeamEntry] = {}
    total = 0
    for entry in entries:
        total += 1
        signature = entry.state.structural_signature or structural_signature(entry.state)
        incumbent = best.get(signature)
        if incumbent is None or (_energy(entry.state), entry.state_id) < (
            _energy(incumbent.state),
            incumbent.state_id,
        ):
            best[signature] = entry
    result = sorted(best.values(), key=lambda item: (_energy(item.state), item.state_id))
    return result, total - len(result)


def _dominance_prune(entries: list[BeamEntry]) -> tuple[list[BeamEntry], int]:
    """Keep the reconstruction/complexity Pareto frontier.

    Geometry regularization remains part of total energy, so the current
    minimum-energy state is explicitly retained even in a numerical tie.
    """

    if len(entries) < 2:
        return entries, 0
    best = min(entries, key=lambda item: (_energy(item.state), item.state_id))
    retained: list[BeamEntry] = []
    for candidate in entries:
        dominated = False
        candidate_grammar = _grammar_signature(candidate.state)
        for other in entries:
            if other is candidate:
                continue
            # Different grammars are alternative explanations, not merely
            # worse points on one reconstruction/complexity frontier.
            if _grammar_signature(other.state) != candidate_grammar:
                continue
            rec_better = _reconstruction(other.state) <= _reconstruction(candidate.state) + 1e-12
            comp_better = _complexity(other.state) <= _complexity(candidate.state) + 1e-12
            strict = (
                _reconstruction(other.state) < _reconstruction(candidate.state) - 1e-12
                or _complexity(other.state) < _complexity(candidate.state) - 1e-12
            )
            if rec_better and comp_better and strict:
                dominated = True
                break
        if not dominated or candidate is best:
            retained.append(candidate)
    retained.sort(key=lambda item: (_energy(item.state), item.state_id))
    return retained, len(entries) - len(retained)


_PROCEDURAL_OPERATOR_TYPES = (
    NodeType.CONNECT,
    NodeType.REPEAT,
    NodeType.REFLECT,
    NodeType.ROTATE_REPEAT,
    NodeType.NEST,
)


def _has_nested_procedural_relation(state: ProgramState) -> bool:
    """Return whether one procedural operator contains another."""

    for node in state.nodes.values():
        if node.node_type not in _PROCEDURAL_OPERATOR_TYPES:
            continue
        pending = list(node.children)
        visited: set[str] = set()
        while pending:
            child_id = pending.pop()
            if child_id in visited:
                continue
            visited.add(child_id)
            child = state.nodes.get(child_id)
            if child is None:
                continue
            if child.node_type in _PROCEDURAL_OPERATOR_TYPES:
                return True
            pending.extend(child.children)
    return False


def _procedural_support(state: ProgramState) -> float:
    support = 0.0
    for node in state.nodes.values():
        if node.node_type is NodeType.CONNECT:
            support += max(
                0.0,
                min(1.0, float(node.params.get("support_score", 0.0))),
            )
        elif node.node_type in (
            NodeType.REPEAT,
            NodeType.ROTATE_REPEAT,
            NodeType.NEST,
        ):
            support += max(1, int(node.params.get("count", 2)) - 1)
        elif node.node_type is NodeType.REFLECT:
            support += 1.0
    return support


def _select_diverse_beam(
    entries: list[BeamEntry],
    beam_width: int,
    *,
    reserve_rewrite_lanes: bool = False,
    procedural_lane_energy_margin: float = 0.015,
) -> list[BeamEntry]:
    """Keep low-energy states while reserving procedural grammar hypotheses."""

    ordered = sorted(entries, key=lambda item: (_energy(item.state), item.state_id))
    if len(ordered) <= beam_width:
        return ordered
    selected = [ordered[0]]
    selected_ids = {ordered[0].state_id}
    if beam_width == 1:
        return selected

    if reserve_rewrite_lanes:
        # Coupled search has a larger branching factor than a fixed-cover
        # ablation. Preserve half of the beam for fixed-cover-compatible
        # hypotheses so one locally attractive Split/Merge branch cannot
        # crowd every fixed-decomposition fallback out of the search.
        fixed_lane_count = max(1, beam_width // 2)
        fixed_entries = [
            entry
            for entry in ordered
            if "decomposition" not in entry.rewrite_families
        ][:fixed_lane_count]
        decomposition_entry = min(
            (
                entry
                for entry in ordered
                if "decomposition" in entry.rewrite_families
            ),
            key=lambda item: (_energy(item.state), item.state_id),
            default=None,
        )
        lane_representatives = (*fixed_entries, decomposition_entry)
        for representative in lane_representatives:
            if (
                representative is None
                or representative.state_id in selected_ids
            ):
                continue
            selected.append(representative)
            selected_ids.add(representative.state_id)
            if len(selected) >= beam_width:
                return sorted(
                    selected, key=lambda item: (_energy(item.state), item.state_id)
                )

    # A compound relation can explain evidence that neither constituent
    # operator can express alone. Among geometrically supported alternatives,
    # retain the hypothesis covering the most relation instances.
    nested_candidates = [
        entry
        for entry in ordered
        if _has_nested_procedural_relation(entry.state)
    ]
    nested = None
    if nested_candidates:
        best_nested_energy = min(
            _energy(entry.state) for entry in nested_candidates
        )
        supported_nested = [
            entry
            for entry in nested_candidates
            if _energy(entry.state)
            <= best_nested_energy + max(0.0, procedural_lane_energy_margin)
        ]
        nested = min(
            supported_nested,
            key=lambda item: (
                -_procedural_support(item.state),
                _energy(item.state),
                _complexity(item.state),
                item.state_id,
            ),
        )
    if nested is not None and nested.state_id not in selected_ids:
        selected.append(nested)
        selected_ids.add(nested.state_id)
        if len(selected) >= beam_width:
            return sorted(
                selected, key=lambda item: (_energy(item.state), item.state_id)
            )

    # First preserve the best hypothesis for each compact procedural operator.
    for node_type in _PROCEDURAL_OPERATOR_TYPES:
        matching = [
            entry
            for entry in ordered
            if any(node.node_type is node_type for node in entry.state.nodes.values())
        ]
        # Grammar slots preserve the strongest compression hypothesis even
        # when its geometry has not yet received final refinement.
        representative = min(
            matching,
            key=lambda item: (
                _complexity(item.state),
                _energy(item.state),
                item.state_id,
            ),
            default=None,
        )
        if representative is not None and representative.state_id not in selected_ids:
            selected.append(representative)
            selected_ids.add(representative.state_id)
            if len(selected) >= beam_width:
                return sorted(
                    selected, key=lambda item: (_energy(item.state), item.state_id)
                )

    # Then retain one representative of every remaining grammar signature.
    represented = {_grammar_signature(entry.state) for entry in selected}
    for entry in ordered:
        signature = _grammar_signature(entry.state)
        if entry.state_id in selected_ids or signature in represented:
            continue
        selected.append(entry)
        selected_ids.add(entry.state_id)
        represented.add(signature)
        if len(selected) >= beam_width:
            return sorted(
                selected, key=lambda item: (_energy(item.state), item.state_id)
            )

    for entry in ordered:
        if entry.state_id in selected_ids:
            continue
        selected.append(entry)
        if len(selected) >= beam_width:
            break
    return sorted(selected, key=lambda item: (_energy(item.state), item.state_id))


_INVERSE_REWRITES = {
    "split": "merge",
    "merge": "split",
    "tie": "untie",
    "untie": "tie",
}

_DECOMPOSITION_REWRITES = frozenset({"split", "merge"})


def _rewrite_family(rewrite_type: str) -> str:
    return (
        "decomposition"
        if rewrite_type in _DECOMPOSITION_REWRITES
        else "correspondence"
    )


def _rewrite_key(proposal: RewriteProposal) -> tuple[str, tuple[str, ...]]:
    return proposal.rewrite_type, tuple(sorted(proposal.target_ids))


def _is_tabu(entry: BeamEntry, proposal: RewriteProposal, horizon: int) -> bool:
    if horizon <= 0:
        return False
    current_type, current_targets = _rewrite_key(proposal)
    for previous_type, previous_targets in entry.history[-horizon:]:
        same_region = bool(set(current_targets) & set(previous_targets))
        if current_type == previous_type and current_targets == previous_targets:
            return True
        if _INVERSE_REWRITES.get(previous_type) == current_type and same_region:
            return True
    return False


class BeamSearch:
    def __init__(
        self,
        proposal_generator: ProposalGenerator,
        evaluator: StateEvaluator,
        *,
        config: BeamSearchConfig | None = None,
        optimizer: StateOptimizer | None = None,
        rewriter: RewriteFunction | None = None,
        proposal_evaluation_limit: int | None = None,
        reuse_terminal_score: bool = False,
    ) -> None:
        self.reuse_terminal_score = reuse_terminal_score
        self.proposal_generator = proposal_generator
        self.evaluator = evaluator
        self.config = config or BeamSearchConfig()
        self.optimizer = optimizer or (lambda state, mode: state)
        self.rewriter = rewriter or (lambda state, proposal: apply_rewrite(state, proposal))
        self.proposal_evaluation_limit = proposal_evaluation_limit
        if self.config.beam_width < 1:
            raise ValueError("beam_width must be positive")
        if self.config.max_depth < 0:
            raise ValueError("max_depth cannot be negative")
        if self.config.patience < 1:
            raise ValueError("patience must be positive")
        if self.proposal_evaluation_limit is not None and self.proposal_evaluation_limit < 0:
            raise ValueError("proposal evaluation limit must be nonnegative")

    def _prepare_state(self, state: ProgramState, mode: str) -> ProgramState:
        result = canonicalize_program(state)
        result = self.optimizer(result, mode)
        result = self.evaluator(result)
        errors = validate_program(result)
        if errors:
            raise ValueError("invalid searched state: " + "; ".join(errors))
        _energy(result)
        return result

    def run(self, initial_states: Iterable[ProgramState]) -> BeamSearchResult:
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        trace = SearchTrace()
        next_state_number = 0

        def entry_for(
            state: ProgramState,
            history: tuple[tuple[str, tuple[str, ...]], ...] = (),
            rewrite_families: frozenset[str] = frozenset(),
        ) -> BeamEntry:
            nonlocal next_state_number
            entry = BeamEntry(
                f"s_{next_state_number:06d}",
                state,
                history,
                rewrite_families,
            )
            next_state_number += 1
            return entry

        prepared = []
        initial_state_started = time.perf_counter()
        for index, state in enumerate(initial_states):
            scored = self._prepare_state(state, "initial")
            entry = entry_for(scored)
            prepared.append(entry)
            trace.append(
                "initial_state",
                index=index,
                state=entry.state_id,
                energy=_energy(scored),
                loss_terms=scored.loss_terms,
                signature=scored.structural_signature,
            )
        initial_state_runtime_seconds = time.perf_counter() - initial_state_started
        if not prepared:
            raise ValueError("beam search requires at least one initial state")
        beam, deduplicated = _deduplicate(prepared)
        # Preserve structurally distinct initialization hypotheses through the
        # first proposal round. A cover with a marginally worse current fit can
        # expose the only viable correspondence or grammar rewrite.
        dominated = 0
        beam = _select_diverse_beam(
            beam,
            self.config.beam_width,
            reserve_rewrite_lanes=self.config.reserve_rewrite_lanes,
            procedural_lane_energy_margin=(
                self.config.procedural_lane_energy_margin
            ),
        )
        best_energy = _energy(beam[0].state)
        generated = applied = rejected = 0
        total_deduplicated = deduplicated
        total_dominated = dominated
        peak_states = len(prepared)
        stale = 0
        termination_reason = "max_depth"
        final_depth = 0
        proposal_generation_runtime_seconds = 0.0
        proposal_evaluations = 0
        rewrite_evaluation_runtime_seconds = 0.0
        beam_selection_runtime_seconds = 0.0

        for depth in range(1, self.config.max_depth + 1):
            final_depth = depth
            children: list[BeamEntry] = []
            proposal_counts: dict[str, int] = {}
            for parent in beam:
                if self.proposal_evaluation_limit == proposal_evaluations:
                    break
                proposal_generation_started = time.perf_counter()
                raw = self.proposal_generator(parent.state)
                proposals = pre_rank_and_cap(raw, self.config.pre_rank)
                proposal_generation_runtime_seconds += (
                    time.perf_counter() - proposal_generation_started
                )
                generated += len(raw)
                for proposal in proposals:
                    if self.proposal_evaluation_limit == proposal_evaluations:
                        break
                    proposal_counts[proposal.rewrite_type] = (
                        proposal_counts.get(proposal.rewrite_type, 0) + 1
                    )
                    if _is_tabu(parent, proposal, self.config.tabu_horizon):
                        rejected += 1
                        trace.append(
                            "proposal",
                            iteration=depth,
                            parent_state=parent.state_id,
                            proposal=proposal.rewrite_type,
                            proposal_id=proposal.proposal_id,
                            targets=list(proposal.target_ids),
                            cheap_score=proposal.cheap_score,
                            energy_before=_energy(parent.state),
                            outcome="rejected",
                            reason="tabu",
                        )
                        continue
                    try:
                        rewrite_evaluation_started = time.perf_counter()
                        child = self.rewriter(parent.state, proposal)
                        if len(child.nodes) > self.config.max_nodes:
                            raise RewriteError("maximum node count exceeded")
                        proposal_evaluations += 1
                        child = self._prepare_state(child, "proposal")
                    except (ValueError, FloatingPointError, RuntimeError) as error:
                        rewrite_evaluation_runtime_seconds += (
                            time.perf_counter() - rewrite_evaluation_started
                        )
                        rejected += 1
                        trace.append(
                            "proposal",
                            iteration=depth,
                            parent_state=parent.state_id,
                            proposal=proposal.rewrite_type,
                            proposal_id=proposal.proposal_id,
                            targets=list(proposal.target_ids),
                            cheap_score=proposal.cheap_score,
                            energy_before=_energy(parent.state),
                            outcome="rejected",
                            reason=str(error),
                        )
                        continue
                    rewrite_evaluation_runtime_seconds += (
                        time.perf_counter() - rewrite_evaluation_started
                    )
                    applied += 1
                    history = (
                        parent.history + (_rewrite_key(proposal),)
                    )[-max(1, self.config.tabu_horizon) :]
                    child_entry = entry_for(
                        child,
                        history,
                        parent.rewrite_families
                        | frozenset({_rewrite_family(proposal.rewrite_type)}),
                    )
                    children.append(child_entry)
                    trace.append(
                        "proposal",
                        iteration=depth,
                        parent_state=parent.state_id,
                        child_state=child_entry.state_id,
                        proposal=proposal.rewrite_type,
                        proposal_id=proposal.proposal_id,
                        targets=list(proposal.target_ids),
                        cheap_score=proposal.cheap_score,
                        energy_before=_energy(parent.state),
                        energy_after=_energy(child),
                        loss_terms=child.loss_terms,
                        signature=child.structural_signature,
                        outcome="applied",
                    )

            if not children:
                termination_reason = (
                    "score_budget" if self.proposal_evaluation_limit == proposal_evaluations
                    else "no_valid_proposals"
                )
                trace.append(
                    "iteration",
                    iteration=depth,
                    proposal_counts=proposal_counts,
                    generated_children=0,
                    beam=[entry.state_id for entry in beam],
                    best_energy=best_energy,
                    termination_reason=termination_reason,
                )
                break
            beam_selection_started = time.perf_counter()
            peak_states = max(peak_states, len(beam) + len(children))
            candidate_pool, removed = _deduplicate([*beam, *children])
            total_deduplicated += removed
            removed_dominated = 0
            if self.config.dominance_pruning:
                candidate_pool, removed_dominated = _dominance_prune(candidate_pool)
                total_dominated += removed_dominated
            beam = _select_diverse_beam(
                candidate_pool,
                self.config.beam_width,
                reserve_rewrite_lanes=self.config.reserve_rewrite_lanes,
                procedural_lane_energy_margin=(
                    self.config.procedural_lane_energy_margin
                ),
            )
            current_best = _energy(beam[0].state)
            beam_selection_runtime_seconds += (
                time.perf_counter() - beam_selection_started
            )
            improved = current_best < best_energy - self.config.min_gain
            if improved:
                best_energy = current_best
                stale = 0
            else:
                stale += 1
            trace.append(
                "iteration",
                iteration=depth,
                proposal_counts=proposal_counts,
                generated_children=len(children),
                deduplicated=removed,
                dominated=removed_dominated,
                beam=[
                    {
                        "state": entry.state_id,
                        "energy": _energy(entry.state),
                        "signature": entry.state.structural_signature,
                        "rewrite_families": sorted(entry.rewrite_families),
                    }
                    for entry in beam
                ],
                best_energy=current_best,
                improved=improved,
                stale_iterations=stale,
            )
            if self.proposal_evaluation_limit == proposal_evaluations:
                termination_reason = "score_budget"
                break
            if stale >= self.config.patience:
                termination_reason = "patience"
                break
        else:
            final_depth = self.config.max_depth

        final_state_started = time.perf_counter()
        finalists: list[tuple[BeamEntry, ProgramState]] = []
        for entry in beam:
            optimized = entry.state if self.reuse_terminal_score else self._prepare_state(entry.state, "final")
            finalists.append(
                (
                    entry,
                    (
                        optimized
                        if _energy(optimized) <= _energy(entry.state) + 1e-12
                        else entry.state
                    ),
                )
            )
        best_entry, best_state = min(
            finalists,
            key=lambda item: (_energy(item[1]), item[0].state_id),
        )
        final_state_runtime_seconds = time.perf_counter() - final_state_started
        trace.append(
            "finished",
            termination_reason=termination_reason,
            final_depth=final_depth,
            best_state=best_entry.state_id,
            best_energy=_energy(best_state),
            signature=best_state.structural_signature,
        )
        return BeamSearchResult(
            best_state=best_state,
            beam=tuple(state for _, state in finalists),
            trace=trace,
            statistics=SearchStatistics(
                generated_proposals=generated,
                applied_proposals=applied,
                rejected_proposals=rejected,
                deduplicated_states=total_deduplicated,
                dominated_states=total_dominated,
                peak_state_count=peak_states,
                final_depth=final_depth,
                termination_reason=termination_reason,
                initial_state_runtime_seconds=initial_state_runtime_seconds,
                proposal_generation_runtime_seconds=(
                    proposal_generation_runtime_seconds
                ),
                rewrite_evaluation_runtime_seconds=(
                    rewrite_evaluation_runtime_seconds
                ),
                beam_selection_runtime_seconds=beam_selection_runtime_seconds,
                final_state_runtime_seconds=final_state_runtime_seconds,
            ),
        )
