"""Cheap deterministic proposal pre-ranking and category caps."""

from __future__ import annotations

from dataclasses import dataclass, replace

from keyfret.rewrite.base import RewriteProposal


DECOMPOSITION_TYPES = frozenset({"split", "merge"})
HIERARCHY_TYPES = frozenset({"group", "nest", "flatten"})


@dataclass(frozen=True)
class ProposalCaps:
    decomposition: int = 8
    correspondence: int = 16
    hierarchy: int = 0


@dataclass(frozen=True)
class PreRankConfig:
    relation_weight: float = 1.0
    support_weight: float = 0.5
    parameter_reduction_weight: float = 0.15
    risk_weight: float = 0.25
    caps: ProposalCaps = ProposalCaps()


def proposal_category(proposal: RewriteProposal) -> str:
    if proposal.rewrite_type in DECOMPOSITION_TYPES:
        return "decomposition"
    if proposal.rewrite_type in HIERARCHY_TYPES:
        return "hierarchy"
    return "correspondence"


def _expected_parameter_reduction(proposal: RewriteProposal) -> float:
    count = len(proposal.target_ids)
    if proposal.rewrite_type == "tie":
        return float(max(0, count - 1))
    if proposal.rewrite_type in {
        "repeat",
        "grid_repeat",
        "reflected_repeat",
    }:
        return float(max(0, 4 * (count - 1) - 2))
    if proposal.rewrite_type in {"reflect", "rotate"}:
        return 2.0
    if proposal.rewrite_type == "rotate_repeat":
        return float(max(0, 4 * (count - 1) - 2))
    if proposal.rewrite_type == "merge":
        return 1.0
    if proposal.rewrite_type in {"split", "untie"}:
        return -1.0
    return float(proposal.metadata.get("expected_parameter_reduction", 0.0))


def score_proposal(
    proposal: RewriteProposal, config: PreRankConfig | None = None
) -> RewriteProposal:
    resolved = config or PreRankConfig()
    relation = float(proposal.metadata.get("relation_confidence", proposal.cheap_score))
    support = float(proposal.metadata.get("support_gain", 0.0))
    reduction = _expected_parameter_reduction(proposal)
    tolerance = max(
        float(
            proposal.metadata.get(
                "geometry_tolerance", proposal.metadata.get("position_tolerance", 1.0)
            )
        ),
        1e-8,
    )
    risk = float(proposal.metadata.get("risk", 0.0))
    risk += max(0.0, float(proposal.metadata.get("fit_error", 0.0))) / tolerance
    score = (
        resolved.relation_weight * relation
        + resolved.support_weight * support
        + resolved.parameter_reduction_weight * reduction
        - resolved.risk_weight * risk
    )
    metadata = {
        **proposal.metadata,
        "pre_rank": {
            "relation": relation,
            "support_gain": support,
            "expected_parameter_reduction": reduction,
            "risk": risk,
        },
    }
    return replace(proposal, cheap_score=score, metadata=metadata)


def pre_rank_and_cap(
    proposals: list[RewriteProposal] | tuple[RewriteProposal, ...],
    config: PreRankConfig | None = None,
) -> list[RewriteProposal]:
    resolved = config or PreRankConfig()
    ranked = [score_proposal(proposal, resolved) for proposal in proposals]
    ranked.sort(key=lambda item: (-item.cheap_score, item.proposal_id))
    limits = {
        "decomposition": max(0, resolved.caps.decomposition),
        "correspondence": max(0, resolved.caps.correspondence),
        "hierarchy": max(0, resolved.caps.hierarchy),
    }
    counts = {category: 0 for category in limits}
    selected = []
    for proposal in ranked:
        category = proposal_category(proposal)
        if counts[category] >= limits[category]:
            continue
        selected.append(proposal)
        counts[category] += 1
    return selected
