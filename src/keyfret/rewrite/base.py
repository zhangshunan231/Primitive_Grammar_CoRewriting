"""Common proposal, operator, validation, and trace mechanics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from keyfret.program.canonicalize import canonicalize_program, structural_signature
from keyfret.program.types import ProgramState
from keyfret.program.validation import ProgramValidationError, validate_program


@dataclass(frozen=True)
class RewriteProposal:
    proposal_id: str
    rewrite_type: str
    target_ids: tuple[str, ...]
    cheap_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class RewriteError(ValueError):
    pass


class RewriteOperator(ABC):
    rewrite_type: str

    def check_preconditions(self, state: ProgramState, proposal: RewriteProposal) -> bool:
        return not self.precondition_errors(state, proposal)

    @abstractmethod
    def precondition_errors(
        self, state: ProgramState, proposal: RewriteProposal
    ) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def apply(self, state: ProgramState, proposal: RewriteProposal) -> ProgramState:
        raise NotImplementedError

    def validate(self, state: ProgramState) -> list[str]:
        return validate_program(state)

    def _prepare(self, state: ProgramState) -> ProgramState:
        return deepcopy(state)

    def _finish(
        self,
        state: ProgramState,
        proposal: RewriteProposal,
        *,
        affected_ids: tuple[str, ...],
        details: dict[str, Any] | None = None,
    ) -> ProgramState:
        state.primitive_graph_version += 1
        state.search_depth += 1
        state.parent_state_id = state.structural_signature
        state.energy = None
        state.loss_terms = {}
        state.structural_signature = None
        state.rewrite_record = {
            "proposal_id": proposal.proposal_id,
            "rewrite_type": self.rewrite_type,
            "target_ids": list(proposal.target_ids),
            "cheap_score": proposal.cheap_score,
            "affected_ids": list(affected_ids),
            "relation_update": "local_invalidated",
            **(details or {}),
        }
        return state


def default_operators() -> dict[str, RewriteOperator]:
    # Local imports avoid cycles between the framework and concrete operators.
    from keyfret.rewrite.connect import ConnectOperator
    from keyfret.rewrite.prototype import ReassignmentOperator, TieOperator, UntieOperator
    from keyfret.rewrite.repeat import GridRepeatOperator, RepeatOperator
    from keyfret.rewrite.repeat_extension import ExtendRepeatOperator
    from keyfret.rewrite.split_merge import MergeOperator, SplitOperator
    from keyfret.rewrite.symmetry import (
        ReflectOperator,
        ReflectedRepeatOperator,
        RotateOperator,
        RotateRepeatOperator,
    )

    operators: list[RewriteOperator] = [
        SplitOperator(),
        MergeOperator(),
        TieOperator(),
        UntieOperator(),
        ReassignmentOperator(),
        ConnectOperator(),
        RepeatOperator(),
        ExtendRepeatOperator(),
        GridRepeatOperator(),
        ReflectOperator(),
        ReflectedRepeatOperator(),
        RotateOperator(),
        RotateRepeatOperator(),
    ]
    return {operator.rewrite_type: operator for operator in operators}


def apply_rewrite(
    state: ProgramState,
    proposal: RewriteProposal,
    *,
    operators: dict[str, RewriteOperator] | None = None,
    canonicalize: bool = True,
) -> ProgramState:
    """Apply one checked rewrite and return a new, validated state."""

    registry = operators or default_operators()
    if proposal.rewrite_type not in registry:
        raise RewriteError(f"unknown rewrite type {proposal.rewrite_type!r}")
    operator = registry[proposal.rewrite_type]
    errors = operator.precondition_errors(state, proposal)
    if errors:
        raise RewriteError(
            f"{proposal.rewrite_type} preconditions failed: " + "; ".join(errors)
        )
    parent_signature = state.structural_signature or structural_signature(state)
    child = operator.apply(state, proposal)
    child.parent_state_id = parent_signature
    validation_errors = operator.validate(child)
    if validation_errors:
        raise ProgramValidationError(validation_errors)
    if canonicalize:
        child = canonicalize_program(child)
    return child
