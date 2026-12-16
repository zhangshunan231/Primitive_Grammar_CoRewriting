from copy import deepcopy

from keyfret.experiments.metrics import symmetric_center_path_distance
from keyfret.program.canonicalize import canonicalize_program
from keyfret.program.nodes import compose_node, rotate_repeat_node
from keyfret.program.types import NodeType
from keyfret.rewrite.symmetry import generate_final_rotate_factorings
from keyfret.synthetic import make_flat_operator_program


def _partial_rotate_repeat():
    state = deepcopy(make_flat_operator_program(42, "rotate_repeat"))
    state.nodes["partial"] = rotate_repeat_node(
        "partial",
        "node_00",
        count=3,
        center=(0.5, 0.5),
        step_quarter_turns=1,
    )
    state.nodes["root"] = compose_node("root", ("partial", "node_03"))
    return canonicalize_program(state)


def test_final_rotate_factoring_absorbs_missing_fourth_turn():
    state = _partial_rotate_repeat()

    candidates = generate_final_rotate_factorings(state)

    assert len(candidates) == 1
    factored = candidates[0]
    assert symmetric_center_path_distance(factored, state) < 1e-7
    assert factored.nodes[factored.root_id].node_type is NodeType.ROTATE_REPEAT
    assert factored.nodes[factored.root_id].params["count"] == 4
    assert len(factored.instances) == 1


def test_final_rotate_factoring_rejects_unrelated_residual():
    state = _partial_rotate_repeat()
    residual_id = state.nodes["node_03"].params["instance_id"]
    residual = state.instances[residual_id]
    state.instances[residual_id] = type(residual)(
        residual.id,
        residual.prototype_id,
        type(residual.transform)(0.05, 0.05, 3),
        residual.source_support_ids,
    )

    assert generate_final_rotate_factorings(state) == []
