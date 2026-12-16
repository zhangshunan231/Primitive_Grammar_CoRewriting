from copy import deepcopy

from keyfret.experiments.metrics import symmetric_center_path_distance
from keyfret.program.nodes import instance_node, repeat_node
from keyfret.program.types import NodeType
from keyfret.rewrite.symmetry import generate_final_reflect_factorings
from keyfret.synthetic import make_flat_operator_program


def test_final_factoring_lifts_reflected_instance_pair():
    state = make_flat_operator_program(42, "reflect")

    candidates = generate_final_reflect_factorings(state)

    assert len(candidates) == 1
    factored = candidates[0]
    assert symmetric_center_path_distance(factored, state) < 1e-7
    assert len(factored.instances) == 1
    assert any(node.node_type is NodeType.REFLECT for node in factored.nodes.values())


def test_final_factoring_lifts_reflected_repeat_lanes():
    state = deepcopy(make_flat_operator_program(42, "reflect"))
    left = state.nodes["node_00"]
    right = state.nodes["node_01"]
    state.nodes["left_leaf"] = instance_node("left_leaf", left.params["instance_id"])
    state.nodes["right_leaf"] = instance_node("right_leaf", right.params["instance_id"])
    state.nodes["node_00"] = repeat_node(
        "node_00",
        "left_leaf",
        count=3,
        displacement=(0.0, 0.12),
    )
    state.nodes["node_01"] = repeat_node(
        "node_01",
        "right_leaf",
        count=3,
        displacement=(0.0, 0.12),
    )

    candidates = generate_final_reflect_factorings(state)

    assert len(candidates) == 1
    factored = candidates[0]
    assert symmetric_center_path_distance(factored, state) < 1e-7
    repeat = next(
        node for node in factored.nodes.values()
        if node.node_type is NodeType.REPEAT
    )
    unit = factored.nodes[repeat.children[0]]
    assert unit.node_type is NodeType.GROUP
    assert any(
        factored.nodes[child].node_type is NodeType.REFLECT
        for child in unit.children
    )
    assert len(factored.instances) == 1


def test_final_factoring_rejects_non_reflected_pair():
    state = make_flat_operator_program(42, "repeat")

    candidates = generate_final_reflect_factorings(state)

    assert candidates == []
