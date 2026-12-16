from copy import deepcopy
from dataclasses import replace

from keyfret.program.canonicalize import (
    canonicalize_program,
    count_operators,
    structural_signature,
)
from keyfret.program.nodes import compose_node, instance_node, transform_node
from keyfret.program.types import ProgramNode, NodeType
from keyfret.synthetic import make_flat_operator_program, make_synthetic_program


def test_canonicalization_flattens_compose_and_removes_orphans():
    state = make_synthetic_program(42, "reflect")
    # Wrap the existing root in nested unary Compose nodes and leave an orphan.
    old_root = state.nodes["root"]
    state.nodes["inner"] = replace(old_root, id="inner")
    state.nodes["wrapper"] = compose_node("wrapper", ("inner",))
    state.nodes["root"] = compose_node("root", ("wrapper",))
    state.nodes["orphan"] = instance_node("orphan", "inst_left")

    canonical = canonicalize_program(state)
    assert canonical.nodes["root"].node_type is NodeType.COMPOSE
    assert len(canonical.nodes["root"].children) == 2
    assert "wrapper" not in canonical.nodes
    assert "inner" not in canonical.nodes
    assert "orphan" not in canonical.nodes
    assert canonical.structural_signature == structural_signature(canonical)


def test_consecutive_transforms_are_composed():
    state = make_synthetic_program(42, "repeat")
    state.nodes["inner_transform"] = transform_node(
        "inner_transform", "node_01", translation=(0.1, 0.0), quarter_turns=1
    )
    state.nodes["outer_transform"] = transform_node(
        "outer_transform", "inner_transform", translation=(0.0, 0.2), reflected=True
    )
    state.nodes["root"] = ProgramNode(
        "root", NodeType.REPEAT, ("outer_transform",), dict(state.nodes["root"].params)
    )
    canonical = canonicalize_program(state)
    child = canonical.nodes[canonical.nodes["root"].children[0]]
    assert child.node_type is NodeType.TRANSFORM
    assert canonical.nodes[child.children[0]].node_type is NodeType.INSTANCE


def test_structural_signature_encodes_prototype_sharing_without_using_ids():
    shared = make_flat_operator_program(42, "repeat")
    independent = deepcopy(shared)
    independent.prototypes = {}
    for index, instance_id in enumerate(sorted(independent.instances)):
        original = shared.prototypes[shared.instances[instance_id].prototype_id]
        prototype_id = f"independent_{index}"
        independent.prototypes[prototype_id] = replace(original, id=prototype_id)
        independent.instances[instance_id] = replace(
            independent.instances[instance_id], prototype_id=prototype_id
        )

    renamed = deepcopy(shared)
    prototype = next(iter(renamed.prototypes.values()))
    renamed.prototypes = {"renamed": replace(prototype, id="renamed")}
    renamed.instances = {
        instance_id: replace(instance, prototype_id="renamed")
        for instance_id, instance in renamed.instances.items()
    }

    assert structural_signature(shared) != structural_signature(independent)
    assert structural_signature(shared) == structural_signature(renamed)


def test_operator_count_excludes_structural_compose_containers():
    flat = make_flat_operator_program(42, "repeat")
    repeated = make_synthetic_program(42, "repeat")
    reflected = make_synthetic_program(42, "reflect")

    assert count_operators(flat) == 0
    assert count_operators(repeated) == 1
    assert count_operators(reflected) == 1
