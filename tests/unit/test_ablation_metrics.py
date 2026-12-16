from copy import deepcopy
from dataclasses import replace

from keyfret.experiments.metrics import (
    evaluate_program,
    get_expanded_operator_support,
    operator_metrics,
    operator_scope_f1,
)
from keyfret.program.executor import execute_program
from keyfret.program.types import NodeType, ProgramNode
from keyfret.rewrite.base import apply_rewrite
from keyfret.rewrite.m4_proposals import generate_m4_proposals
from keyfret.synthetic import make_flat_operator_program, make_synthetic_program


def test_identical_programs_have_perfect_external_metrics():
    state = make_synthetic_program(42, "repeat")
    metrics = evaluate_program(state, state)
    assert metrics["boundary_f1"] == 1.0
    assert metrics["prototype_f1"] == 1.0
    assert metrics["operator_f1"] == 1.0
    assert metrics["center_path_distance"] < 1e-12


def test_flat_and_procedural_programs_share_geometry_but_not_operator_score():
    flat = make_flat_operator_program(42, "repeat")
    proposal = next(
        proposal
        for proposal in generate_m4_proposals(flat, include_m3=False)
        if proposal.rewrite_type == "repeat"
    )
    procedural = apply_rewrite(flat, proposal)
    metrics = evaluate_program(flat, procedural)
    assert metrics["center_path_distance"] < 1e-8
    assert metrics["operator_f1"] == 0.0
    assert metrics["boundary_f1"] == 1.0


def test_prototype_f1_detects_independent_copies_of_one_shared_prototype():
    shared = make_flat_operator_program(42, "repeat")
    independent = deepcopy(shared)
    original = next(iter(independent.prototypes.values()))
    independent.prototypes = {}
    for index, (instance_id, instance) in enumerate(independent.instances.items()):
        prototype_id = f"independent_{index:02d}"
        independent.prototypes[prototype_id] = replace(original, id=prototype_id)
        independent.instances[instance_id] = replace(
            instance,
            prototype_id=prototype_id,
        )

    metrics = evaluate_program(independent, shared)

    assert metrics["boundary_f1"] == 1.0
    assert metrics["prototype_precision"] == 0.0
    assert metrics["prototype_recall"] == 0.0
    assert metrics["prototype_f1"] == 0.0


def test_operator_f1_rejects_correct_type_with_wrong_repeat_count():
    reference = make_synthetic_program(42, "repeat")
    predicted = deepcopy(reference)
    repeat = predicted.nodes[predicted.root_id]
    predicted.nodes[predicted.root_id] = replace(
        repeat,
        params={**repeat.params, "count": int(repeat.params["count"]) - 2},
    )

    metrics = operator_metrics(predicted, reference)

    assert metrics["operator_type_f1"] == 1.0
    assert metrics["operator_f1"] == 0.0


def test_operator_f1_accepts_one_missing_terminal_repeat():
    reference = make_synthetic_program(42, "repeat")
    predicted = deepcopy(reference)
    repeat = predicted.nodes[predicted.root_id]
    predicted.nodes[predicted.root_id] = replace(
        repeat,
        params={**repeat.params, "count": int(repeat.params["count"]) - 1},
    )

    metrics = operator_metrics(predicted, reference, count_tolerance=1)

    assert metrics["operator_f1"] == 1.0


def test_operator_f1_rejects_repeat_displacement_outside_tolerance():
    reference = make_synthetic_program(42, "repeat")
    predicted = deepcopy(reference)
    repeat = predicted.nodes[predicted.root_id]
    displacement = list(repeat.params["displacement"])
    displacement[0] += 0.02
    predicted.nodes[predicted.root_id] = replace(
        repeat,
        params={**repeat.params, "displacement": displacement},
    )

    metrics = operator_metrics(predicted, reference, parameter_tolerance=0.01)

    assert metrics["operator_type_f1"] == 1.0
    assert metrics["operator_f1"] == 0.0


def test_operator_f1_accepts_repeat_parameters_within_configured_tolerance():
    reference = make_synthetic_program(42, "repeat")
    predicted = deepcopy(reference)
    repeat = predicted.nodes[predicted.root_id]
    displacement = list(repeat.params["displacement"])
    displacement[0] += 0.005
    predicted.nodes[predicted.root_id] = replace(
        repeat,
        params={**repeat.params, "displacement": displacement},
    )

    metrics = operator_metrics(
        predicted,
        reference,
        parameter_tolerance=0.01,
    )

    assert metrics["operator_f1"] == 1.0


def test_operator_f1_rejects_same_repeat_parameters_in_wrong_region():
    reference = make_synthetic_program(42, "repeat")
    predicted = deepcopy(reference)
    leaf = predicted.nodes[predicted.nodes[predicted.root_id].children[0]]
    instance_id = leaf.params["instance_id"]
    instance = predicted.instances[instance_id]
    predicted.instances[instance_id] = replace(
        instance,
        transform=replace(instance.transform, ty=instance.transform.ty + 0.2),
    )

    metrics = operator_metrics(predicted, reference)

    assert metrics["operator_type_f1"] == 1.0
    assert metrics["operator_f1"] == 0.0


def test_operator_scope_f1_keeps_unmatched_predictions_in_denominator():
    score = operator_scope_f1(
        {0, 1, 2, 3, 4},
        {0, 1, 2, 3},
        {0: 0, 1: 1, 2: 2, 3: 3},
    )

    assert score == 8.0 / 9.0


def test_reflect_support_contains_source_and_mirrored_occurrences():
    state = make_synthetic_program(42, "reflect")
    reflect = state.nodes["right"]

    support = get_expanded_operator_support(
        state,
        execute_program(state),
        reflect,
    )

    assert support == {0, 1}


def test_connect_metric_rejects_wrong_endpoint_pair():
    reference = make_flat_operator_program(42, "repeat")
    reference.nodes["root"] = ProgramNode(
        "root",
        NodeType.CONNECT,
        ("node_00", "node_01"),
        {"endpoint_a": "end", "endpoint_b": "start"},
    )
    predicted = deepcopy(reference)
    reference_connect = next(
        node
        for node in reference.nodes.values()
        if node.node_type is NodeType.CONNECT
    )
    predicted_connect = next(
        node
        for node in predicted.nodes.values()
        if node.node_type is NodeType.CONNECT
    )
    reference_connect.params.update(endpoint_a="end", endpoint_b="start")
    predicted_connect.params.update(endpoint_a="start", endpoint_b="start")

    metrics = operator_metrics(predicted, reference)

    assert metrics["operator_f1"] == 0.0
