from dataclasses import replace

from keyfret.program.types import NodeType, ProgramNode
from keyfret.program.validation import validate_program
from keyfret.synthetic import make_synthetic_program


def test_valid_synthetic_program_has_no_errors():
    assert validate_program(make_synthetic_program()) == []


def test_cycle_is_reported():
    state = make_synthetic_program()
    state.nodes["node_01"] = ProgramNode("node_01", NodeType.COMPOSE, ("root",))
    errors = validate_program(state)
    assert any("cycle detected" in error for error in errors)


def test_non_positive_length_is_reported():
    state = make_synthetic_program()
    prototype = state.prototypes["proto_meander_01"]
    state.prototypes[prototype.id] = replace(prototype, lengths=(0.0, *prototype.lengths[1:]))
    errors = validate_program(state)
    assert any("non-positive length" in error for error in errors)
