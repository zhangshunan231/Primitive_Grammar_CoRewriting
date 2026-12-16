from keyfret.program.serialization import program_from_dict, program_to_dict
from keyfret.synthetic import make_synthetic_program


def test_program_json_round_trip_is_stable():
    state = make_synthetic_program(42, "repeat")
    encoded = program_to_dict(state)
    decoded = program_from_dict(encoded)
    assert program_to_dict(decoded) == encoded


def test_specification_example_can_be_loaded():
    data = {
        "version": "0.1",
        "prototypes": {
            "proto_meander_01": {
                "directions": ["RIGHT", "DOWN", "LEFT", "DOWN", "RIGHT"],
                "lengths": [0.08, 0.04, 0.04, 0.04, 0.08],
                "stroke_width": 0.012,
            }
        },
        "instances": {
            "inst_01": {
                "prototype_id": "proto_meander_01",
                "transform": {"tx": 0.1, "ty": 0.35, "quarter_turns": 0, "reflected": False},
            }
        },
        "nodes": {
            "node_01": {"type": "instance", "instance_id": "inst_01"},
            "root": {"type": "repeat", "child": "node_01", "count": 8, "displacement": [0.1, 0.0]},
        },
        "root_id": "root",
    }
    state = program_from_dict(data)
    assert state.nodes["root"].params["count"] == 8
