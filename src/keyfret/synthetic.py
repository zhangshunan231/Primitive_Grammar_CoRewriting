"""Deterministic M0 synthetic programs with exact ground-truth structure."""

from __future__ import annotations

import random

from keyfret.program.nodes import compose_node, instance_node, reflect_node, repeat_node, rotate_repeat_node
from keyfret.program.types import (
    AxisDirection,
    InstanceTransform,
    PathPrototype,
    PrimitiveInstance,
    ProgramState,
)


def _prototype(rng: random.Random, prototype_id: str = "proto_meander_01") -> PathPrototype:
    horizontal = rng.uniform(0.055, 0.075)
    vertical = rng.uniform(0.035, 0.05)
    return PathPrototype(
        id=prototype_id,
        directions=(
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.DOWN,
            AxisDirection.RIGHT,
        ),
        lengths=(horizontal, vertical, horizontal * 0.55, vertical, horizontal),
        stroke_width=rng.uniform(0.008, 0.014),
        parameter_groups={"lengths.1": "shared_step", "lengths.3": "shared_step"},
    )


def make_synthetic_program(seed: int = 42, variant: str = "repeat") -> ProgramState:
    """Create a compact executable program for one of the M0 operators."""

    rng = random.Random(seed)
    prototype = _prototype(rng)
    prototypes = {prototype.id: prototype}

    if variant == "repeat":
        instance = PrimitiveInstance(
            "inst_01", prototype.id, InstanceTransform(tx=0.08, ty=0.36)
        )
        nodes = {
            "node_01": instance_node("node_01", instance.id),
            "root": repeat_node("root", "node_01", count=4, displacement=(0.22, 0.0)),
        }
        instances = {instance.id: instance}
    elif variant == "reflect":
        left = PrimitiveInstance(
            "inst_left", prototype.id, InstanceTransform(tx=0.12, ty=0.34)
        )
        right_source = PrimitiveInstance(
            "inst_right_source", prototype.id, InstanceTransform(tx=0.12, ty=0.34)
        )
        nodes = {
            "left": instance_node("left", left.id),
            "right_source": instance_node("right_source", right_source.id),
            "right": reflect_node("right", "right_source", axis="vertical", value=0.5),
            "root": compose_node("root", ("left", "right")),
        }
        instances = {left.id: left, right_source.id: right_source}
    elif variant == "rotate_repeat":
        instance = PrimitiveInstance(
            "inst_01", prototype.id, InstanceTransform(tx=0.5, ty=0.16)
        )
        nodes = {
            "node_01": instance_node("node_01", instance.id),
            "root": rotate_repeat_node(
                "root",
                "node_01",
                count=4,
                center=(0.5, 0.5),
                step_quarter_turns=1,
            ),
        }
        instances = {instance.id: instance}
    else:
        raise ValueError(f"unknown synthetic variant {variant!r}")

    return ProgramState(
        prototypes=prototypes,
        instances=instances,
        nodes=nodes,
        root_id="root",
        active_cover_ids=set(instances),
    )


def make_flat_operator_program(seed: int = 42, variant: str = "repeat") -> ProgramState:
    """Create an expanded flat program whose M4 operator must be recovered."""

    rng = random.Random(seed)
    prototype = _prototype(rng)
    prototypes = {prototype.id: prototype}
    instances: dict[str, PrimitiveInstance] = {}
    nodes = {}
    if variant == "repeat":
        transforms = [InstanceTransform(0.08 + index * 0.22, 0.36) for index in range(4)]
    elif variant == "reflect":
        transforms = [
            InstanceTransform(0.12, 0.34),
            InstanceTransform(0.88, 0.34, reflected=True),
        ]
    elif variant == "rotate_repeat":
        transforms = [
            InstanceTransform(0.5, 0.16, 0),
            InstanceTransform(0.84, 0.5, 1),
            InstanceTransform(0.5, 0.84, 2),
            InstanceTransform(0.16, 0.5, 3),
        ]
    else:
        raise ValueError(f"unknown flat operator variant {variant!r}")
    for index, transform in enumerate(transforms):
        instance_id = f"inst_{index:02d}"
        node_id = f"node_{index:02d}"
        instances[instance_id] = PrimitiveInstance(
            instance_id, prototype.id, transform
        )
        nodes[node_id] = instance_node(node_id, instance_id)
    nodes["root"] = compose_node("root", tuple(f"node_{index:02d}" for index in range(len(transforms))))
    return ProgramState(
        prototypes=prototypes,
        instances=instances,
        nodes=nodes,
        root_id="root",
        active_cover_ids=set(instances),
    )
