"""Reproducible synthetic dataset generation with exact program annotations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import shutil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from keyfret.program.executor import execute_program, prototype_points
from keyfret.program.nodes import (
    compose_node,
    instance_node,
    reflect_node,
    repeat_node,
    rotate_repeat_node,
)
from keyfret.program.serialization import save_program
from keyfret.program.types import (
    AxisDirection,
    InstanceTransform,
    NodeType,
    PathPrototype,
    PrimitiveInstance,
    ProgramNode,
    ProgramState,
)
from keyfret.program.validation import validate_program
from keyfret.render.rasterizer import render_hard
from keyfret.visualize.svg import save_svg


PILOT_FAMILY_SCHEDULE = (
    "continuous_meander",
    "hook_meander",
    "continuous_framed_band",
    "mirrored_meander_band",
    "interlocking_band",
    "spiral_band",
    "continuous_meander",
    "hook_meander",
    "continuous_framed_band",
    "alternating_band",
    "mirrored_meander_band",
    "interlocking_band",
    "framed_band",
    "spiral_band",
    "continuous_meander",
    "hook_meander",
    "continuous_framed_band",
    "spiral_grid",
    "rotational_quartet",
    "mirrored_meander_band",
    "connected_modules",
    "interlocking_band",
    "connected_modules",
    "continuous_framed_band",
    "alternating_band",
    "hook_meander",
    "framed_band",
    "spiral_grid",
    "rotational_quartet",
    "continuous_meander",
    "hook_meander",
    "mirrored_meander_band",
    "continuous_framed_band",
)

SIMPLE_MAIN_FAMILY_COUNTS = {
    "continuous_meander": 24,
    "hook_meander": 20,
    "spiral_band": 18,
    "alternating_band": 14,
    "repeated_connected_band": 12,
    "mirrored_meander_band": 6,
    "spiral_grid": 3,
    "rotational_quartet": 3,
}


STRATIFIED_COREWRITE_COUNTS = {
    "explicit": {
        "spiral_band": 20,
        "spaced_hook_band": 20,
    },
    "ambiguous": {
        "continuous_meander": 14,
        "hook_meander": 12,
        "repeated_connected_band": 8,
        "interlocking_band": 6,
    },
    "compound": {
        "alternating_band": 4,
        "mirrored_meander_band": 4,
        "spiral_grid": 4,
        "rotational_quartet": 8,
    },
}


STRATIFIED_REQUIRED_REWRITES = {
    "continuous_meander": ("split",),
    "hook_meander": ("split",),
    "repeated_connected_band": ("merge",),
    "interlocking_band": ("split", "merge"),
}


STRATIFIED_DECOMPOSITION_RATIONALE = {
    "explicit": "Visible gaps or isolated instances expose the reference unit boundaries.",
    "ambiguous": (
        "Continuous or interlocking strokes admit locally plausible path covers; "
        "grammar evidence is intended to revise the selected boundaries."
    ),
    "compound": (
        "The sample combines reusable units through reflection, rotation, or "
        "nested repetition while keeping the image clean."
    ),
}


def _prototype(rng: random.Random, prototype_id: str) -> PathPrototype:
    direction_templates = (
        (
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.DOWN,
            AxisDirection.RIGHT,
        ),
        (
            AxisDirection.DOWN,
            AxisDirection.RIGHT,
            AxisDirection.UP,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
        ),
        (
            AxisDirection.RIGHT,
            AxisDirection.UP,
            AxisDirection.LEFT,
            AxisDirection.UP,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
        ),
        (
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.UP,
            AxisDirection.LEFT,
            AxisDirection.DOWN,
            AxisDirection.RIGHT,
        ),
    )
    directions = rng.choice(direction_templates)
    lengths = [rng.uniform(0.065, 0.13) for _ in directions]
    parameter_groups: dict[str, str] = {}
    if len(lengths) >= 4:
        lengths[3] = lengths[1]
        parameter_groups = {
            "lengths.1": f"{prototype_id}_shared_step",
            "lengths.3": f"{prototype_id}_shared_step",
        }
    double_line_spacing = rng.uniform(0.022, 0.034) if rng.random() < 0.3 else None
    return PathPrototype(
        id=prototype_id,
        directions=directions,
        lengths=tuple(lengths),
        stroke_width=rng.uniform(0.009, 0.015),
        double_line_spacing=double_line_spacing,
        attachment_indices=(0, len(directions)),
        parameter_groups=parameter_groups,
    )


def _base_state(
    prototypes: dict[str, PathPrototype],
    instances: dict[str, PrimitiveInstance],
    nodes: dict[str, ProgramNode],
) -> ProgramState:
    return ProgramState(
        prototypes=prototypes,
        instances=instances,
        nodes=nodes,
        root_id="root",
        active_cover_ids=set(instances),
    )


def _make_independent(rng: random.Random) -> ProgramState:
    count = rng.choice((2, 3))
    prototypes: dict[str, PathPrototype] = {}
    instances: dict[str, PrimitiveInstance] = {}
    nodes: dict[str, ProgramNode] = {}
    children = []
    for index in range(count):
        prototype = _prototype(rng, f"proto_{index:02d}")
        instance_id = f"inst_{index:02d}"
        node_id = f"node_{index:02d}"
        prototypes[prototype.id] = prototype
        instances[instance_id] = PrimitiveInstance(
            instance_id,
            prototype.id,
            InstanceTransform(
                tx=0.15 + index * 0.28,
                ty=0.25 + 0.16 * (index % 2),
                quarter_turns=rng.randrange(4),
            ),
        )
        nodes[node_id] = instance_node(node_id, instance_id)
        children.append(node_id)
    nodes["root"] = compose_node("root", children)
    return _base_state(prototypes, instances, nodes)


def _make_connected(rng: random.Random) -> ProgramState:
    first = _prototype(rng, "proto_00")
    second = _prototype(rng, "proto_01")
    first_points = prototype_points(
        _base_state(
            {first.id: first},
            {"tmp": PrimitiveInstance("tmp", first.id, InstanceTransform(0.0, 0.0))},
            {"root": instance_node("root", "tmp")},
        ),
        first.id,
    )
    endpoint = first_points[-1]
    instances = {
        "inst_00": PrimitiveInstance(
            "inst_00", first.id, InstanceTransform(tx=0.26, ty=0.34)
        ),
        "inst_01": PrimitiveInstance(
            "inst_01",
            second.id,
            InstanceTransform(tx=0.26 + endpoint.x, ty=0.34 + endpoint.y),
        ),
    }
    nodes = {
        "node_00": instance_node("node_00", "inst_00"),
        "node_01": instance_node("node_01", "inst_01"),
        "root": ProgramNode("root", NodeType.CONNECT, ("node_00", "node_01")),
    }
    return _base_state({first.id: first, second.id: second}, instances, nodes)


def _make_repeat(rng: random.Random) -> ProgramState:
    prototype = _prototype(rng, "proto_00")
    count = rng.choice((3, 4, 5))
    horizontal = rng.random() < 0.75
    displacement = (
        (rng.uniform(0.17, 0.23), 0.0)
        if horizontal
        else (0.0, rng.uniform(0.16, 0.22))
    )
    instance = PrimitiveInstance(
        "inst_00",
        prototype.id,
        InstanceTransform(tx=0.12, ty=0.34, quarter_turns=rng.randrange(2)),
    )
    nodes = {
        "node_00": instance_node("node_00", instance.id),
        "root": repeat_node(
            "root", "node_00", count=count, displacement=displacement
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _make_reflect(rng: random.Random) -> ProgramState:
    prototype = _prototype(rng, "proto_00")
    horizontal_axis = rng.random() < 0.35
    axis = "horizontal" if horizontal_axis else "vertical"
    value = 0.5
    transform = InstanceTransform(
        tx=0.18 if not horizontal_axis else 0.34,
        ty=0.2 if horizontal_axis else 0.34,
        quarter_turns=rng.randrange(2),
    )
    instances = {
        "inst_original": PrimitiveInstance("inst_original", prototype.id, transform),
        "inst_reflected": PrimitiveInstance("inst_reflected", prototype.id, transform),
    }
    nodes = {
        "original": instance_node("original", "inst_original"),
        "reflection_source": instance_node("reflection_source", "inst_reflected"),
        "reflected": reflect_node(
            "reflected", "reflection_source", axis=axis, value=value
        ),
        "root": compose_node("root", ("original", "reflected")),
    }
    return _base_state({prototype.id: prototype}, instances, nodes)


def _make_rotate_repeat(rng: random.Random) -> ProgramState:
    prototype = _prototype(rng, "proto_00")
    instance = PrimitiveInstance(
        "inst_00",
        prototype.id,
        InstanceTransform(tx=0.48, ty=0.16, quarter_turns=rng.randrange(2)),
    )
    nodes = {
        "node_00": instance_node("node_00", instance.id),
        "root": rotate_repeat_node(
            "root",
            "node_00",
            count=rng.choice((3, 4)),
            center=(0.5, 0.5),
            step_quarter_turns=1,
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _make_repeat_reflect(rng: random.Random) -> ProgramState:
    prototype = _prototype(rng, "proto_00")
    transform = InstanceTransform(tx=0.12, ty=0.24)
    instances = {
        "inst_original": PrimitiveInstance("inst_original", prototype.id, transform),
        "inst_reflected": PrimitiveInstance("inst_reflected", prototype.id, transform),
    }
    displacement = (rng.uniform(0.19, 0.24), 0.0)
    count = rng.choice((3, 4))
    nodes = {
        "original_source": instance_node("original_source", "inst_original"),
        "original_repeat": repeat_node(
            "original_repeat",
            "original_source",
            count=count,
            displacement=displacement,
        ),
        "reflection_source": instance_node("reflection_source", "inst_reflected"),
        "reflected_repeat": repeat_node(
            "reflected_repeat",
            "reflection_source",
            count=count,
            displacement=displacement,
        ),
        "reflected": reflect_node(
            "reflected", "reflected_repeat", axis="horizontal", value=0.5
        ),
        "root": compose_node("root", ("original_repeat", "reflected")),
    }
    return _base_state({prototype.id: prototype}, instances, nodes)


def _make_repeat_rotate(rng: random.Random) -> ProgramState:
    prototype = _prototype(rng, "proto_00")
    instance = PrimitiveInstance(
        "inst_00", prototype.id, InstanceTransform(tx=0.42, ty=0.18)
    )
    nodes = {
        "node_00": instance_node("node_00", instance.id),
        "repeat": repeat_node(
            "repeat",
            "node_00",
            count=2,
            displacement=(rng.uniform(0.10, 0.15), 0.0),
        ),
        "root": rotate_repeat_node(
            "root",
            "repeat",
            count=4,
            center=(0.5, 0.5),
            step_quarter_turns=1,
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _reference_prototype(
    rng: random.Random,
    prototype_id: str,
    directions: tuple[AxisDirection, ...],
    lengths: tuple[float, ...],
    *,
    stroke_scale: float = 1.0,
) -> PathPrototype:
    # Traditional key-fret designs are organized on a discrete construction
    # grid.  Use a small set of global scales instead of independently sampled
    # floating-point lengths so turns retain deliberate proportions.
    length_scale = rng.choice((0.92, 1.00, 1.08))
    scaled_lengths = tuple(value * length_scale for value in lengths)
    return PathPrototype(
        id=prototype_id,
        directions=directions,
        lengths=scaled_lengths,
        stroke_width=rng.choice((0.105, 0.120, 0.135)) * stroke_scale,
        attachment_indices=(0, len(directions)),
    )


def _square_spiral_prototype(
    rng: random.Random, prototype_id: str = "proto_spiral"
) -> PathPrototype:
    inset = rng.choice((0.20, 0.22, 0.24))
    return _reference_prototype(
        rng,
        prototype_id,
        (
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.UP,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.UP,
        ),
        (
            1.0,
            1.0,
            1.0 - inset,
            1.0 - inset,
            1.0 - 2.0 * inset,
            1.0 - 2.0 * inset,
            1.0 - 3.0 * inset,
            max(0.16, 1.0 - 3.0 * inset),
        ),
    )


def _continuous_meander_prototype(
    rng: random.Random, prototype_id: str = "proto_meander"
) -> PathPrototype:
    shoulder = rng.choice((0.72, 0.76, 0.80))
    inner = rng.choice((0.48, 0.52, 0.56))
    hook = rng.choice((0.23, 0.27, 0.31))
    terminal_vertical = 1.0 - shoulder + inner - hook
    terminal_horizontal = shoulder - inner + hook
    return _reference_prototype(
        rng,
        prototype_id,
        (
            AxisDirection.UP,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.UP,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.DOWN,
            AxisDirection.RIGHT,
        ),
        (
            1.0,
            1.0,
            shoulder,
            shoulder,
            inner,
            inner,
            hook,
            hook,
            terminal_vertical,
            terminal_horizontal,
        ),
    )


def _hook_meander_prototype(
    rng: random.Random, prototype_id: str = "proto_hook"
) -> PathPrototype:
    first_horizontal = rng.choice((0.78, 0.82, 0.86))
    first_inset = rng.choice((0.32, 0.36, 0.40))
    second_inset = rng.choice((0.23, 0.27, 0.31))
    terminal_horizontal = (
        1.0 - first_horizontal + first_inset + second_inset
    )
    first_drop = rng.choice((0.54, 0.58, 0.62))
    inner_rise = rng.choice((0.27, 0.31, 0.35))
    terminal_drop = rng.choice((0.14, 0.18, 0.22))
    second_drop = 1.0 - first_drop + inner_rise - terminal_drop
    return _reference_prototype(
        rng,
        prototype_id,
        (
            AxisDirection.UP,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
            AxisDirection.LEFT,
            AxisDirection.UP,
            AxisDirection.LEFT,
            AxisDirection.DOWN,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
        ),
        (
            1.0,
            first_horizontal,
            first_drop,
            first_inset,
            inner_rise,
            second_inset,
            second_drop,
            terminal_horizontal,
            terminal_drop,
        ),
        stroke_scale=1.08,
    )


def _make_spiral_band(rng: random.Random) -> ProgramState:
    prototype = _square_spiral_prototype(rng)
    count = rng.choice((4, 5, 6, 7))
    step = rng.uniform(1.08, 1.20)
    instance = PrimitiveInstance(
        "inst_spiral", prototype.id, InstanceTransform(0.0, 0.0)
    )
    nodes = {
        "unit": instance_node("unit", instance.id),
        "root": repeat_node(
            "root", "unit", count=count, displacement=(step, 0.0)
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _make_continuous_meander(rng: random.Random) -> ProgramState:
    prototype = _continuous_meander_prototype(rng)
    count = rng.choice((4, 5, 6, 7))
    step = prototype.lengths[1]
    instance = PrimitiveInstance(
        "inst_meander", prototype.id, InstanceTransform(0.0, 0.0)
    )
    nodes = {
        "unit": instance_node("unit", instance.id),
        "root": repeat_node(
            "root", "unit", count=count, displacement=(step, 0.0)
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _make_hook_meander(rng: random.Random) -> ProgramState:
    prototype = _hook_meander_prototype(rng)
    count = rng.choice((5, 6, 7, 8))
    step = sum(
        direction.vector[0] * length
        for direction, length in zip(prototype.directions, prototype.lengths)
    )
    instance = PrimitiveInstance(
        "inst_hook", prototype.id, InstanceTransform(0.0, 0.0)
    )
    nodes = {
        "unit": instance_node("unit", instance.id),
        "root": repeat_node(
            "root", "unit", count=count, displacement=(step, 0.0)
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _make_spaced_hook_band(rng: random.Random) -> ProgramState:
    """Repeat hook motifs with a visible gap so boundaries are explicit."""

    prototype = _hook_meander_prototype(rng)
    count = rng.choice((4, 5, 6))
    extent = sum(
        direction.vector[0] * length
        for direction, length in zip(prototype.directions, prototype.lengths)
    )
    gap = rng.choice((0.18, 0.22, 0.26)) * max(abs(extent), 0.5)
    step = extent + gap
    instance = PrimitiveInstance(
        "inst_hook", prototype.id, InstanceTransform(0.0, 0.0)
    )
    nodes = {
        "unit": instance_node("unit", instance.id),
        "root": repeat_node(
            "root", "unit", count=count, displacement=(step, 0.0)
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _make_connected_modules(rng: random.Random) -> ProgramState:
    """Connect two distinct grid-derived modules at a shared endpoint."""

    first = _hook_meander_prototype(rng, "proto_hook")
    second = _continuous_meander_prototype(rng, "proto_meander")
    endpoint_x = sum(
        direction.vector[0] * length
        for direction, length in zip(first.directions, first.lengths)
    )
    endpoint_y = sum(
        direction.vector[1] * length
        for direction, length in zip(first.directions, first.lengths)
    )
    instances = {
        "inst_hook": PrimitiveInstance(
            "inst_hook", first.id, InstanceTransform(0.0, 0.0)
        ),
        "inst_meander": PrimitiveInstance(
            "inst_meander",
            second.id,
            InstanceTransform(endpoint_x, endpoint_y),
        ),
    }
    nodes = {
        "hook": instance_node("hook", "inst_hook"),
        "meander": instance_node("meander", "inst_meander"),
        "root": ProgramNode(
            "root",
            NodeType.CONNECT,
            ("hook", "meander"),
            {"endpoint_a": "end", "endpoint_b": "start"},
        ),
    }
    return _base_state(
        {first.id: first, second.id: second},
        instances,
        nodes,
    )


def _make_repeated_connected_band(rng: random.Random) -> ProgramState:
    """Repeat a regular two-part connected unit instead of an isolated pair."""

    upper = _reference_prototype(
        rng,
        "proto_upper",
        (
            AxisDirection.UP,
            AxisDirection.RIGHT,
            AxisDirection.DOWN,
        ),
        (0.58, 0.80, 0.58),
    )
    lower = _reference_prototype(
        rng,
        "proto_lower",
        (
            AxisDirection.DOWN,
            AxisDirection.RIGHT,
            AxisDirection.UP,
        ),
        (0.58, 0.80, 0.58),
    )
    upper_width = sum(
        direction.vector[0] * length
        for direction, length in zip(upper.directions, upper.lengths)
    )
    lower_width = sum(
        direction.vector[0] * length
        for direction, length in zip(lower.directions, lower.lengths)
    )
    instances = {
        "inst_upper": PrimitiveInstance(
            "inst_upper", upper.id, InstanceTransform(0.0, 0.0)
        ),
        "inst_lower": PrimitiveInstance(
            "inst_lower",
            lower.id,
            InstanceTransform(upper_width, 0.0),
        ),
    }
    nodes = {
        "upper": instance_node("upper", "inst_upper"),
        "lower": instance_node("lower", "inst_lower"),
        "connected_unit": ProgramNode(
            "connected_unit",
            NodeType.CONNECT,
            ("upper", "lower"),
            {"endpoint_a": "end", "endpoint_b": "start"},
        ),
        "root": repeat_node(
            "root",
            "connected_unit",
            count=rng.choice((3, 4)),
            displacement=(upper_width + lower_width, 0.0),
        ),
    }
    return _base_state(
        {upper.id: upper, lower.id: lower},
        instances,
        nodes,
    )


def _make_alternating_band(rng: random.Random) -> ProgramState:
    prototype = _square_spiral_prototype(rng)
    pair_step = rng.uniform(2.28, 2.44)
    instances = {
        "inst_left": PrimitiveInstance(
            "inst_left", prototype.id, InstanceTransform(0.0, 0.0)
        ),
        "inst_right_source": PrimitiveInstance(
            "inst_right_source", prototype.id, InstanceTransform(1.20, 0.0)
        ),
    }
    nodes = {
        "left": instance_node("left", "inst_left"),
        "right_source": instance_node("right_source", "inst_right_source"),
        "right": reflect_node(
            "right", "right_source", axis="vertical", value=1.70
        ),
        "pair": compose_node("pair", ("left", "right")),
        "root": repeat_node(
            "root",
            "pair",
            count=rng.choice((2, 3, 4)),
            displacement=(pair_step, 0.0),
        ),
    }
    return _base_state({prototype.id: prototype}, instances, nodes)


def _make_interlocking_band(rng: random.Random) -> ProgramState:
    prototype = _hook_meander_prototype(rng)
    count = rng.choice((4, 5, 6))
    step = sum(
        direction.vector[0] * length
        for direction, length in zip(prototype.directions, prototype.lengths)
    )
    instances = {
        "inst_top": PrimitiveInstance(
            "inst_top", prototype.id, InstanceTransform(0.0, 0.0)
        ),
        "inst_bottom_source": PrimitiveInstance(
            "inst_bottom_source", prototype.id, InstanceTransform(0.0, 0.0)
        ),
    }
    nodes = {
        "top_source": instance_node("top_source", "inst_top"),
        "top": repeat_node(
            "top", "top_source", count=count, displacement=(step, 0.0)
        ),
        "bottom_source": instance_node("bottom_source", "inst_bottom_source"),
        "bottom_repeat": repeat_node(
            "bottom_repeat",
            "bottom_source",
            count=count,
            displacement=(step, 0.0),
        ),
        "bottom": reflect_node(
            "bottom", "bottom_repeat", axis="horizontal", value=0.62
        ),
        "root": compose_node("root", ("top", "bottom")),
    }
    return _base_state({prototype.id: prototype}, instances, nodes)


def _make_framed_band(rng: random.Random) -> ProgramState:
    spiral = _square_spiral_prototype(rng)
    count = rng.choice((4, 5, 6, 7))
    step = rng.uniform(1.08, 1.17)
    rail_length = (count - 1) * step + spiral.lengths[0]
    rail = PathPrototype(
        id="proto_rail",
        directions=(AxisDirection.RIGHT,),
        lengths=(rail_length,),
        stroke_width=spiral.stroke_width * rng.uniform(0.78, 0.88),
        attachment_indices=(0, 1),
    )
    instances = {
        "inst_spiral": PrimitiveInstance(
            "inst_spiral", spiral.id, InstanceTransform(0.0, 0.0)
        ),
        "inst_top_rail": PrimitiveInstance(
            "inst_top_rail", rail.id, InstanceTransform(0.0, -0.18)
        ),
        "inst_bottom_rail": PrimitiveInstance(
            "inst_bottom_rail", rail.id, InstanceTransform(0.0, 1.18)
        ),
    }
    nodes = {
        "spiral_source": instance_node("spiral_source", "inst_spiral"),
        "spirals": repeat_node(
            "spirals",
            "spiral_source",
            count=count,
            displacement=(step, 0.0),
        ),
        "top_rail": instance_node("top_rail", "inst_top_rail"),
        "bottom_rail": instance_node("bottom_rail", "inst_bottom_rail"),
        "root": compose_node("root", ("top_rail", "spirals", "bottom_rail")),
    }
    return _base_state(
        {spiral.id: spiral, rail.id: rail}, instances, nodes
    )


def _make_continuous_framed_band(rng: random.Random) -> ProgramState:
    """A connected meander bounded by two construction rails."""

    meander = _continuous_meander_prototype(rng)
    count = rng.choice((4, 5, 6))
    step = meander.lengths[1]
    rail_length = count * step
    rail_gap = rng.choice((0.14, 0.18, 0.22)) * step
    rail = PathPrototype(
        id="proto_rail",
        directions=(AxisDirection.RIGHT,),
        lengths=(rail_length,),
        stroke_width=meander.stroke_width * rng.choice((0.78, 0.86)),
        attachment_indices=(0, 1),
    )
    instances = {
        "inst_meander": PrimitiveInstance(
            "inst_meander", meander.id, InstanceTransform(0.0, 0.0)
        ),
        "inst_top_rail": PrimitiveInstance(
            "inst_top_rail", rail.id, InstanceTransform(0.0, -step - rail_gap)
        ),
        "inst_bottom_rail": PrimitiveInstance(
            "inst_bottom_rail", rail.id, InstanceTransform(0.0, rail_gap)
        ),
    }
    nodes = {
        "meander_source": instance_node("meander_source", "inst_meander"),
        "meanders": repeat_node(
            "meanders",
            "meander_source",
            count=count,
            displacement=(step, 0.0),
        ),
        "top_rail": instance_node("top_rail", "inst_top_rail"),
        "bottom_rail": instance_node("bottom_rail", "inst_bottom_rail"),
        "root": compose_node("root", ("top_rail", "meanders", "bottom_rail")),
    }
    return _base_state(
        {meander.id: meander, rail.id: rail},
        instances,
        nodes,
    )


def _make_mirrored_meander_band(rng: random.Random) -> ProgramState:
    """Two continuous bands related by one explicit reflection."""

    meander = rng.choice(
        (_continuous_meander_prototype, _hook_meander_prototype)
    )(rng)
    count = rng.choice((4, 5, 6))
    step = sum(
        direction.vector[0] * length
        for direction, length in zip(meander.directions, meander.lengths)
    )
    instances = {
        "inst_top": PrimitiveInstance(
            "inst_top", meander.id, InstanceTransform(0.0, 0.0)
        ),
        "inst_bottom_source": PrimitiveInstance(
            "inst_bottom_source", meander.id, InstanceTransform(0.0, 0.0)
        ),
    }
    nodes = {
        "top_source": instance_node("top_source", "inst_top"),
        "top": repeat_node(
            "top", "top_source", count=count, displacement=(step, 0.0)
        ),
        "bottom_source": instance_node(
            "bottom_source", "inst_bottom_source"
        ),
        "bottom_repeat": repeat_node(
            "bottom_repeat",
            "bottom_source",
            count=count,
            displacement=(step, 0.0),
        ),
        "bottom": reflect_node(
            "bottom",
            "bottom_repeat",
            axis="horizontal",
            value=0.16,
        ),
        "root": compose_node("root", ("top", "bottom")),
    }
    return _base_state({meander.id: meander}, instances, nodes)


def _make_spiral_grid(rng: random.Random) -> ProgramState:
    prototype = _square_spiral_prototype(rng)
    columns = rng.choice((3, 4, 5))
    rows = rng.choice((2, 3, 4))
    step_x = rng.uniform(1.08, 1.16)
    step_y = rng.uniform(1.08, 1.16)
    instance = PrimitiveInstance(
        "inst_spiral", prototype.id, InstanceTransform(0.0, 0.0)
    )
    nodes = {
        "unit": instance_node("unit", instance.id),
        "row": repeat_node(
            "row", "unit", count=columns, displacement=(step_x, 0.0)
        ),
        "root": repeat_node(
            "root", "row", count=rows, displacement=(0.0, step_y)
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


def _make_rotational_quartet(rng: random.Random) -> ProgramState:
    prototype = _square_spiral_prototype(rng)
    instance = PrimitiveInstance(
        "inst_spiral",
        prototype.id,
        InstanceTransform(-0.48, -1.42),
    )
    nodes = {
        "unit": instance_node("unit", instance.id),
        "root": rotate_repeat_node(
            "root",
            "unit",
            count=4,
            center=(0.0, 0.0),
            step_quarter_turns=1,
        ),
    }
    return _base_state({prototype.id: prototype}, {instance.id: instance}, nodes)


_FAMILY_BUILDERS = {
    "spiral_band": _make_spiral_band,
    "continuous_meander": _make_continuous_meander,
    "hook_meander": _make_hook_meander,
    "spaced_hook_band": _make_spaced_hook_band,
    "connected_modules": _make_connected_modules,
    "repeated_connected_band": _make_repeated_connected_band,
    "alternating_band": _make_alternating_band,
    "interlocking_band": _make_interlocking_band,
    "framed_band": _make_framed_band,
    "continuous_framed_band": _make_continuous_framed_band,
    "mirrored_meander_band": _make_mirrored_meander_band,
    "spiral_grid": _make_spiral_grid,
    "rotational_quartet": _make_rotational_quartet,
}


def _apply_simple_profile(
    state: ProgramState,
    family: str,
) -> ProgramState:
    """Bound repeat sizes for the moderate-complexity main evaluation."""

    result = deepcopy(state)
    repeat_caps = {
        "continuous_meander": 5,
        "hook_meander": 5,
        "spiral_band": 5,
        "alternating_band": 3,
        "repeated_connected_band": 4,
        "mirrored_meander_band": 4,
    }
    cap = repeat_caps.get(family, 5)
    for node_id, node in result.nodes.items():
        if node.node_type is not NodeType.REPEAT:
            continue
        params = dict(node.params)
        node_cap = cap
        if family == "spiral_grid":
            node_cap = 4 if node_id == "row" else 2
        params["count"] = min(int(params["count"]), node_cap)
        result.nodes[node_id] = replace(node, params=params)
    validate_program(result, raise_on_error=True)
    return result


def _fit_to_canvas(state: ProgramState, *, margin: float = 0.075) -> ProgramState:
    result = deepcopy(state)
    paths = execute_program(result)
    xs = [point.x for path in paths for point in path.points]
    ys = [point.y for path in paths for point in path.points]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    available = 1.0 - 2.0 * margin
    scale = min(available / max(width, 1e-8), available / max(height, 1e-8), 1.6)
    dx = 0.5 - scale * (min(xs) + max(xs)) / 2.0
    dy = 0.5 - scale * (min(ys) + max(ys)) / 2.0

    for prototype_id, prototype in result.prototypes.items():
        result.prototypes[prototype_id] = replace(
            prototype,
            lengths=tuple(value * scale for value in prototype.lengths),
            stroke_width=prototype.stroke_width * scale,
            double_line_spacing=(
                prototype.double_line_spacing * scale
                if prototype.double_line_spacing is not None
                else None
            ),
        )
    for instance_id, instance in result.instances.items():
        transform = instance.transform
        result.instances[instance_id] = replace(
            instance,
            transform=replace(
                transform,
                tx=transform.tx * scale + dx,
                ty=transform.ty * scale + dy,
                residual_dx=transform.residual_dx * scale,
                residual_dy=transform.residual_dy * scale,
            ),
        )
    for node_id, node in result.nodes.items():
        params = dict(node.params)
        if node.node_type in (NodeType.REPEAT, NodeType.NEST):
            key = "displacement" if node.node_type is NodeType.REPEAT else "offset"
            params[key] = [float(value) * scale for value in params[key]]
        elif node.node_type is NodeType.REFLECT:
            axis = str(params["axis"])
            offset = dx if axis in ("vertical", "x") else dy
            params["value"] = float(params["value"]) * scale + offset
        elif node.node_type is NodeType.ROTATE_REPEAT:
            cx, cy = params["center"]
            params["center"] = [float(cx) * scale + dx, float(cy) * scale + dy]
        elif node.node_type is NodeType.TRANSFORM:
            params["translation"] = [
                float(value) * scale for value in params.get("translation", [0.0, 0.0])
            ]
        result.nodes[node_id] = replace(node, params=params)

    validate_program(result, raise_on_error=True)
    fitted_paths = execute_program(result)
    fitted = [coordinate for path in fitted_paths for point in path.points for coordinate in (point.x, point.y)]
    if min(fitted) < margin - 1e-6 or max(fitted) > 1.0 - margin + 1e-6:
        raise ValueError("fitted synthetic program extends outside the canvas")
    return result


def make_dataset_program(
    seed: int,
    family: str,
    *,
    profile: str = "default",
) -> ProgramState:
    """Build one valid, canvas-fitted source program for a named family."""

    if family not in _FAMILY_BUILDERS:
        raise ValueError(f"unknown synthetic family {family!r}")
    state = _FAMILY_BUILDERS[family](random.Random(seed))
    if profile in {"simple_main", "stratified_corewrite"}:
        state = _apply_simple_profile(state, family)
    elif profile != "default":
        raise ValueError(f"unknown synthetic generation profile {profile!r}")
    return _fit_to_canvas(state)


def perturb_geometry(state: ProgramState, seed: int) -> ProgramState:
    """Perturb continuous geometry while preserving the exact program topology."""

    rng = random.Random(seed)
    result = deepcopy(state)
    for prototype_id, prototype in result.prototypes.items():
        group_factors: dict[str, float] = {}
        lengths = []
        for index, length in enumerate(prototype.lengths):
            group = prototype.parameter_groups.get(f"lengths.{index}")
            if group is not None:
                factor = group_factors.setdefault(group, rng.uniform(0.93, 1.07))
            else:
                factor = rng.uniform(0.93, 1.07)
            lengths.append(length * factor)
        result.prototypes[prototype_id] = replace(
            prototype,
            lengths=tuple(lengths),
            stroke_width=prototype.stroke_width * rng.uniform(0.96, 1.04),
        )
    transform_offsets: dict[tuple[float, float, int, bool], tuple[float, float]] = {}
    for instance_id, instance in result.instances.items():
        transform = instance.transform
        transform_key = (
            transform.tx,
            transform.ty,
            transform.quarter_turns,
            transform.reflected,
        )
        offset_x, offset_y = transform_offsets.setdefault(
            transform_key,
            (rng.uniform(-0.008, 0.008), rng.uniform(-0.008, 0.008)),
        )
        result.instances[instance_id] = replace(
            instance,
            transform=replace(
                transform,
                residual_dx=transform.residual_dx + offset_x,
                residual_dy=transform.residual_dy + offset_y,
            ),
        )
    for node_id, node in result.nodes.items():
        params = dict(node.params)
        if node.node_type is NodeType.REPEAT:
            # Keep an axis-aligned clean Repeat axis-aligned after geometric
            # degradation. Perturbing a zero cross-axis component would turn
            # the placement itself diagonal, outside the rectilinear scope.
            params["displacement"] = [
                (
                    float(value) + rng.uniform(-0.008, 0.008)
                    if abs(float(value)) > 1e-12
                    else 0.0
                )
                for value in params["displacement"]
            ]
        elif node.node_type is NodeType.NEST:
            key = "offset"
            params[key] = [
                float(value) + rng.uniform(-0.008, 0.008) for value in params[key]
            ]
        elif node.node_type is NodeType.REFLECT:
            params["value"] = float(params["value"]) + rng.uniform(-0.008, 0.008)
        elif node.node_type is NodeType.ROTATE_REPEAT:
            params["center"] = [
                float(value) + rng.uniform(-0.008, 0.008)
                for value in params["center"]
            ]
        result.nodes[node_id] = replace(node, params=params)

    for node in result.nodes.values():
        if node.node_type is not NodeType.CONNECT:
            continue
        left_id, right_id = node.children
        right_node = result.nodes[right_id]
        if right_node.node_type is not NodeType.INSTANCE:
            continue
        left_paths = execute_program(result, root_id=left_id)
        right_instance_id = str(right_node.params["instance_id"])
        right_instance = result.instances[right_instance_id]
        endpoint = left_paths[-1].points[-1]
        transform = right_instance.transform
        result.instances[right_instance_id] = replace(
            right_instance,
            transform=replace(
                transform,
                tx=endpoint.x - transform.residual_dx,
                ty=endpoint.y - transform.residual_dy,
            ),
        )
    return _fit_to_canvas(result)


def _noise_degradation(image: Image.Image, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    width, height = image.size
    factor = float(rng.uniform(0.48, 0.72))
    low_size = (max(16, round(width * factor)), max(16, round(height * factor)))
    degraded = image.resize(low_size, Image.Resampling.BILINEAR).resize(
        image.size, Image.Resampling.BILINEAR
    )
    degraded = degraded.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.35, 0.9))))
    array = np.asarray(degraded, dtype=np.float32)
    array += rng.normal(0.0, rng.uniform(3.0, 7.0), size=array.shape)
    impulse = rng.random(array.shape)
    array[impulse < 0.0015] = 0
    array[impulse > 0.9985] = 255
    return Image.fromarray(np.clip(np.round(array), 0, 255).astype(np.uint8), mode="L")


def _occlude(image: Image.Image, seed: int) -> tuple[Image.Image, Image.Image, list[list[int]]]:
    rng = random.Random(seed)
    array = np.asarray(image, dtype=np.uint8)
    rows, columns = np.nonzero(array < 180)
    occluded = image.copy()
    mask = Image.new("L", image.size, color=255)
    image_draw = ImageDraw.Draw(occluded)
    mask_draw = ImageDraw.Draw(mask)
    rectangles: list[list[int]] = []
    for _ in range(rng.choice((1, 2))):
        selected = rng.randrange(len(rows))
        center_x, center_y = int(columns[selected]), int(rows[selected])
        box_width = rng.randint(round(image.width * 0.10), round(image.width * 0.20))
        box_height = rng.randint(round(image.height * 0.08), round(image.height * 0.17))
        left = max(0, center_x - box_width // 2)
        top = max(0, center_y - box_height // 2)
        right = min(image.width - 1, left + box_width)
        bottom = min(image.height - 1, top + box_height)
        rectangle = [left, top, right, bottom]
        image_draw.rectangle(rectangle, fill=255)
        mask_draw.rectangle(rectangle, fill=0)
        rectangles.append(rectangle)
    return occluded, mask, rectangles


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _program_annotation(state: ProgramState) -> dict[str, Any]:
    paths = execute_program(state)
    return {
        "primitive_boundaries": [
            {
                "expanded_path_index": index,
                "start": [path.points[0].x, path.points[0].y],
                "end": [path.points[-1].x, path.points[-1].y],
            }
            for index, path in enumerate(paths)
        ],
        "expanded_paths": [
            {
                "index": index,
                "source_instance_id": path.source_instance_id,
                "prototype_id": (
                    state.instances[path.source_instance_id].prototype_id
                    if path.source_instance_id is not None
                    else None
                ),
                "points": [[point.x, point.y] for point in path.points],
                "stroke_width": path.stroke_width,
                "double_line_spacing": path.double_line_spacing,
            }
            for index, path in enumerate(paths)
        ],
        "prototype_assignments": {
            instance_id: instance.prototype_id
            for instance_id, instance in state.instances.items()
        },
        "instance_transformations": {
            instance_id: {
                "tx": instance.transform.tx,
                "ty": instance.transform.ty,
                "quarter_turns": instance.transform.quarter_turns,
                "reflected": instance.transform.reflected,
                "residual_dx": instance.transform.residual_dx,
                "residual_dy": instance.transform.residual_dy,
            }
            for instance_id, instance in state.instances.items()
        },
        "operators": [
            {"node_id": node.id, "type": node.node_type.value, "params": node.params}
            for node in state.nodes.values()
            if node.node_type
            not in (NodeType.INSTANCE, NodeType.COMPOSE, NodeType.CONNECT)
        ],
        "connections": [
            {"node_id": node.id, "children": list(node.children)}
            for node in state.nodes.values()
            if node.node_type is NodeType.CONNECT
        ],
    }


def _repo_relative(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _save_contact_sheet(
    samples: list[tuple[str, str, Image.Image]],
    output: Path,
    *,
    columns: int = 5,
    tile_size: int = 128,
    label_height: int = 30,
) -> None:
    rows = (len(samples) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * tile_size, rows * (tile_size + label_height)),
        color="white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, (motif_id, family, image) in enumerate(samples):
        column = index % columns
        row = index // columns
        left = column * tile_size
        top = row * (tile_size + label_height)
        thumbnail = image.convert("RGB").resize(
            (tile_size, tile_size), Image.Resampling.LANCZOS
        )
        sheet.paste(thumbnail, (left, top))
        draw.text((left + 4, top + tile_size + 2), motif_id, fill="black")
        draw.text((left + 4, top + tile_size + 15), family, fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def generate_synthetic_dataset(
    output: str | Path,
    *,
    count: int = 29,
    seed: int = 20260723,
    size: int = 256,
    supersampling: int = 4,
    split_output: str | Path | None = None,
    degraded_split_output: str | Path | None = None,
    profile: str = "default",
    paired_degradation: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Generate source programs, image variants, annotations, and manifests."""

    if count < 1:
        raise ValueError("count must be positive")
    if size < 32:
        raise ValueError("size must be at least 32")
    target = Path(output).resolve()
    if target.exists() and any(target.iterdir()):
        if not force:
            raise FileExistsError(
                f"{target} is not empty; pass force=True to overwrite files"
            )
        # Regeneration must not leave a degradation image selected by an older
        # schedule beside the new clean/degraded pair.
        shutil.rmtree(target)
    programs_dir = target / "programs"
    images_dir = target / "images"
    annotations_dir = target / "annotations"
    masks_dir = target / "masks"
    svg_dir = target / "svg"
    for directory in (programs_dir, images_dir, annotations_dir, masks_dir, svg_dir):
        directory.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parents[2]
    records: list[dict[str, Any]] = []
    clean_split: list[dict[str, Any]] = []
    degraded_split: list[dict[str, Any]] = []
    contact_sheet_samples: list[tuple[str, str, Image.Image]] = []
    family_counts: dict[str, int] = {}
    seen_clean_hashes: set[str] = set()
    decomposition_schedule: list[tuple[str, str]] = []
    if profile == "simple_main":
        expected_count = sum(SIMPLE_MAIN_FAMILY_COUNTS.values())
        if count != expected_count:
            raise ValueError(
                f"simple_main profile requires count={expected_count}, got {count}"
            )
        family_schedule = [
            family
            for family, family_count in SIMPLE_MAIN_FAMILY_COUNTS.items()
            for _ in range(family_count)
        ]
        random.Random(seed + 700_001).shuffle(family_schedule)
        decomposition_schedule = [
            (family, "unspecified") for family in family_schedule
        ]
    elif profile == "stratified_corewrite":
        decomposition_schedule = [
            (family, decomposition_class)
            for decomposition_class, family_counts_for_class in (
                STRATIFIED_COREWRITE_COUNTS.items()
            )
            for family, family_count in family_counts_for_class.items()
            for _ in range(family_count)
        ]
        expected_count = len(decomposition_schedule)
        if count != expected_count:
            raise ValueError(
                "stratified_corewrite profile requires "
                f"count={expected_count}, got {count}"
            )
        random.Random(seed + 700_001).shuffle(decomposition_schedule)
        family_schedule = [family for family, _ in decomposition_schedule]
    elif profile == "default":
        family_schedule = [
            PILOT_FAMILY_SCHEDULE[index % len(PILOT_FAMILY_SCHEDULE)]
            for index in range(count)
        ]
        decomposition_schedule = [
            (family, "unspecified") for family in family_schedule
        ]
    else:
        raise ValueError(f"unknown synthetic generation profile {profile!r}")

    degradation_schedule: list[str] = []
    if paired_degradation:
        if count != 100:
            raise ValueError("paired degradation currently requires count=100")
        degradation_schedule = ["noise"] * 34 + ["geometry"] * 33 + ["occlusion"] * 33
        random.Random(seed + 700_002).shuffle(degradation_schedule)

    for index in range(count):
        motif_id = f"syn_{index + 1:04d}"
        family = family_schedule[index]
        _, decomposition_class = decomposition_schedule[index]
        required_rewrites = list(
            STRATIFIED_REQUIRED_REWRITES.get(family, ())
        )
        base_motif_seed = seed + index
        family_counts[family] = family_counts.get(family, 0) + 1
        for attempt in range(64):
            motif_seed = base_motif_seed + attempt * 1_000_003
            state = make_dataset_program(motif_seed, family, profile=profile)
            clean = render_hard(
                state, width=size, height=size, supersampling=supersampling
            )
            clean_digest = hashlib.sha256(clean.tobytes()).hexdigest()
            if clean_digest not in seen_clean_hashes:
                seen_clean_hashes.add(clean_digest)
                break
        else:
            raise RuntimeError(
                f"could not generate a unique rendering for {motif_id} "
                f"after 64 deterministic attempts"
            )
        geometry_state = perturb_geometry(state, motif_seed + 100_000)

        clean_program_path = programs_dir / f"{motif_id}.json"
        geometry_program_path = programs_dir / f"{motif_id}_geometry.json"
        save_program(state, clean_program_path)
        save_program(geometry_state, geometry_program_path)
        save_svg(state, svg_dir / f"{motif_id}.svg", width=size, height=size)

        motif_images_dir = images_dir / motif_id
        motif_images_dir.mkdir(parents=True, exist_ok=True)
        contact_sheet_samples.append((motif_id, family, clean.copy()))
        geometry = render_hard(
            geometry_state, width=size, height=size, supersampling=supersampling
        )
        noise = _noise_degradation(clean, motif_seed + 200_000)
        occlusion, mask, rectangles = _occlude(clean, motif_seed + 300_000)
        images = {
            "clean": clean,
            "noise": noise,
            "geometry": geometry,
            "occlusion": occlusion,
        }
        if paired_degradation:
            selected_degradation = degradation_schedule[index]
            images = {
                "clean": clean,
                selected_degradation: images[selected_degradation],
            }
        image_paths: dict[str, Path] = {}
        for variant, image in images.items():
            path = motif_images_dir / f"{variant}.png"
            image.save(path)
            image_paths[variant] = path
        motif_masks_dir = masks_dir / motif_id
        motif_masks_dir.mkdir(parents=True, exist_ok=True)
        mask_path = motif_masks_dir / "occlusion_valid.png"
        mask.save(mask_path)

        reference_paths = {
            "clean": clean_program_path,
            "noise": clean_program_path,
            "geometry": geometry_program_path,
            "occlusion": clean_program_path,
        }
        annotation = {
            "family": family,
            "decomposition_class": decomposition_class,
            "required_rewrites": required_rewrites,
            "decomposition_rationale": (
                STRATIFIED_DECOMPOSITION_RATIONALE.get(
                    decomposition_class,
                    "No decomposition stratum is assigned for this profile.",
                )
            ),
            "seed": motif_seed,
            "image_size": [size, size],
            "source_program": _repo_relative(clean_program_path, repo_root),
            "geometry_program": _repo_relative(geometry_program_path, repo_root),
            "variants": {
                variant: {
                    "image": _repo_relative(image_paths[variant], repo_root),
                    "reference_program": _repo_relative(reference_paths[variant], repo_root),
                    "sha256": _sha256(image_paths[variant]),
                }
                for variant in images
            },
            "occlusion": {
                "valid_mask": _repo_relative(mask_path, repo_root),
                "rectangles_xyxy": rectangles,
            },
            "clean_annotation": _program_annotation(state),
            "geometry_annotation": _program_annotation(geometry_state),
        }
        annotation_path = annotations_dir / f"{motif_id}.json"
        annotation_path.write_text(
            json.dumps(annotation, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        for variant in images:
            item = {
                "id": motif_id if variant == "clean" else f"{motif_id}_{variant}",
                "family": family,
                "decomposition_class": decomposition_class,
                "required_rewrites": required_rewrites,
                "variant": variant,
                "image": _repo_relative(image_paths[variant], repo_root),
                "reference_program": _repo_relative(reference_paths[variant], repo_root),
                "annotation": _repo_relative(annotation_path, repo_root),
                "assume_rectified": True,
            }
            if variant == "occlusion":
                item["mask"] = _repo_relative(mask_path, repo_root)
            records.append(item)
            if variant == "clean":
                clean_split.append(item)
            else:
                item["paired_clean_id"] = motif_id
                item["degradation_type"] = variant
                degraded_split.append(item)

    preview_path = target / "preview_clean.png"
    _save_contact_sheet(contact_sheet_samples, preview_path)
    manifest = {
        "name": (
            f"synthetic_main_{count}"
            if profile in {"simple_main", "stratified_corewrite"}
            else f"synthetic_pilot_{count}"
        ),
        "version": 1,
        "seed": seed,
        "profile": profile,
        "style_reference": "assets/vector_references",
        "source_motifs": count,
        "images": len(records),
        "image_size": [size, size],
        "family_counts": family_counts,
        "decomposition_class_counts": {
            decomposition_class: sum(
                item.get("decomposition_class") == decomposition_class
                and item["variant"] == "clean"
                for item in records
            )
            for decomposition_class in ("explicit", "ambiguous", "compound")
        },
        "variants": sorted({str(item["variant"]) for item in records}),
        "degradation_counts": {
            variant: sum(item["variant"] == variant for item in degraded_split)
            for variant in ("noise", "geometry", "occlusion")
        },
        "preview": _repo_relative(preview_path, repo_root),
        "samples": records,
    }
    (target / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if split_output is not None:
        split_path = Path(split_output)
        if not split_path.is_absolute():
            split_path = repo_root / split_path
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(
            json.dumps(clean_split, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if degraded_split_output is not None:
        degraded_split_path = Path(degraded_split_output)
        if not degraded_split_path.is_absolute():
            degraded_split_path = repo_root / degraded_split_path
        degraded_split_path.parent.mkdir(parents=True, exist_ok=True)
        degraded_split_path.write_text(
            json.dumps(degraded_split, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return manifest
