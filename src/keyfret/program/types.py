"""Core types for the key-fret program IR.

Coordinates follow image convention: x grows rightward and y grows downward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AxisDirection(Enum):
    RIGHT = 0
    UP = 1
    LEFT = 2
    DOWN = 3

    @property
    def vector(self) -> tuple[float, float]:
        return {
            AxisDirection.RIGHT: (1.0, 0.0),
            AxisDirection.UP: (0.0, -1.0),
            AxisDirection.LEFT: (-1.0, 0.0),
            AxisDirection.DOWN: (0.0, 1.0),
        }[self]


@dataclass(frozen=True, slots=True)
class Point2:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class OrthogonalSegment:
    start: Point2
    direction: AxisDirection
    length: float
    width: float
    support_score: float = 0.0
    confidence: float = 0.0


@dataclass(frozen=True, slots=True)
class PathPrototype:
    id: str
    directions: tuple[AxisDirection, ...]
    lengths: tuple[float, ...]
    stroke_width: float
    double_line_spacing: float | None = None
    attachment_indices: tuple[int, ...] = ()
    parameter_groups: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class InstanceTransform:
    tx: float
    ty: float
    quarter_turns: int = 0
    reflected: bool = False
    residual_dx: float = 0.0
    residual_dy: float = 0.0


@dataclass(frozen=True, slots=True)
class PrimitiveInstance:
    id: str
    prototype_id: str
    transform: InstanceTransform
    source_support_ids: tuple[str, ...] = ()
    boundary_truncated: bool = False
    boundary_sides: tuple[str, ...] = ()
    # Optional visible interval into a complete prototype for a conservative
    # boundary-fragment assignment.  End is exclusive; None means full path.
    visible_segment_range: tuple[int, int] | None = None
    boundary_touching: bool = False


class NodeType(Enum):
    INSTANCE = "instance"
    COMPOSE = "compose"
    CONNECT = "connect"
    TRANSFORM = "transform"
    REFLECT = "reflect"
    REPEAT = "repeat"
    ROTATE_REPEAT = "rotate_repeat"
    GROUP = "group"
    NEST = "nest"


@dataclass(frozen=True, slots=True)
class ProgramNode:
    id: str
    node_type: NodeType
    children: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProgramState:
    prototypes: dict[str, PathPrototype]
    instances: dict[str, PrimitiveInstance]
    nodes: dict[str, ProgramNode]
    root_id: str
    active_cover_ids: set[str] = field(default_factory=set)
    primitive_graph_version: int = 0
    energy: float | None = None
    loss_terms: dict[str, float] = field(default_factory=dict)
    structural_signature: str | None = None
    search_depth: int = 0
    parent_state_id: str | None = None
    rewrite_record: dict[str, Any] | None = None
    version: str = "0.1"
