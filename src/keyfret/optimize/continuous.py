"""Differentiable fixed-topology program representation and optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import expm1, log
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from keyfret.optimize.losses import reconstruction_terms
from keyfret.optimize.regularizers import geometric_regularizer
from keyfret.program.types import (
    InstanceTransform,
    NodeType,
    PathPrototype,
    PrimitiveInstance,
    ProgramNode,
    ProgramState,
)
from keyfret.program.validation import validate_program
from keyfret.render.soft_stroke import SoftRender, TensorPath, render_soft_paths


def _inverse_softplus(value: float) -> float:
    if value > 20.0:
        return value
    return log(expm1(max(value, 1e-12)))


def _rotate_points(points: Tensor, quarter_turns: int) -> Tensor:
    result = points
    for _ in range(quarter_turns % 4):
        result = torch.stack((-result[:, 1], result[:, 0]), dim=-1)
    return result


@dataclass(frozen=True)
class _Slot:
    key: str
    kind: str
    minimum: float = 0.0


class ContinuousProgram(nn.Module):
    """Trainable continuous parameters for an otherwise fixed program topology."""

    def __init__(
        self,
        state: ProgramState,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        min_length: float = 1e-4,
        min_width: float = 1e-4,
        min_spacing: float = 1e-4,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        validate_program(state, raise_on_error=True)
        self.state = state
        self.device_hint = torch.device(device)
        self.dtype_hint = dtype
        self._slots: dict[str, _Slot] = {}
        self._residual_refs: list[str] = []

        entries: list[tuple[str, float, str, float, str | None]] = []
        for prototype_id, prototype in state.prototypes.items():
            for index, length in enumerate(prototype.lengths):
                name = f"prototype:{prototype_id}:length:{index}"
                group = prototype.parameter_groups.get(f"lengths.{index}")
                entries.append((name, length, "positive", min_length, group))
            entries.append(
                (
                    f"prototype:{prototype_id}:stroke_width",
                    prototype.stroke_width,
                    "positive",
                    min_width,
                    prototype.parameter_groups.get("stroke_width"),
                )
            )
            if prototype.double_line_spacing is not None:
                entries.append(
                    (
                        f"prototype:{prototype_id}:double_line_spacing",
                        prototype.double_line_spacing,
                        "positive",
                        min_spacing,
                        prototype.parameter_groups.get("double_line_spacing"),
                    )
                )

        for instance_id, instance in state.instances.items():
            transform = instance.transform
            for field_name in ("tx", "ty", "residual_dx", "residual_dy"):
                ref = f"instance:{instance_id}:{field_name}"
                entries.append((ref, float(getattr(transform, field_name)), "free", 0.0, None))
                if field_name.startswith("residual"):
                    self._residual_refs.append(ref)

        for node_id, node in state.nodes.items():
            if node.node_type is NodeType.TRANSFORM:
                for index, value in enumerate(node.params.get("translation", (0.0, 0.0))):
                    entries.append((f"node:{node_id}:translation:{index}", float(value), "free", 0.0, None))
            elif node.node_type in (NodeType.REPEAT, NodeType.NEST):
                parameter = "displacement" if node.node_type is NodeType.REPEAT else "offset"
                for index, value in enumerate(node.params[parameter]):
                    entries.append((f"node:{node_id}:{parameter}:{index}", float(value), "free", 0.0, None))
            elif node.node_type is NodeType.REFLECT:
                entries.append((f"node:{node_id}:value", float(node.params["value"]), "free", 0.0, None))
            elif node.node_type is NodeType.ROTATE_REPEAT:
                for index, value in enumerate(node.params["center"]):
                    entries.append((f"node:{node_id}:center:{index}", float(value), "free", 0.0, None))

        grouped: dict[str, list[tuple[str, float, str, float]]] = {}
        for ref, value, kind, minimum, group in entries:
            identity = f"group:{group}" if group else ref
            grouped.setdefault(identity, []).append((ref, value, kind, minimum))

        self.raw_parameters = nn.ParameterDict()
        for index, (_, members) in enumerate(grouped.items()):
            kinds = {member[2] for member in members}
            if len(kinds) != 1:
                raise ValueError("a parameter group cannot mix constrained and free values")
            kind = members[0][2]
            minimum = max(member[3] for member in members)
            initial = sum(member[1] for member in members) / len(members)
            raw_initial = _inverse_softplus(initial - minimum) if kind == "positive" else initial
            key = f"p{index:04d}"
            parameter = nn.Parameter(
                torch.tensor(raw_initial, device=self.device_hint, dtype=dtype),
                requires_grad=trainable,
            )
            self.raw_parameters[key] = parameter
            slot = _Slot(key, kind, minimum)
            for ref, _, _, _ in members:
                self._slots[ref] = slot

    def value(self, reference: str) -> Tensor:
        slot = self._slots[reference]
        raw = self.raw_parameters[slot.key]
        if slot.kind == "positive":
            return raw.new_tensor(slot.minimum) + F.softplus(raw)
        return raw

    def raw_parameter(self, reference: str) -> nn.Parameter:
        """Return the shared unconstrained parameter backing a logical value."""

        return self.raw_parameters[self._slots[reference].key]

    def residual_values(self) -> list[Tensor]:
        return [self.value(reference) for reference in self._residual_refs]

    def _prototype_path(self, prototype: PathPrototype) -> tuple[Tensor, Tensor, Tensor | None]:
        zero = next(iter(self.raw_parameters.values())).new_zeros(2)
        points = [zero]
        for index, direction in enumerate(prototype.directions):
            length = self.value(f"prototype:{prototype.id}:length:{index}")
            vector = zero.new_tensor(direction.vector)
            points.append(points[-1] + length * vector)
        width = self.value(f"prototype:{prototype.id}:stroke_width")
        spacing_ref = f"prototype:{prototype.id}:double_line_spacing"
        spacing = self.value(spacing_ref) if spacing_ref in self._slots else None
        return torch.stack(points), width, spacing

    def _instance_path(self, instance_id: str) -> TensorPath:
        instance = self.state.instances[instance_id]
        points, width, spacing = self._prototype_path(self.state.prototypes[instance.prototype_id])
        if instance.transform.reflected:
            points = torch.stack((-points[:, 0], points[:, 1]), dim=-1)
        points = _rotate_points(points, instance.transform.quarter_turns)
        tx = self.value(f"instance:{instance_id}:tx") + self.value(f"instance:{instance_id}:residual_dx")
        ty = self.value(f"instance:{instance_id}:ty") + self.value(f"instance:{instance_id}:residual_dy")
        points = points + torch.stack((tx, ty))
        return TensorPath(points, width, spacing, instance_id)

    def node_paths(self, node_id: str) -> list[TensorPath]:
        node = self.state.nodes[node_id]
        if node.node_type is NodeType.INSTANCE:
            return [self._instance_path(node.params["instance_id"])]
        flattened = [path for child in node.children for path in self.node_paths(child)]
        if node.node_type in (NodeType.COMPOSE, NodeType.CONNECT, NodeType.GROUP):
            return flattened
        if node.node_type is NodeType.TRANSFORM:
            dx = self.value(f"node:{node_id}:translation:0")
            dy = self.value(f"node:{node_id}:translation:1")
            transformed: list[TensorPath] = []
            for path in flattened:
                points = path.points
                if bool(node.params.get("reflected", False)):
                    points = torch.stack((-points[:, 0], points[:, 1]), dim=-1)
                points = _rotate_points(points, int(node.params.get("quarter_turns", 0)))
                transformed.append(replace(path, points=points + torch.stack((dx, dy))))
            return transformed
        if node.node_type is NodeType.REFLECT:
            value = self.value(f"node:{node_id}:value")
            vertical = node.params["axis"] in ("vertical", "x")
            result = []
            for path in flattened:
                if vertical:
                    points = torch.stack((2.0 * value - path.points[:, 0], path.points[:, 1]), dim=-1)
                else:
                    points = torch.stack((path.points[:, 0], 2.0 * value - path.points[:, 1]), dim=-1)
                result.append(replace(path, points=points))
            return result
        if node.node_type in (NodeType.REPEAT, NodeType.NEST):
            parameter = "displacement" if node.node_type is NodeType.REPEAT else "offset"
            dx = self.value(f"node:{node_id}:{parameter}:0")
            dy = self.value(f"node:{node_id}:{parameter}:1")
            displacement = torch.stack((dx, dy))
            return [
                replace(path, points=path.points + index * displacement)
                for index in range(int(node.params["count"]))
                for path in flattened
            ]
        if node.node_type is NodeType.ROTATE_REPEAT:
            cx = self.value(f"node:{node_id}:center:0")
            cy = self.value(f"node:{node_id}:center:1")
            center = torch.stack((cx, cy))
            step = int(node.params["step_quarter_turns"])
            return [
                replace(path, points=_rotate_points(path.points - center, index * step) + center)
                for index in range(int(node.params["count"]))
                for path in flattened
            ]
        raise NotImplementedError(node.node_type.value)

    def paths(self) -> list[TensorPath]:
        return self.node_paths(self.state.root_id)

    def render(self, height: int, width: int, **kwargs: Any) -> SoftRender:
        return render_soft_paths(self.paths(), height=height, width=width, **kwargs)

    def to_program_state(self) -> ProgramState:
        """Materialize detached optimized values back into the immutable IR leaves."""

        def number(reference: str) -> float:
            return float(self.value(reference).detach().cpu())

        prototypes: dict[str, PathPrototype] = {}
        for prototype_id, prototype in self.state.prototypes.items():
            lengths = tuple(
                number(f"prototype:{prototype_id}:length:{index}")
                for index in range(len(prototype.lengths))
            )
            spacing_ref = f"prototype:{prototype_id}:double_line_spacing"
            prototypes[prototype_id] = replace(
                prototype,
                lengths=lengths,
                stroke_width=number(f"prototype:{prototype_id}:stroke_width"),
                double_line_spacing=(number(spacing_ref) if spacing_ref in self._slots else None),
            )

        instances: dict[str, PrimitiveInstance] = {}
        for instance_id, instance in self.state.instances.items():
            transform = instance.transform
            instances[instance_id] = replace(
                instance,
                transform=InstanceTransform(
                    tx=number(f"instance:{instance_id}:tx"),
                    ty=number(f"instance:{instance_id}:ty"),
                    quarter_turns=transform.quarter_turns,
                    reflected=transform.reflected,
                    residual_dx=number(f"instance:{instance_id}:residual_dx"),
                    residual_dy=number(f"instance:{instance_id}:residual_dy"),
                ),
            )

        nodes: dict[str, ProgramNode] = {}
        for node_id, node in self.state.nodes.items():
            params = dict(node.params)
            if node.node_type is NodeType.TRANSFORM:
                params["translation"] = [number(f"node:{node_id}:translation:{index}") for index in range(2)]
            elif node.node_type in (NodeType.REPEAT, NodeType.NEST):
                parameter = "displacement" if node.node_type is NodeType.REPEAT else "offset"
                params[parameter] = [number(f"node:{node_id}:{parameter}:{index}") for index in range(2)]
            elif node.node_type is NodeType.REFLECT:
                params["value"] = number(f"node:{node_id}:value")
            elif node.node_type is NodeType.ROTATE_REPEAT:
                params["center"] = [number(f"node:{node_id}:center:{index}") for index in range(2)]
            nodes[node_id] = replace(node, params=params)

        # Maintain exact shared-endpoint topology after continuous updates.
        # The optimizer can otherwise move a Repeat displacement and its
        # prototype lengths independently, creating tiny gaps that turn one
        # logical boundary into two.
        for node in nodes.values():
            if (
                node.node_type is not NodeType.REPEAT
                or not node.params.get("shared_endpoint_closure", False)
                or len(node.children) != 1
            ):
                continue
            child = nodes[node.children[0]]
            if child.node_type is not NodeType.INSTANCE:
                continue
            instance = instances[child.params["instance_id"]]
            prototype = prototypes[instance.prototype_id]
            world_directions: list[tuple[float, float]] = []
            for direction in prototype.directions:
                world_x, world_y = direction.vector
                if instance.transform.reflected:
                    world_x = -world_x
                for _ in range(instance.transform.quarter_turns % 4):
                    world_x, world_y = -world_y, world_x
                world_directions.append((world_x, world_y))
            lengths = list(prototype.lengths)
            endpoint = [
                sum(vector[axis] * length for vector, length in zip(world_directions, lengths))
                for axis in (0, 1)
            ]
            sign = int(node.params.get("closure_sign", 1))
            displacement = [
                sign * float(value) for value in node.params["displacement"]
            ]
            for axis in (0, 1):
                residual = displacement[axis] - endpoint[axis]
                if abs(residual) <= 1e-12:
                    continue
                aligned = [
                    index
                    for index, vector in enumerate(world_directions)
                    if abs(vector[axis]) > 0.5
                ]
                for index in sorted(
                    aligned,
                    key=lambda item: lengths[item],
                    reverse=True,
                ):
                    adjusted = (
                        lengths[index]
                        + residual / world_directions[index][axis]
                    )
                    if adjusted > 1e-8:
                        lengths[index] = adjusted
                        break
            prototypes[prototype.id] = replace(
                prototype,
                lengths=tuple(lengths),
            )

        return replace(self.state, prototypes=prototypes, instances=instances, nodes=nodes)


@dataclass(frozen=True)
class OptimizationTarget:
    """Observed soft foreground (0..1), optional edge map, and fixed paths."""

    foreground: Tensor
    edge: Tensor | None = None
    paths: list[TensorPath] | None = None
    centerline_points: Tensor | None = None
    centerline_distance: Tensor | None = None


@dataclass(frozen=True)
class OptimizationConfig:
    learning_rate: float = 0.01
    stages: tuple[tuple[int, int], ...] = ((64, 80), (128, 80), (256, 120))
    gradient_clip_norm: float = 5.0
    early_stop_patience: int = 20
    early_stop_delta: float = 1e-5
    edge_temperature: float = 0.005
    centerline_temperature: float = 0.002
    image_weight: float = 1.0
    edge_weight: float = 0.5
    center_distance_weight: float = 1.0
    connection_weight: float = 2.0
    residual_weight: float = 4.0
    bounds_weight: float = 0.1
    samples_per_segment: int = 5


@dataclass(frozen=True)
class OptimizationStep:
    stage_size: int
    iteration: int
    total: float
    image: float
    edge: float
    center_distance: float
    regularization: float


@dataclass(frozen=True)
class OptimizationResult:
    state: ProgramState
    history: tuple[OptimizationStep, ...]
    initial_loss: float
    final_loss: float
    converged: bool
    nan_detected: bool = False


def _resize_map(value: Tensor, size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    tensor = value.detach().to(device=device, dtype=dtype)
    if tensor.shape != (size, size):
        tensor = F.interpolate(
            tensor[None, None], size=(size, size), mode="bilinear", align_corners=False
        )[0, 0]
    return tensor


def _move_paths(
    paths: list[TensorPath] | None, device: torch.device, dtype: torch.dtype
) -> list[TensorPath] | None:
    if paths is None:
        return None
    return [
        replace(
            path,
            points=path.points.detach().to(device=device, dtype=dtype),
            stroke_width=path.stroke_width.detach().to(device=device, dtype=dtype),
            double_line_spacing=(
                path.double_line_spacing.detach().to(device=device, dtype=dtype)
                if path.double_line_spacing is not None
                else None
            ),
        )
        for path in paths
    ]


def optimize_continuous(
    state: ProgramState,
    target: ProgramState | OptimizationTarget,
    *,
    config: OptimizationConfig | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> OptimizationResult:
    """Optimize all continuous parameters while preserving discrete topology."""

    resolved = config or OptimizationConfig()
    model = ContinuousProgram(state, device=device, dtype=dtype)
    target_model = (
        ContinuousProgram(target, device=device, dtype=dtype, trainable=False)
        if isinstance(target, ProgramState)
        else None
    )
    history: list[OptimizationStep] = []
    initial_loss: float | None = None
    converged = False
    final_loss = float("inf")

    for size, steps in resolved.stages:
        if steps <= 0:
            continue
        optimizer = torch.optim.Adam(model.parameters(), lr=resolved.learning_rate)
        best = torch.inf
        best_parameters: dict[str, Tensor] | None = None
        stale = 0
        if target_model is not None:
            with torch.no_grad():
                target_render = target_model.render(
                    size,
                    size,
                    edge_temperature=resolved.edge_temperature,
                    centerline_temperature=resolved.centerline_temperature,
                )
                target_paths = target_model.paths()
                target_centerline_points = None
        else:
            target_render = SoftRender(
                foreground=_resize_map(target.foreground, size, model.device_hint, dtype),
                edge=(
                    _resize_map(target.edge, size, model.device_hint, dtype)
                    if target.edge is not None
                    else torch.empty(0, device=model.device_hint, dtype=dtype)
                ),
                centerline=torch.empty(0, device=model.device_hint, dtype=dtype),
                distance=(
                    _resize_map(target.centerline_distance, size, model.device_hint, dtype)
                    if target.centerline_distance is not None
                    else torch.empty(0, device=model.device_hint, dtype=dtype)
                ),
            )
            target_paths = _move_paths(target.paths, model.device_hint, dtype)
            target_centerline_points = (
                target.centerline_points.detach().to(device=model.device_hint, dtype=dtype)
                if target.centerline_points is not None
                else None
            )

        for iteration in range(steps):
            optimizer.zero_grad(set_to_none=True)
            prediction = model.render(
                size,
                size,
                edge_temperature=resolved.edge_temperature,
                centerline_temperature=resolved.centerline_temperature,
            )
            terms = reconstruction_terms(
                prediction,
                target_render,
                predicted_paths=model.paths(),
                target_paths=target_paths,
                target_centerline_points=target_centerline_points,
                image_weight=resolved.image_weight,
                edge_weight=resolved.edge_weight,
                center_distance_weight=resolved.center_distance_weight,
                distance_temperature=resolved.centerline_temperature,
                samples_per_segment=resolved.samples_per_segment,
            )
            regularization = geometric_regularizer(
                model,
                connection_weight=resolved.connection_weight,
                residual_weight=resolved.residual_weight,
                bounds_weight=resolved.bounds_weight,
            )
            total = terms.total + regularization
            if not torch.isfinite(total):
                raise FloatingPointError("continuous optimization produced a non-finite loss")
            total.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if any(not torch.isfinite(gradient).all() for gradient in gradients):
                raise FloatingPointError("continuous optimization produced a non-finite gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), resolved.gradient_clip_norm)

            current = float(total.detach().cpu())
            if initial_loss is None:
                initial_loss = current
            if current < float(best):
                best_parameters = {
                    name: parameter.detach().clone()
                    for name, parameter in model.raw_parameters.items()
                }
            optimizer.step()
            history.append(
                OptimizationStep(
                    size,
                    iteration,
                    current,
                    float(terms.image.detach().cpu()),
                    float(terms.edge.detach().cpu()),
                    float(terms.center_distance.detach().cpu()),
                    float(regularization.detach().cpu()),
                )
            )
            if float(best) - current > resolved.early_stop_delta:
                best = current
                stale = 0
            else:
                stale += 1
            if stale >= resolved.early_stop_patience:
                converged = True
                break

        # Each finer stage starts from the best parameters at the preceding
        # resolution; losses from different raster sizes are not compared.
        if best_parameters is not None:
            with torch.no_grad():
                for name, value in best_parameters.items():
                    model.raw_parameters[name].copy_(value)
            final_loss = float(best)

    if not history:
        raise ValueError("optimization config must contain at least one positive-step stage")
    optimized = model.to_program_state()
    validate_program(optimized, raise_on_error=True)
    return OptimizationResult(
        state=optimized,
        history=tuple(history),
        initial_loss=float(initial_loss),
        final_loss=final_loss,
        converged=converged,
    )
