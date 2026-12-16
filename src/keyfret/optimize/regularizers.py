"""Geometric regularizers for fixed-topology optimization."""

from __future__ import annotations

import torch
from torch import Tensor

from keyfret.program.types import NodeType


def _endpoint(path, selector: object) -> Tensor:
    if selector in ("start", 0, "0"):
        return path.points[0]
    if selector in ("end", -1, "-1"):
        return path.points[-1]
    if isinstance(selector, int):
        return path.points[selector]
    raise ValueError(f"unsupported endpoint selector {selector!r}")


def connection_regularizer(model) -> Tensor:
    result = next(iter(model.parameters())).new_zeros(())
    for node_id, node in model.state.nodes.items():
        if node.node_type is not NodeType.CONNECT:
            continue
        left = model.node_paths(node.children[0])
        right = model.node_paths(node.children[1])
        if not left or not right:
            continue
        endpoint_a = _endpoint(left[-1], node.params.get("endpoint_a", "end"))
        endpoint_b = _endpoint(right[0], node.params.get("endpoint_b", "start"))
        result = result + torch.sum((endpoint_a - endpoint_b) ** 2)
    return result


def residual_regularizer(model) -> Tensor:
    values = model.residual_values()
    if not values:
        return next(iter(model.parameters())).new_zeros(())
    return torch.mean(torch.stack(values) ** 2)


def bounds_regularizer(model) -> Tensor:
    penalties = []
    for path in model.paths():
        penalties.append(torch.relu(-path.points) ** 2)
        penalties.append(torch.relu(path.points - 1.0) ** 2)
    return torch.cat([penalty.reshape(-1) for penalty in penalties]).mean()


def geometric_regularizer(
    model,
    *,
    connection_weight: float = 2.0,
    residual_weight: float = 4.0,
    bounds_weight: float = 0.1,
) -> Tensor:
    return (
        connection_weight * connection_regularizer(model)
        + residual_weight * residual_regularizer(model)
        + bounds_weight * bounds_regularizer(model)
    )
