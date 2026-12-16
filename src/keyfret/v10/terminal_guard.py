import numpy as np

from keyfret.experiments.metrics import (
    _match_primitive_occurrences,
    get_expanded_operator_support,
)
from keyfret.program.canonicalize import canonicalize_program
from keyfret.program.types import NodeType


def absorbs_observed_terminal(base, candidate, shape):
    global_kinds = {
        NodeType.REPEAT,
        NodeType.REFLECT,
        NodeType.ROTATE_REPEAT,
        NodeType.NEST,
    }
    if [
        node.node_type for node in base.nodes.values() if node.node_type in global_kinds
    ] != [NodeType.REPEAT]:
        return False
    base, candidate = canonicalize_program(base), canonicalize_program(candidate)
    repeat_nodes = [
        [node for node in state.nodes.values() if node.node_type is NodeType.REPEAT]
        for state in (base, candidate)
    ]
    if any(len(nodes) != 1 for nodes in repeat_nodes):
        return False
    old, new = (nodes[0] for nodes in repeat_nodes)
    if new.params["count"] != old.params["count"] + 1:
        return False
    image_scale = np.array(shape[::-1])
    v, w = (np.array(node.params["displacement"]) * image_scale for node in (old, new))
    if min(np.linalg.norm(v - w), np.linalg.norm(v + w)) > 1:
        return False
    new_paths, old_paths, matched = _match_primitive_occurrences(
        candidate,
        base,
        path_tolerance=3 / max(shape),
    )
    old_support = get_expanded_operator_support(base, old_paths, old)
    new_support = sorted(get_expanded_operator_support(candidate, new_paths, new))
    if (
        len(new_support) != new.params["count"]
        or len(old_support) != old.params["count"]
    ):
        return False
    retained = {matched.get(index) for index in new_support} & old_support
    if retained != old_support:
        return False
    return any(
        matched.get(index) is not None and matched[index] not in old_support
        for index in (new_support[0], new_support[-1])
    )
