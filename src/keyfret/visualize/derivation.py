"""Derivation graph export for recovered programs."""

from __future__ import annotations

import json
from pathlib import Path

from keyfret.program.types import NodeType, ProgramState


def derivation_dict(state: ProgramState) -> dict:
    return {
        "root_id": state.root_id,
        "nodes": [
            {
                "id": node.id,
                "type": node.node_type.value,
                "children": list(node.children),
                "params": node.params,
                **(
                    {"instance_id": node.params["instance_id"]}
                    if node.node_type is NodeType.INSTANCE
                    else {}
                ),
            }
            for node in sorted(state.nodes.values(), key=lambda item: item.id)
        ],
    }


def save_derivation(state: ProgramState, json_path: str | Path, dot_path: str | Path) -> None:
    json_target = Path(json_path)
    dot_target = Path(dot_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    dot_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(
        json.dumps(derivation_dict(state), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = ["digraph derivation {", "  rankdir=TB;"]
    for node in sorted(state.nodes.values(), key=lambda item: item.id):
        label = f"{node.id}\\n{node.node_type.value}".replace('"', '\\"')
        lines.append(f'  "{node.id}" [label="{label}"];')
        for child in node.children:
            lines.append(f'  "{node.id}" -> "{child}";')
    lines.append("}")
    dot_target.write_text("\n".join(lines) + "\n", encoding="utf-8")
