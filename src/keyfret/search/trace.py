"""JSONL-compatible trace records for reproducible search runs."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class SearchTrace:
    records: list[dict[str, Any]] = field(default_factory=list)

    def append(self, event: str, **values: Any) -> None:
        self.records.append({"event": event, **values})

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
