"""DSL operator parameter helpers.

The executable semantics live in :mod:`keyfret.program.executor`; this module
keeps small typed parameter records available to rewrite code added later.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Translation:
    dx: float
    dy: float


@dataclass(frozen=True, slots=True)
class ReflectionAxis:
    orientation: str
    value: float
