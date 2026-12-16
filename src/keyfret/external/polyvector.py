"""Python adapter for the official PolyVector Flow implementation.

The adapter deliberately does not reimplement the published C++ optimizer.
It invokes the official keypoint predictor and vectorizer, parses their SVG
polyline output, and converts that output into one fixed primitive cover for
the common grammar-recovery backend.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Iterable
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage

from keyfret.graph.cover import InitialCover
from keyfret.graph.primitive_graph import (
    CandidateKind,
    PrimitiveCandidate,
    PrimitiveGraph,
    _make_candidate,
)
from keyfret.graph.relations import infer_relations
from keyfret.preprocess.pipeline import ObservationFeatures
from keyfret.program.types import Point2


_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class PolyVectorFlowConfig:
    """Locations and validation-fixed conversion settings."""

    repository: Path
    python_executable: Path | str = sys.executable
    checkpoint: Path | None = None
    vectorize_executable: Path | None = None
    timeout_seconds: float = 1800.0
    simplify_tolerance_px: float = 1.5
    minimum_segment_length: float = 0.005
    stitch_endpoint_tolerance: float = 0.005
    endpoint_tolerance: float = 0.015
    relation_score_threshold: float = 0.35


@dataclass(frozen=True)
class PolyVectorRun:
    svg_path: Path
    points_path: Path
    runtime_seconds: float
    keypoint_stdout: str
    vectorizer_stdout: str


def resolve_vectorize_executable(config: PolyVectorFlowConfig) -> Path:
    """Resolve explicit, native Windows, and upstream build layouts."""

    repository = Path(config.repository).resolve()
    if config.vectorize_executable is not None:
        return Path(config.vectorize_executable).resolve()
    executable_name = "vectorize.exe" if sys.platform == "win32" else "vectorize"
    candidates = (
        repository / "build-windows" / "Release" / executable_name,
        repository / "build-windows" / executable_name,
        repository / "build" / "Release" / executable_name,
        repository / "build" / executable_name,
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def _dimension(value: str | None) -> float | None:
    if value is None:
        return None
    match = _NUMBER.search(value)
    return float(match.group(0)) if match else None


def _svg_canvas(root: ET.Element) -> tuple[float, float, float, float]:
    view_box = root.attrib.get("viewBox")
    if view_box:
        values = [float(value) for value in _NUMBER.findall(view_box)]
        if len(values) == 4 and values[2] > 0 and values[3] > 0:
            return values[0], values[1], values[2], values[3]
    width = _dimension(root.attrib.get("width"))
    height = _dimension(root.attrib.get("height"))
    if width is None or height is None or width <= 0 or height <= 0:
        raise ValueError("PolyVector SVG requires a positive width/height or viewBox")
    return 0.0, 0.0, width, height


def _raw_polyline(element: ET.Element) -> np.ndarray:
    values = [
        float(value) for value in _NUMBER.findall(element.attrib.get("points", ""))
    ]
    if len(values) < 4 or len(values) % 2:
        return np.empty((0, 2), dtype=np.float64)
    points = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    keep = np.ones(len(points), dtype=bool)
    if len(points) > 1:
        keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9
    return points[keep]


def load_official_svg_polylines(
    svg_path: str | Path,
) -> tuple[tuple[Point2, ...], ...]:
    """Load normalized official SVG polylines without changing their geometry."""

    path = Path(svg_path).resolve()
    root = ET.parse(path).getroot()
    origin_x, origin_y, width, height = _svg_canvas(root)
    polylines: list[tuple[Point2, ...]] = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "polyline":
            continue
        raw = _raw_polyline(element)
        if len(raw) < 2:
            continue
        points = tuple(
            Point2(
                float(np.clip((x - origin_x) / width, 0.0, 1.0)),
                float(np.clip((y - origin_y) / height, 0.0, 1.0)),
            )
            for x, y in raw
        )
        if len(points) >= 2:
            polylines.append(points)
    if not polylines:
        raise ValueError(f"PolyVector SVG contains no usable polylines: {path}")
    return tuple(polylines)


def _direction(left: Point2, right: Point2) -> int:
    dx, dy = right.x - left.x, right.y - left.y
    if abs(dx) >= abs(dy):
        return 0 if dx >= 0 else 2
    return 3 if dy >= 0 else 1


def _split_backtracking_polyline(
    points: tuple[Point2, ...],
) -> tuple[tuple[Point2, ...], ...]:
    """Split immediate 180-degree reversals into executable primitives.

    Official PolyVector output can occasionally encode two overlapping graph
    edges as one polyline that walks to a vertex and immediately backtracks.
    The program IR intentionally forbids U-turns inside one prototype, so the
    reversal vertex must remain a primitive boundary.
    """

    if len(points) < 2:
        return ()
    paths: list[tuple[Point2, ...]] = []
    current = [points[0], points[1]]
    for point in points[2:]:
        incoming = _direction(current[-2], current[-1])
        outgoing = _direction(current[-1], point)
        delta = (outgoing - incoming) % 4
        if delta == 0:
            current[-1] = point
        elif delta == 2:
            paths.append(tuple(current))
            current = [current[-1], point]
        else:
            current.append(point)
    paths.append(tuple(current))
    return tuple(path for path in paths if len(path) >= 2)


def _point_distance(left: Point2, right: Point2) -> float:
    return hypot(left.x - right.x, left.y - right.y)


def _canonical_path_key(points: tuple[Point2, ...]) -> tuple[tuple[float, float], ...]:
    forward = tuple((round(point.x, 8), round(point.y, 8)) for point in points)
    backward = tuple(reversed(forward))
    return min(forward, backward)


def _deduplicate_polylines(
    polylines: Iterable[tuple[Point2, ...]],
) -> list[tuple[Point2, ...]]:
    unique: list[tuple[Point2, ...]] = []
    seen: set[tuple[tuple[float, float], ...]] = set()
    for points in polylines:
        key = _canonical_path_key(points)
        if key in seen:
            continue
        seen.add(key)
        unique.append(points)
    return unique


def _compress_polyline(points: Iterable[Point2]) -> tuple[Point2, ...]:
    compressed: list[Point2] = []
    for point in points:
        if compressed and _point_distance(compressed[-1], point) <= 1e-12:
            continue
        if len(compressed) >= 2 and _direction(
            compressed[-2], compressed[-1]
        ) == _direction(compressed[-1], point):
            compressed[-1] = point
        else:
            compressed.append(point)
    return tuple(compressed)


def run_official_polyvector(
    image_path: str | Path,
    output_svg: str | Path,
    work_directory: str | Path,
    config: PolyVectorFlowConfig,
) -> PolyVectorRun:
    """Run the official predictor and C++ vectorizer without a shell."""

    repository = Path(config.repository).resolve()
    image = Path(image_path).resolve()
    svg = Path(output_svg).resolve()
    work = Path(work_directory).resolve()
    checkpoint = (
        Path(config.checkpoint).resolve()
        if config.checkpoint is not None
        else repository / "prediction" / "best_model_checkpoint.pth"
    )
    executable = resolve_vectorize_executable(config)
    predictor = repository / "prediction" / "usemodel.py"
    required = {
        "repository": repository,
        "input image": image,
        "keypoint predictor": predictor,
        "checkpoint": checkpoint,
        "vectorizer executable": executable,
    }
    missing = [
        f"{label}: {path}" for label, path in required.items() if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "PolyVector Flow is not installed or built:\n" + "\n".join(missing)
        )
    work.mkdir(parents=True, exist_ok=True)
    svg.parent.mkdir(parents=True, exist_ok=True)
    points = work / f"{image.stem}.pts"
    started = time.perf_counter()
    keypoints = subprocess.run(
        [
            str(config.python_executable),
            str(predictor),
            "--model",
            str(checkpoint),
            "--input",
            str(image),
            "--output",
            str(points),
        ],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        timeout=config.timeout_seconds,
    )
    vectorization = subprocess.run(
        [str(executable), str(image), str(points), str(svg)],
        cwd=work,
        check=True,
        capture_output=True,
        text=True,
        timeout=config.timeout_seconds,
    )
    runtime = time.perf_counter() - started
    if not svg.exists():
        raise RuntimeError(f"PolyVector Flow did not produce the requested SVG: {svg}")
    return PolyVectorRun(
        svg_path=svg,
        points_path=points,
        runtime_seconds=runtime,
        keypoint_stdout=keypoints.stdout,
        vectorizer_stdout=vectorization.stdout,
    )


def _estimated_width_pixels(
    features: ObservationFeatures,
    points: Iterable[Point2],
) -> float:
    binary = features.foreground >= 0.5
    distances = ndimage.distance_transform_edt(binary)
    height, width = binary.shape
    values = []
    for point in points:
        row = int(np.clip(round(point.y * height - 0.5), 0, height - 1))
        column = int(np.clip(round(point.x * width - 0.5), 0, width - 1))
        if distances[row, column] > 0:
            values.append(float(2.0 * distances[row, column]))
    if values:
        return max(1.0, float(np.median(values)))
    foreground_values = distances[distances > 0]
    return (
        max(1.0, float(2.0 * np.median(foreground_values)))
        if foreground_values.size
        else 1.0
    )


def _fixed_graph(
    features: ObservationFeatures,
    polylines: tuple[tuple[Point2, ...], ...],
    config: PolyVectorFlowConfig,
) -> tuple[PrimitiveGraph, InitialCover]:
    candidates: dict[str, PrimitiveCandidate] = {}
    atomic_ids: list[str] = []
    path_ids: list[str] = []
    for path_index, points in enumerate(polylines):
        width_pixels = _estimated_width_pixels(features, points)
        atoms: list[str] = []
        for segment_index, (start, end) in enumerate(zip(points, points[1:])):
            atom_id = f"pv_seg_{path_index:04d}_{segment_index:03d}"
            candidates[atom_id] = _make_candidate(
                atom_id,
                CandidateKind.ATOMIC_SEGMENT,
                (start, end),
                (atom_id,),
                features.foreground,
                features.edge_map,
                width_pixels,
            )
            atomic_ids.append(atom_id)
            atoms.append(atom_id)
        if not atoms:
            continue
        path_id = f"pv_path_{path_index:04d}"
        candidates[path_id] = _make_candidate(
            path_id,
            CandidateKind.PATH,
            points,
            tuple(atoms),
            features.foreground,
            features.edge_map,
            width_pixels,
        )
        path_ids.append(path_id)
    if not path_ids:
        raise ValueError("PolyVector conversion produced no fixed primitive paths")

    for candidate_id, candidate in tuple(candidates.items()):
        overlaps = tuple(
            other_id
            for other_id, other in candidates.items()
            if other_id != candidate_id
            and bool(candidate.support_pixels & other.support_pixels)
        )
        candidates[candidate_id] = replace(candidate, overlaps=overlaps)

    relations = []
    for left_index, left_id in enumerate(path_ids):
        for right_id in path_ids[left_index + 1 :]:
            relations.extend(
                infer_relations(
                    candidates[left_id],
                    candidates[right_id],
                    endpoint_tolerance=config.endpoint_tolerance,
                    score_threshold=config.relation_score_threshold,
                )
            )
    foreground_pixels = frozenset(
        int(value) for value in np.flatnonzero(features.foreground >= 0.5)
    )
    graph = PrimitiveGraph(
        image_shape=features.foreground.shape,
        candidates=candidates,
        atomic_ids=tuple(atomic_ids),
        path_ids=tuple(path_ids),
        relations=tuple(relations),
        foreground_pixels=foreground_pixels,
        periodic_groups=(),
    )
    selected_support = [candidates[path_id].support_pixels for path_id in path_ids]
    covered = set().union(*selected_support) if selected_support else set()
    assignments = sum(len(support) for support in selected_support)
    coverage = len(covered & set(foreground_pixels)) / max(1, len(foreground_pixels))
    duplicate_ratio = max(0, assignments - len(covered)) / max(
        1, len(foreground_pixels)
    )
    cover = InitialCover(
        id="polyvector_fixed_cover",
        candidate_ids=tuple(path_ids),
        coverage=coverage,
        duplicate_ratio=duplicate_ratio,
        cost=(1.0 - coverage) + 0.05 * len(path_ids),
    )
    return graph, cover
