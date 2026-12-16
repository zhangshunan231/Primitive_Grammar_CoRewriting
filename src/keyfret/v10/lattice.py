from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from keyfret.graph.cover import _canonical_path_frame
from keyfret.program.executor import execute_program
from keyfret.program.nodes import compose_node, instance_node, repeat_node
from keyfret.program.types import (
    InstanceTransform,
    PathPrototype,
    Point2,
    PrimitiveInstance,
    ProgramState,
)
from keyfret.program.validation import validate_program


@dataclass(frozen=True)
class Piece:
    points: tuple[tuple[float, float], ...]
    width: float
    double_spacing: float | None


@dataclass(frozen=True)
class Alignment:
    score: float
    first: int
    offsets: tuple[int | None, ...]
    support: tuple[float, ...]

    @property
    def last(self) -> int:
        return self.first + len(self.offsets) - 1


@dataclass(frozen=True)
class Hypothesis:
    quality: float
    pitch: int
    correlation: float
    first: int
    count: int
    aligned: int
    slot_support: tuple[float, ...]
    template: tuple[Piece, ...]


def clip_pieces(
    pieces, left: float, right: float, shift: float = 0.0
) -> tuple[Piece, ...]:
    if right <= left:
        return ()
    result = []
    for path in pieces:
        chain = []

        def finish():
            if len(chain) > 1:
                result.append(
                    Piece(
                        tuple((x + shift, y) for x, y in chain),
                        path.width,
                        path.double_spacing,
                    )
                )

        for a, b in zip(path.points, path.points[1:]):
            low, high = sorted((a[0], b[0]))
            segment = None
            if high - low <= 1e-6:
                if left <= a[0] < right:
                    segment = (a, b)
            else:
                ends = (max(low, left), min(high, right))
                if ends[1] - ends[0] > 0.04:
                    if a[0] > b[0]:
                        ends = ends[::-1]
                    segment = tuple((x, a[1]) for x in ends)
            if segment is None:
                finish()
                chain = []
            elif chain and math.dist(chain[-1], segment[0]) < 1e-5:
                chain.append(segment[1])
            else:
                finish()
                chain = list(segment)
        finish()
    return tuple(result)


def projected_pieces(program, shape, vertical) -> tuple[Piece, ...]:
    height, width = shape
    pieces = []
    for path in execute_program(program):
        points = tuple((point.x * width, point.y * height) for point in path.points)
        if vertical:
            points = tuple((y, x) for x, y in points)
        pieces.append(Piece(points, path.stroke_width, path.double_line_spacing))
    return tuple(pieces)


def template_rasters(template, height, pitch, scale):
    ink = Image.new("L", (pitch, height))
    center = Image.new("L", (pitch, height))
    ink_draw, center_draw = ImageDraw.Draw(ink), ImageDraw.Draw(center)
    for piece in template:
        ink_draw.line(
            piece.points,
            fill=255,
            width=max(1, round(piece.width * scale)),
            joint="curve",
        )
        center_draw.line(piece.points, fill=255, width=1)
    silhouette = np.asarray(ink) > 0
    spine = np.asarray(center) > 0
    return silhouette, spine


def candidate_periods(foreground, skeleton, x0, x1):
    band = foreground[:, x0 : x1 + 1]
    smooth_spine = ndimage.gaussian_filter(
        skeleton[:, x0 : x1 + 1].astype(np.float32), 1.2
    )
    span = band.shape[1]
    low, high = max(10, span // 10), span // 3
    if high < low + 2:
        return []

    def correlation(left, right):
        a = left - left.mean()
        b = right - right.mean()
        norm = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
        return float(np.sum(a * b)) / norm if norm > 0 else 0.0

    scores = []
    for step in range(low, high + 1):
        fg_corr = correlation(band[:, :-step], band[:, step:])
        skel_corr = correlation(smooth_spine[:, :-step], smooth_spine[:, step:])
        scores.append(float(0.72 * fg_corr + 0.28 * skel_corr))
    peaks = [
        i
        for i in range(1, len(scores) - 1)
        if scores[i] > scores[i - 1] and scores[i] >= scores[i + 1]
    ]
    peaks += [0] if scores[0] > scores[1] else []
    peaks += [len(scores) - 1] if scores[-1] > scores[-2] else []
    chosen = []
    for index in sorted(peaks, key=lambda i: scores[i], reverse=True):
        pitch = index + low
        if not np.isfinite(scores[index]) or scores[index] < 0.35:
            continue
        if any(abs(pitch - earlier) < 3 for earlier, _ in chosen):
            continue
        chosen.append((pitch, scores[index]))
        if len(chosen) == 3:
            break
    return chosen


def candidate_phases(soft, pitch, start, end):
    ink = soft.mean(axis=0)
    crossings = ndimage.uniform_filter1d(ink, size=3, mode="nearest")
    options = []
    for offset in range(pitch):
        positions = np.arange(start + offset, end + 1, pitch)
        if len(positions) >= 3:
            options.append(
                (float(np.median(crossings[positions])), (start + offset) % pitch)
            )
    first = max(0, start - 1) % pitch
    phases = [first]
    for _, phase in sorted(options):
        if all(
            min(abs(phase - prior), pitch - abs(phase - prior)) >= 4 for prior in phases
        ):
            phases.append(phase)
        if len(phases) == 3:
            break
    return phases


def slot_scores(soft, spine, spine_distance, silhouette, template_spine, starts, pitch):
    ink = silhouette.astype(np.float32)
    spine_positions = np.nonzero(template_spine)
    template_distance = ndimage.distance_transform_edt(~template_spine)
    scores = []
    for pos in starts:
        row = {}
        for offset in (-2, -1, 0, 1, 2):
            start = pos + offset
            if not 0 <= start <= soft.shape[1] - pitch:
                continue
            sl = slice(start, start + pitch)
            patch = soft[:, sl]
            iou = float(np.minimum(ink, patch).sum() / np.maximum(ink, patch).sum())
            nearby = spine_distance[:, sl][spine_positions]
            precision = float(np.mean(nearby <= 2.75))
            seen = spine[:, sl]
            recall = (
                float(np.mean(template_distance[seen] <= 2.75)) if seen.any() else 0.0
            )
            row[offset] = (0.55 * iou + 0.30 * precision + 0.15 * recall, precision)
        scores.append(row)
    return scores


def align_slots(scores) -> Alignment | None:
    prefixes: dict[tuple[int, int], Alignment] = {}
    best = None
    for index, slot in enumerate(scores):
        updated = {}

        def retain(key, alignment):
            if key not in updated or updated[key].score < alignment.score:
                updated[key] = alignment

        for offset, (support, precision) in slot.items():
            if support < 0.50 or precision < 0.65:
                continue
            value = support - 0.42 - 0.01 * abs(offset)
            retain((offset, 0), Alignment(value, index, (offset,), (support,)))
            for (prior_offset, misses), prior in prefixes.items():
                if abs(offset - prior_offset) <= 2:
                    retain(
                        (offset, misses),
                        Alignment(
                            prior.score + value - 0.025 * abs(offset - prior_offset),
                            prior.first,
                            (*prior.offsets, offset),
                            (*prior.support, support),
                        ),
                    )
        for (prior_offset, misses), prior in prefixes.items():
            # A partial cell can bridge two observed cells. Check for visible
            # evidence in that cell before allowing it inside a Repeat.
            if not misses and slot and max(value for value, _ in slot.values()) >= 0.34:
                weak = max(value for value, _ in slot.values())
                retain(
                    (prior_offset, 1),
                    Alignment(
                        prior.score - 0.19,
                        prior.first,
                        (*prior.offsets, None),
                        (*prior.support, weak),
                    ),
                )
        prefixes = updated
        for item in prefixes.values():
            observed = sum(offset is not None for offset in item.offsets)
            if (
                observed >= 3
                and item.offsets[-1] is not None
                and (best is None or item.score > best.score)
            ):
                best = item
    return best


def propose_hypotheses(program, features):
    height, width = features.foreground.shape
    y, x = np.where(features.foreground >= 0.52)
    if len(x) < 25:
        return [], [], False
    x0, x1 = map(int, np.percentile(x, [1, 99]))
    y0, y1 = map(int, np.percentile(y, [1, 99]))
    xspan, yspan = x1 - x0 + 1, y1 - y0 + 1
    vertical = yspan > xspan
    if max(xspan, yspan) < 1.40 * max(1, min(xspan, yspan)):
        return [], [], vertical
    foreground = features.foreground.T if vertical else features.foreground
    spine = features.centerline_mask.T if vertical else features.centerline_mask
    long0, long1 = (y0, y1) if vertical else (x0, x1)
    ink = np.clip((foreground - 0.24) / 0.76, 0, 1)
    distance = ndimage.distance_transform_edt(~spine)
    pieces = projected_pieces(program, (height, width), vertical)
    periods = candidate_periods(ink, spine, long0, long1)
    candidates = []
    for pitch, correlation in periods:
        band_width = foreground.shape[1]
        phases = candidate_phases(ink, pitch, long0, long1)
        for phase in phases:
            starts = [
                x
                for x in range(phase, band_width - pitch + 1, pitch)
                if x + pitch >= long0 + 0.4 * pitch and x <= long1 - 0.4 * pitch
            ]
            if len(starts) < 3:
                continue
            for exemplar in starts:
                template = clip_pieces(pieces, exemplar, exemplar + pitch, -exemplar)
                if not template:
                    continue
                silhouette, template_spine = template_rasters(
                    template, foreground.shape[0], pitch, max(height, width)
                )
                if int(template_spine.sum()) < pitch * 0.6:
                    continue
                scores = slot_scores(
                    ink, spine, distance, silhouette, template_spine, starts, pitch
                )
                alignment = align_slots(scores)
                if alignment is None:
                    continue
                keep = [offset for offset in alignment.offsets if offset is not None]
                start = starts[alignment.first] + int(round(float(np.median(keep))))
                count = len(alignment.offsets)
                if start < 0 or start + count * pitch > band_width:
                    continue
                coverage = min(1.0, count * pitch / (long1 - long0 + 1))
                if coverage < 0.63:
                    continue
                mean_support = float(np.mean(alignment.support))
                quality = 0.65 * mean_support + 0.25 * correlation + 0.2 * coverage
                candidates.append(
                    Hypothesis(
                        quality,
                        pitch,
                        correlation,
                        start,
                        count,
                        len(keep),
                        alignment.support,
                        template,
                    )
                )
    candidates.sort(key=lambda c: c.quality, reverse=True)
    return periods, candidates, vertical


def program_for_hypothesis(base, hypothesis, features, vertical):
    height, width = features.foreground.shape
    axis_limit = height if vertical else width
    pieces = projected_pieces(base, (height, width), vertical)
    state = ProgramState({}, {}, {}, "root")

    def add(paths):
        children = []
        for piece in paths:
            pixels = (
                ((y, x) for x, y in piece.points) if vertical else iter(piece.points)
            )
            points = tuple(Point2(x / width, y / height) for x, y in pixels)
            directions, lengths, origin, rotation, reflection = _canonical_path_frame(
                points
            )
            if any(length < 1e-8 for length in lengths):
                continue
            index = len(state.prototypes)
            proto_id, instance_id, node_id = f"p{index}", f"i{index}", f"n{index}"
            state.prototypes[proto_id] = PathPrototype(
                proto_id,
                directions,
                lengths,
                piece.width,
                piece.double_spacing,
            )
            state.instances[instance_id] = PrimitiveInstance(
                instance_id,
                proto_id,
                InstanceTransform(origin.x, origin.y, rotation, reflection),
            )
            state.nodes[node_id] = instance_node(node_id, instance_id)
            children.append(node_id)
        return children

    phase = hypothesis.first
    ending = phase + hypothesis.count * hypothesis.pitch
    shifted = tuple(
        Piece(
            tuple((x + phase, y) for x, y in piece.points),
            piece.width,
            piece.double_spacing,
        )
        for piece in hypothesis.template
    )
    template = add(shifted)
    assert template
    state.nodes["cell"] = compose_node("cell", template)
    step = hypothesis.pitch / axis_limit
    displacement = (0.0, step) if vertical else (step, 0.0)
    state.nodes["repeat"] = repeat_node(
        "repeat", "cell", count=hypothesis.count, displacement=displacement
    )
    residual = add(
        clip_pieces(pieces, 0.0, phase) + clip_pieces(pieces, ending, axis_limit)
    )
    state.nodes["root"] = compose_node("root", (*residual, "repeat"))
    validate_program(state, raise_on_error=True)
    return state
