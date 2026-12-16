from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import footprint_rectangle, skeletonize

from .bridge import NEIGHBORS, guarded_horizontal
from .lattice import candidate_periods


def estimate_period(foreground, spine):
    rows, columns = np.nonzero(foreground >= 0.52)
    if len(rows) < 25:
        return None
    y0, y1 = map(int, np.percentile(rows, (1, 99)))
    x0, x1 = map(int, np.percentile(columns, (1, 99)))
    height, width = y1 - y0 + 1, x1 - x0 + 1
    if max(height, width) < 1.4 * min(height, width):
        return None
    along_rows = height > width
    ink = np.clip((foreground - 0.24) / 0.76, 0, 1)
    if along_rows:
        ink, spine = ink.T, spine.T
        x0, x1 = y0, y1
    candidates = candidate_periods(ink, spine, x0, x1)
    if not candidates or candidates[0][1] < 0.50:
        return None
    pitch, correlation = candidates[0]
    return pitch, correlation, along_rows


def connected_between_anchors(observed, target):
    # The corridor is oriented along the candidate stroke. Its two outer
    # columns at each end contain the observed target's anchor pixels.
    left = target[:, :2]
    right = target[:, -2:]
    labels, _ = ndimage.label(observed, structure=NEIGHBORS)
    left_hits = set(np.unique(labels[:, :2][left])) - {0}
    right_hits = set(np.unique(labels[:, -2:][right])) - {0}
    return bool(left_hits & right_hits)


def repeat_votes(source, bounds, width, pitch, along_rows):
    y0, y1, x0, x1 = bounds
    padding = int(np.clip(round(width), 5, 9))
    top, bottom = y0 - padding, y1 + padding
    left, right = x0 - padding, x1 + padding
    h, w = source.shape
    if top < 0 or bottom > h or left < 0 or right > w:
        return []
    extent = bottom - top if along_rows else right - left
    if extent + 4 >= pitch:
        return []

    reference = source[top:bottom, left:right]
    gap = (slice(padding - 1, padding + y1 - y0 + 1), slice(padding, padding + x1 - x0))
    corridor = (gap[0], slice(gap[1].start - 2, gap[1].stop + 2))
    context = np.ones(reference.shape, dtype=bool)
    context[gap] = False
    target_context = reference[context]
    if np.count_nonzero(target_context) < 12:
        return []

    votes = []
    horizon = (h if along_rows else w) // pitch
    for cell in range(-horizon, horizon + 1):
        if cell == 0:
            continue
        shift = cell * pitch
        best = None
        # A registration offset is selected using context with the gap excluded.
        for parallel_error in (0, -1, 1, -2, 2):
            for transverse_error in (0, -1, 1):
                offset = (shift + parallel_error, transverse_error)
                dy, dx = offset if along_rows else offset[::-1]
                if top + dy < 0 or bottom + dy > h or left + dx < 0 or right + dx > w:
                    continue
                copy = source[top + dy : bottom + dy, left + dx : right + dx]
                copy_context = copy[context]
                intersection = np.count_nonzero(target_context & copy_context)
                agreement = intersection / np.count_nonzero(
                    target_context | copy_context
                )
                if best is None or agreement > best[0]:
                    best = agreement, dy, dx, copy
        if best is None or best[0] < 0.72:
            continue
        agreement, dy, dx, donor = best
        observed = donor[corridor]
        target = reference[corridor]
        # Drop a copy with weak or occluded anchors. A matched copy with clear
        # anchors but a disconnected corridor instead votes to retain the gap.
        anchors = (slice(None), slice(0, 2)), (slice(None), slice(-2, None))
        if any(
            np.count_nonzero(observed[a] & target[a]) < max(1, 0.5 * target[a].sum())
            for a in anchors
        ):
            continue
        votes.append(
            {
                "cell": cell,
                "shift_yx": [dy, dx],
                "context_iou": agreement,
                "connected": connected_between_anchors(observed, target),
            }
        )
    return votes


def consensus_bridge(mask, foreground, spine):
    period = estimate_period(foreground, spine)
    if period is None:
        return mask.copy(), {"period": None, "events": []}
    pitch, correlation, along_rows = period
    thickness = ndimage.distance_transform_edt(mask)
    values = thickness[skeletonize(mask)]
    width = float(max(1, np.median(2 * values - 1))) if values.size else 1.0
    kernel = int(np.clip(round(1.2 * width), 4, 5))
    distance = ndimage.distance_transform_edt(~mask)
    result = mask.copy()
    events = []
    for vertical in (False, True):
        source = mask.T if vertical else mask
        output = result.T if vertical else result
        away = distance.T if vertical else distance
        closed = ndimage.binary_closing(
            source, structure=footprint_rectangle((1, kernel))
        )
        candidates, _ = guarded_horizontal(source, closed, width, kernel, away)
        labels, _ = ndimage.label(candidates, structure=NEIGHBORS)
        for label, slices in enumerate(ndimage.find_objects(labels), 1):
            ys, xs = slices
            bounds = [ys.start, ys.stop, xs.start, xs.stop]
            votes = repeat_votes(source, bounds, width, pitch, along_rows != vertical)
            accepted = sum(vote["connected"] for vote in votes) >= 2 and all(
                vote["connected"] for vote in votes
            )
            if accepted:
                output[slices] |= labels[slices] == label
            events.append(
                {
                    "bbox_yx": bounds[2:] + bounds[:2] if vertical else bounds,
                    "direction": "vertical" if vertical else "horizontal",
                    "votes": votes,
                    "accepted": accepted,
                }
            )
    return result, {
        "period": {
            "pitch": pitch,
            "correlation": correlation,
            "axis": "y" if along_rows else "x",
        },
        "events": events,
    }
