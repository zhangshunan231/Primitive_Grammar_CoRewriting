from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import footprint_rectangle, skeletonize

NEIGHBORS = np.ones((3, 3), dtype=bool)


def guarded_horizontal(source, closed, line_width, kernel, distance):
    proposed = closed & ~source
    labels, _ = ndimage.label(proposed, structure=NEIGHBORS)
    repaired = np.zeros_like(source)
    accepted = []
    for label, slices in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = slices
        y0, y1 = ys.start, ys.stop
        x0, x1 = xs.start, xs.stop
        length, thickness = x1 - x0, y1 - y0
        if (
            x0 < 3
            or x1 + 3 > source.shape[1]
            or length >= kernel
            or thickness > max(3, 1.5 * line_width + 1)
        ):
            continue
        segment = labels[slices] == label
        if float(distance[slices][segment].max()) > kernel / 2:
            continue
        ends = []
        for i in np.flatnonzero(segment.any(axis=1)):
            columns = np.flatnonzero(segment[i])
            left, right = x0 + columns[0] - 1, x0 + columns[-1] + 1
            row = y0 + i
            if (
                source[row, left - 1 : left + 1].all()
                and source[row, right : right + 2].all()
            ):
                ends.append((row, left, right))
        if len(ends) < 0.8 * thickness:
            continue
        ya, yb = max(0, y0 - 1), min(source.shape[0], y1 + 1)
        xa, xb = x0 - 2, x1 + 2
        window = source[ya:yb, xa:xb]
        original_components, _ = ndimage.label(window, structure=NEIGHBORS)
        addition = labels[ya:yb, xa:xb] == label
        touches = ndimage.binary_dilation(addition, structure=NEIGHBORS) & window
        component_ids = set(np.unique(original_components[touches])) - {0}
        left_ids = {original_components[y - ya, x - xa] for y, x, _ in ends}
        right_ids = {original_components[y - ya, x - xa] for y, _, x in ends}
        if (
            len(component_ids) != 2
            or len(left_ids) != 1
            or len(right_ids) != 1
            or left_ids & right_ids
        ):
            continue
        repaired[slices] |= segment
        accepted.append({"bbox_yx": [y0, y1, x0, x1], "pixels": int(segment.sum())})
    return repaired, accepted


def bridge_mask(source):
    source = np.asarray(source, dtype=bool)
    thickness = ndimage.distance_transform_edt(source)
    values = thickness[skeletonize(source)]
    width = float(max(1, np.median(2 * values - 1))) if values.size else 1.0
    # A length-3 structuring element leaves a three-pixel gap open.
    kernel = int(np.clip(round(1.2 * width), 4, 5))
    h = ndimage.binary_closing(source, structure=footprint_rectangle((1, kernel)))
    v = ndimage.binary_closing(source, structure=footprint_rectangle((kernel, 1)))
    distances = ndimage.distance_transform_edt(~source)
    horizontal, h_events = guarded_horizontal(source, h, width, kernel, distances)
    vertical, v_events = guarded_horizontal(source.T, v.T, width, kernel, distances.T)
    merged = source | horizontal | vertical.T
    return merged, {
        "width_estimate_px": width,
        "kernel_px": kernel,
        "pixels_added_without_guard": int(np.count_nonzero((h | v) & ~source)),
        "pixels_added": int(np.count_nonzero(merged & ~source)),
        "bridges": [
            *[dict(event, direction="horizontal") for event in h_events],
            *[
                {
                    "direction": "vertical",
                    "bbox_yx": event["bbox_yx"][2:] + event["bbox_yx"][:2],
                    "pixels": event["pixels"],
                }
                for event in v_events
            ],
        ],
    }
