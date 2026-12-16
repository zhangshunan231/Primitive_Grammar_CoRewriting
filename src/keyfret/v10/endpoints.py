import numpy as np
from scipy.spatial import cKDTree

from keyfret.experiments.metrics import primitive_boundary_points


def choose_with_witnesses(states, records, fallback):
    eligible = [
        index
        for index, record in enumerate(records)
        if record["eligible"] and record["claims_witnesses"]
    ]
    return min(
        eligible,
        default=fallback,
        key=lambda index: (
            records[index]["selection_score"],
            records[index]["reconstruction"],
            states[index].energy,
            records[index]["signature"],
        ),
    )


def visible_endpoints(state, features, events):
    h, w = features.foreground.shape
    scale = np.asarray([w, h])
    observed = (
        np.asarray([(point.x, point.y) for point in features.endpoints]).reshape(-1, 2)
        * scale
    )
    if not len(observed):
        return np.empty((0, 2))
    for event in events:
        y0, y1, x0, x1 = event["bbox_yx"]
        x, y = observed.T
        nearby = (x0 - 3 <= x) & (x <= x1 + 3) & (y0 - 3 <= y) & (y <= y1 + 3)
        observed = observed[~nearby]
    predicted = primitive_boundary_points(state) * scale
    return (
        observed[cKDTree(predicted).query(observed)[0] <= 3]
        if len(predicted)
        else np.empty((0, 2))
    )


def retains_endpoints(state, anchors, shape):
    if not len(anchors):
        return True
    prediction = primitive_boundary_points(state) * np.asarray(shape[::-1])
    return bool(len(prediction) and (cKDTree(prediction).query(anchors)[0] <= 3).all())
