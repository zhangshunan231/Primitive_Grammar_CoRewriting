from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from .consensus import estimate_period


def aligned_donors(mask, foreground, pitch):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return []
    start, stop = map(int, np.percentile(cols, (1, 99)))
    stop += 1
    h, w = mask.shape
    donors = []
    for cell in (-3, -2, -1, 1, 2, 3):
        best = None
        for error in (0, -1, 1, -2, 2, -3, 3):
            dx = cell * pitch + error
            left = max(start + 2, start + 2 - dx)
            right = min(stop - 2, stop - 2 - dx)
            if right - left < 0.85 * pitch:
                continue
            for dy in (0, -1, 1):
                top, bottom = max(0, -dy), min(h, h - dy)
                a = mask[top:bottom, left:right]
                b = mask[top + dy : bottom + dy, left + dx : right + dx]
                union = np.count_nonzero(a | b)
                agreement = np.count_nonzero(a & b) / max(union, 1)
                if best is None or agreement > best[0]:
                    best = agreement, dy, dx, left, right
        if best is None or best[0] < 0.73:
            continue
        _, dy, dx, left, right = best
        value = np.roll(foreground, (-dy, -dx), axis=(0, 1))
        ink = value >= 0.5
        joint = ndimage.uniform_filter((mask & ink).astype(np.float32), 25) * 625
        joint -= ndimage.uniform_filter((mask & ink).astype(np.float32), 13) * 169
        either = ndimage.uniform_filter((mask | ink).astype(np.float32), 25) * 625
        either -= ndimage.uniform_filter((mask | ink).astype(np.float32), 13) * 169
        eligible = (joint >= 0.79 * either) & (joint >= 10)
        eligible[:, : left + 6] = False
        eligible[:, right - 6 :] = False
        eligible[:2] = False
        eligible[-2:] = False
        donors.append((value, eligible))
    return donors


def straight_profile(source, expected, supported, error, bounds):
    y0, y1, x0, x1 = bounds
    if x0 < 6 or x1 + 6 > source.shape[1] or not 4 <= x1 - x0 <= 22:
        return None
    lo, hi = max(0, y0 - 6), min(source.shape[0], y1 + 6)
    left = source[lo:hi, x0 - 6 : x0 - 2]
    right = source[lo:hi, x1 + 2 : x1 + 6]
    stable = (left.sum(axis=1) >= 3) & (right.sum(axis=1) >= 3)
    runs, _ = ndimage.label(stable)
    usable = []
    for (run,) in ndimage.find_objects(runs):
        a, b = lo + run.start, lo + run.stop
        if not 2 <= b - a <= 14 or y0 < a - 4 or y1 > b + 4:
            continue
        if np.any(~source[max(0, a - 1) : b + 1, x0:x1].any(axis=0)):
            continue
        outer_low, outer_high = max(0, a - 3), min(source.shape[0], b + 3)
        pixels = np.s_[outer_low:outer_high, x0:x1]
        model = np.zeros_like(source[pixels])
        model[a - outer_low : b - outer_low] = True
        vote = supported[pixels]
        actual = expected[pixels]
        if vote[model].mean() < 0.72 or np.mean(actual[model]) < 0.90:
            continue
        if np.any(vote & (model != actual)):
            continue
        change = error[pixels] & (model == actual)
        if change.sum() >= 7 and change.any(axis=0).sum() >= 5:
            usable.append((int(change.sum()), pixels, change))
    if not usable:
        return None
    _, pixels, change = max(usable, key=lambda row: row[0])
    return pixels, change


def rectify_local_geometry(foreground):
    mask = foreground >= 0.5
    period = estimate_period(foreground, skeletonize(mask))
    if period is None or period[1] < 0.86:
        return foreground, {"changed_pixels": 0}
    pitch, correlation, vertical_period = period
    source = mask.T if vertical_period else mask
    initial = foreground.T if vertical_period else foreground
    donors = aligned_donors(source, initial, pitch)
    if len(donors) < 2:
        return foreground, {"changed_pixels": 0}
    # A local region has to disagree with at least two individually aligned
    # copies. Disagreement across otherwise matching copies vetoes the edit.
    values = np.stack([value for value, _ in donors])
    valid = np.stack([eligible for _, eligible in donors])
    yes = ((values >= 0.5) & valid).sum(axis=0)
    no = ((values < 0.5) & valid).sum(axis=0)
    supported = ((yes >= 2) & (no == 0)) | ((no >= 2) & (yes == 0))
    expected = np.where(supported, yes >= 2, source)
    error = supported & (expected != source)
    clusters, _ = ndimage.label(
        ndimage.binary_dilation(error, iterations=2),
        structure=np.ones((3, 3), dtype=bool),
    )
    revised = initial.copy()
    chosen = np.zeros_like(source)
    for label, (ys, xs) in enumerate(ndimage.find_objects(clusters), 1):
        cluster_error = error[ys, xs] & (clusters[ys, xs] == label)
        if not 7 <= cluster_error.sum() <= 100:
            continue
        ry, rx = np.nonzero(cluster_error)
        bounds = [
            int(ys.start + ry.min()),
            int(ys.start + ry.max() + 1),
            int(xs.start + rx.min()),
            int(xs.start + rx.max() + 1),
        ]
        if max(bounds[1] - bounds[0], bounds[3] - bounds[2]) > 22:
            continue
        relevant = np.zeros_like(error)
        relevant[ys, xs] = cluster_error
        for transpose in (False, True):
            inputs = (source, expected, supported, relevant)
            if transpose:
                inputs = tuple(value.T for value in inputs)
            selection = straight_profile(
                *inputs, bounds[2:] + bounds[:2] if transpose else bounds
            )
            if selection is None:
                continue
            patch, change = selection
            selected = chosen.T if transpose else chosen
            selected[patch] |= change
            break
    # Single-pixel registration differences at a few edge samples should
    # not trigger a reconstruction of a complete local stroke cross section.
    if chosen.sum() < 18:
        chosen[:] = False
    if chosen.any():
        sites = valid[:, chosen]
        votes = np.where(sites, values[:, chosen], 0)
        revised[chosen] = votes.sum(axis=0) / sites.sum(axis=0)
        assert np.array_equal(revised[chosen] >= 0.5, expected[chosen])
    return revised.T if vertical_period else revised, {
        "changed_pixels": int(chosen.sum()),
        "period_px": pitch,
        "period_correlation": correlation,
        "available_donors": len(donors),
    }
