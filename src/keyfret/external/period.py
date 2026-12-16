"""Period-aware endpoint stitching; runs on rectified PolyVector edges only.
Keep the previous adapter's centerline coordinates exactly. A traced chain
is provisional: do not commit joins across corresponding cell corners.
"""

from collections import Counter
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.fft import rfft, irfft, next_fast_len

from . import geometry


def period(mask, stroke):
    """Find translation along a band, normalizing only the overlapping strips."""
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    sub = mask[box]
    axis = int(sub.shape[0] > sub.shape[1])
    if axis:
        sub = sub.T
    height, n = sub.shape
    if n < 1.5 * height or n < 24:
        return axis, None, 0.0
    img = ndi.gaussian_filter(sub.astype(float), max(0.8, 0.16 * stroke))
    img -= img.mean(axis=1, keepdims=True)
    size = next_fast_len(2 * n)
    dot = irfft((abs(rfft(img, size, axis=1)) ** 2).sum(axis=0), size)[:n]
    energy = np.r_[0.0, np.cumsum(np.square(img).sum(axis=0))]
    norm = np.sqrt(np.maximum(1e-12, energy[n:0:-1] * (energy[-1] - energy[:n])))
    ac = dot / norm
    peaks = find_peaks(ac[: int(0.68 * n) + 1], prominence=0.10)[0]
    peaks = peaks[(peaks >= max(12, 3 * stroke)) & (peaks <= 0.55 * n)]
    if not len(peaks):
        return axis, None, 0.0
    best = ac[peaks].max()
    chosen = peaks[ac[peaks] >= max(0.30, best - 0.08)]
    if not len(chosen):
        return axis, None, float(best)
    k = int(chosen[0])
    return axis, float(k), float(ac[k])


def boundaries(z, pitch, conf, stroke):
    """Locate translated copies of the same sequence of edges. The
    coordinates of the two free ends can be truncated by the crop.
    """
    n = len(z) - 1
    if pitch is None or n < 3 or np.ptp(z[:, 0]) < 1.25 * pitch:
        return [], "none"
    step = np.diff(z, axis=0)
    dirs = np.sign(step[:, 0]) + 2 * np.sign(step[:, 1])
    choices = []
    for k in range(2, n // 2 + 1, 2):
        for start in range(n - 2 * k + 1):
            end = start + k
            errors = []
            while end + k <= n and np.array_equal(
                dirs[start : start + k], dirs[end : end + k]
            ):
                prev = z[end - k : end + 1]
                cur = z[end : end + k + 1]
                delta = cur - prev
                dx = np.median(delta[:, 0])
                if abs(abs(dx) - pitch) > 0.15 * pitch:
                    break
                if (
                    np.ptp(cur[:, 0]) > 1.30 * pitch
                    or np.ptp(prev[:, 0]) > 1.30 * pitch
                ):
                    break
                err = np.linalg.norm(delta - [np.sign(dx) * pitch, 0], axis=1)
                if np.median(err) > max(0.09 * pitch, 0.6 * stroke) or np.max(
                    err[1:-1]
                ) > max(0.18 * pitch, stroke):
                    break
                errors.append(float(np.mean(err) / pitch))
                end += k
                count = (end - start) // k
                if conf < 0.55 and count < 3:
                    continue
                # Prefer runs explaining the maximum number of observed turns,
                # then avoid producing two short tails on a partial cell.
                tails = int(start > 0) + int(end < n)
                score = (end - start, -tails, -np.mean(errors), -start)
                choices.append(
                    (score, [i for i in range(start, end + 1, k) if 0 < i < n])
                )
    if choices:
        return max(choices, key=lambda v: v[0])[1], "turns"
    # Partial cells can lack two complete copies. Only retain a boundary
    # where two internal corners agree in orientation and translation.
    if conf < 0.55:
        return [], "none"
    sign = 1 if z[-1, 0] >= z[0, 0] else -1
    candidates = []
    for i in range(1, n):
        for j in range(i + 2, n, 2):
            if not np.array_equal(dirs[i - 1 : i + 1], dirs[j - 1 : j + 1]):
                continue
            err = float(np.linalg.norm(z[j] - z[i] - [sign * pitch, 0]))
            if err > max(0.08 * pitch, 0.45 * stroke):
                continue
            if np.ptp(z[i : j + 1, 0]) > 1.25 * pitch:
                continue
            candidates.append((err, i, j))
    if not candidates:
        return [], "none"
    # Pick a single common phase. Do not cut at every turn within the cell.
    best = None
    for err, i, j in candidates:
        pivots = [i]
        while True:
            options = [(e, b) for e, a, b in candidates if a == pivots[-1]]
            if not options:
                break
            pivots.append(min(options)[1])
        cuts = [
            q
            for q in pivots
            if np.ptp(z[: q + 1, 0]) >= 0.35 * pitch
            and np.ptp(z[q:, 0]) >= 0.35 * pitch
        ]
        if not cuts:
            continue
        spans = [np.ptp(z[a : b + 1, 0]) for a, b in zip([0] + cuts, cuts + [n])]
        score = (len(cuts), -max(spans), -err)
        if best is None or score > best[0]:
            best = score, cuts
    return (best[1], "partial") if best else ([], "none")


def edges(lines):
    return Counter(
        (a.x, a.y, b.x, b.y) for line in lines for a, b in zip(line, line[1:])
    )


def convert(features, svg, config):
    chains, info = geometry.convert(features, svg, config)
    h, w = features.foreground.shape
    mask = features.foreground >= 0.5
    stroke = info["width_px"]
    axis, pitch, conf = period(mask, stroke)
    paths = []
    splits = []
    for i, line in enumerate(chains):
        z = np.array([(p.x * w, p.y * h) for p in line])
        if axis:
            z = z[:, ::-1]
        cuts, kind = boundaries(z, pitch, conf, stroke)
        if cuts:
            splits.append((i, kind, cuts))
        for a, b in zip([0] + cuts, cuts + [len(line) - 1]):
            paths.append(tuple(line[a : b + 1]))
    assert edges(paths) == edges(chains)
    info.update(
        previous_paths=len(chains),
        paths=len(paths),
        axis=axis,
        pitch=pitch,
        correlation=conf,
        new_boundaries=len(paths) - len(chains),
        cuts=splits,
    )
    return tuple(paths), info
