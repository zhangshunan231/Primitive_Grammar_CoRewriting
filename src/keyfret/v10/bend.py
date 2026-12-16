from __future__ import annotations

import numpy as np


def uninterrupted_tracks(mask):
    """Track single foreground cross sections across unambiguous columns."""
    completed = []
    active = []
    for x, column in enumerate(mask.T):
        bounds = np.flatnonzero(np.diff(np.r_[False, column, False]))
        runs = list(zip(bounds[::2], bounds[1::2], strict=True))
        continuation = np.asarray(
            [
                [max(track[-1][1], lo) < min(track[-1][2], hi) for lo, hi in runs]
                for track in active
            ],
            dtype=bool,
        ).reshape(len(active), len(runs))
        new = []
        consumed = set()
        for i, track in enumerate(active):
            neighbors = np.flatnonzero(continuation[i])
            if len(neighbors) == 1 and continuation[:, neighbors[0]].sum() == 1:
                index = int(neighbors[0])
                lo, hi = runs[index]
                track.append((x, lo, hi))
                new.append(track)
                consumed.add(index)
            elif len(track) >= 17:
                completed.append(track)
        new.extend(
            [(x, lo, hi)] for i, (lo, hi) in enumerate(runs) if i not in consumed
        )
        active = new
    completed.extend(track for track in active if len(track) >= 17)
    return completed


def smooth_bumps(track, *, restore_profile=False):
    sections = np.asarray(track)
    width = sections[:, 2] - sections[:, 1]
    center = (sections[:, 1] + sections[:, 2] - 1) / 2
    if np.median(width) < 2:
        return []
    candidates = []
    for radius in (7, 9, 11):
        margin = radius - 2 if restore_profile else radius + 2
        for pos in range(margin, len(track) - margin):
            low, high = max(0, pos - radius), min(len(track) - 1, pos + radius)
            left = center[max(0, low - 2) : low + 1]
            right = center[high : min(len(track), high + 3)]
            anchors = np.r_[left, right]
            if len(anchors) < 4 or np.ptp(anchors) > 1:
                continue
            expected = float(np.median(anchors))
            area = slice(low, high + 1)
            delta = center[area] - expected
            amplitude = float(center[pos] - expected)
            if abs(amplitude) < 2.25 or abs(amplitude) > 4.25:
                continue
            change = np.abs(delta) >= 1.5
            if change.sum() < 5 or np.max(np.abs(np.diff(delta))) > 1:
                continue
            widths = width[area]
            if np.ptp(widths) > max(2, 0.35 * np.median(widths)):
                continue
            bump = amplitude * (
                0.5 + 0.5 * np.cos(np.pi * (np.arange(low, high + 1) - pos) / radius)
            )
            mismatch = float(np.mean(np.abs(delta - bump)))
            if mismatch > 0.44 or np.min(delta * np.sign(amplitude)) < -0.75:
                continue
            anchor_widths = np.r_[
                width[max(0, low - 2) : low + 1],
                width[high : min(len(track), high + 3)],
            ]
            expected_width = int(round(np.median(anchor_widths)))
            target_low = int(round(expected - (expected_width - 1) / 2))
            candidates.append(
                (
                    mismatch,
                    sections[area],
                    delta,
                    amplitude,
                    target_low,
                    target_low + expected_width,
                    sections[pos, 0],
                    radius,
                )
            )
    return candidates


def flatten_bends(foreground, *, restore_profile=False):
    mask = foreground >= 0.5
    result = foreground.copy()
    events = []
    for transpose in (False, True):
        source = foreground.T if transpose else foreground
        original = mask.T if transpose else mask
        output = result.T if transpose else result
        candidates = sorted(
            (
                entry
                for track in uninterrupted_tracks(original)
                for entry in smooth_bumps(track, restore_profile=restore_profile)
            ),
            key=lambda entry: (entry[0], -abs(entry[3])),
        )
        occupied = np.zeros_like(original)
        for (
            mismatch,
            sections,
            displacement,
            peak,
            target_low,
            target_high,
            _,
            _,
        ) in candidates:
            edits = []
            for (x, lo, hi), step in zip(sections, displacement, strict=True):
                if abs(step) < 0.75 and (
                    not restore_profile or (lo, hi) == (target_low, target_high)
                ):
                    continue
                y0 = max(
                    0,
                    int(np.floor(min(lo, target_low if restore_profile else lo - step)))
                    - 1,
                )
                y1 = min(
                    source.shape[0],
                    int(np.ceil(max(hi, target_high if restore_profile else hi - step)))
                    + 1,
                )
                ys = np.arange(y0, y1)
                samples = ys + step
                if samples.min() < 0 or samples.max() > source.shape[0] - 1:
                    break
                mapped = np.interp(
                    samples, np.arange(source.shape[0]), source[:, x]
                ).astype(np.float32)
                around = (samples < lo - 0.75) | (samples > hi - 0.25)
                if occupied[ys, x].any() or (
                    not restore_profile and np.any(mapped[around] >= 0.5)
                ):
                    break
                if original[ys[(ys < lo) | (ys >= hi)], x].any():
                    break
                if restore_profile:
                    mid = (ys >= target_low) & (ys < target_high)
                    mapped[mid] = np.maximum(mapped[mid], 0.55)
                    mapped[~mid] = np.minimum(mapped[~mid], 0.45)
                edits.append((ys, int(x), mapped))
            else:
                n = sum(
                    np.count_nonzero((value >= 0.5) != original[ys, x])
                    for ys, x, value in edits
                )
                if n < 18:
                    continue
                for ys, x, value in edits:
                    output[ys, x] = value
                    occupied[ys, x] = True
                events.append(
                    {
                        "axis": "vertical" if transpose else "horizontal",
                        "peak_px": peak,
                        "profile_residual_px": mismatch,
                        "mask_pixels": int(n),
                    }
                )
    return result, {
        "changed_pixels": int((result != foreground).sum()),
        "events": events,
    }


def flatten_local_field(foreground):
    """Estimate a smooth shared displacement around a visibly bent stroke."""
    mask = foreground >= 0.5
    result = foreground.copy()
    touched = np.zeros_like(mask)
    events = []
    for transpose in (False, True):
        source = foreground.T if transpose else foreground
        original = mask.T if transpose else mask
        output = result.T if transpose else result
        used = touched.T if transpose else touched
        candidates = sorted(
            (
                entry
                for track in uninterrupted_tracks(original)
                for entry in smooth_bumps(track, restore_profile=True)
            ),
            key=lambda entry: (entry[0], -abs(entry[3])),
        )
        h, w = source.shape
        for mismatch, sections, delta, peak, low, high, along, radius in candidates:
            normal = (low + high - 1) / 2
            amplitude = float(np.clip(abs(peak), 2.25, 4))
            plateau = (high - low) / 2 + 2.5
            taper = 8.0
            ys = np.arange(
                max(0, int(np.floor(normal - plateau - taper - 3))),
                min(h, int(np.ceil(normal + plateau + taper + 3))),
            )
            xs = np.arange(max(0, along - radius), min(w, along + radius + 1))
            window = np.ix_(ys, xs)
            if used[window].any():
                continue
            horizontal_deflection = (
                np.sign(peak)
                * amplitude
                * (0.5 + 0.5 * np.cos(np.pi * (xs - along) / radius))
            )
            distance = np.clip((abs(ys - normal) - plateau) / taper, 0, 1)
            cross_weight = 0.5 + 0.5 * np.cos(np.pi * distance)
            observed_positions = (
                ys[:, None] - cross_weight[:, None] * horizontal_deflection[None, :]
            )
            assert (np.diff(observed_positions, axis=0) > 0).all()
            candidate = np.stack(
                [
                    np.interp(
                        np.interp(ys, observed_positions[:, k], ys), ys, source[ys, x]
                    )
                    for k, x in enumerate(xs)
                ],
                axis=1,
            ).astype(np.float32)
            altered = (candidate >= 0.5) != original[window]
            if altered.sum() < 18:
                continue
            output[window] = candidate
            used[window] = True
            events.append(
                {
                    "axis": "vertical" if transpose else "horizontal",
                    "peak_px": peak,
                    "profile_residual_px": mismatch,
                    "mask_pixels": int(altered.sum()),
                }
            )
    return result, {
        "changed_pixels": int((result != foreground).sum()),
        "events": events,
    }
