from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from keyfret.cli import _cover_config, _graph_config, _preprocess_config
from keyfret.config import load_config
from keyfret.experiments.runner import _base_recovery, _deep_merge
from keyfret.graph.cover import build_atomic_reference_program, generate_initial_covers
from keyfret.graph.primitive_graph import build_overcomplete_graph
from keyfret.preprocess import pipeline
from keyfret.preprocess.distance import centerline_distance
from keyfret.search import pipeline as search
from keyfret.search.objective import ProgramObjective

from .anchored_repeat import propose, repeat_claims_witnesses
from .bend import flatten_local_field
from .consensus import consensus_bridge
from .endpoints import choose_with_witnesses, retains_endpoints, visible_endpoints
from .geometry import rectify_local_geometry
from .photometry import reject_weak_foreground

ROOT = Path(__file__).resolve().parents[3]


def correct_observation(gray, foreground, polarity, threshold):
    corrected, info = reject_weak_foreground(gray, foreground, polarity, threshold)
    if info["changed_pixels"]:
        return "photometric", corrected, info
    corrected, info = flatten_local_field(foreground)
    if info["changed_pixels"]:
        return "bend_field", corrected, info
    corrected, info = rectify_local_geometry(foreground)
    if info["changed_pixels"]:
        return "geometric", corrected, info
    return "full", foreground, {}


def supported_bridges(mask, foreground, centerline):
    bridged, diagnostics = consensus_bridge(mask, foreground, centerline)
    events = []
    add = np.zeros_like(mask)
    for event in diagnostics["events"]:
        y0, y1, x0, x1 = event["bbox_yx"]
        span = y1 - y0 if event["direction"] == "vertical" else x1 - x0
        if event["accepted"] and span >= 3:
            events.append(event)
            add[y0:y1, x0:x1] |= (bridged & ~mask)[y0:y1, x0:x1]
    return mask | add, diagnostics["period"], events


def bridge_observation(features, preprocess_config):
    mask = features.foreground >= preprocess_config.foreground_threshold
    bridged, period, events = supported_bridges(
        mask, features.foreground, features.centerline_mask
    )
    if not events:
        return features, {}, []
    skeleton = pipeline.extract_skeleton_features(
        bridged.astype(np.float32),
        threshold=0.5,
        min_component_size=preprocess_config.min_component_size,
        sampling_step=preprocess_config.skeleton_sampling_step,
    )
    return (
        replace(
            features,
            centerline_mask=skeleton.mask,
            centerline_points=skeleton.points,
            centerline_distance=centerline_distance(skeleton.mask),
            endpoints=skeleton.endpoints,
            junctions=skeleton.junctions,
            breakpoint_candidates=skeleton.breakpoint_candidates,
            skeleton_chains=skeleton.chains,
        ),
        period,
        events,
    )


def choose_gap_program(result, features, graph, cover_config, recovery, period, events):
    original = list(result.beam)
    base, _ = search.select_raster_equivalent_candidate(original, recovery)
    existing = original[base]
    claims_scope = lambda state: any(
        repeat_claims_witnesses(state, event, period, graph.image_shape)
        for event in events
    )
    if claims_scope(existing):
        return existing
    objective = ProgramObjective(
        search.observation_target(features),
        build_atomic_reference_program(graph),
        config=replace(recovery.objective, resolution=recovery.final_rerank_resolution),
    )
    programs = original + [
        objective(program)
        for program, _ in propose(graph, features, cover_config, events, period)
    ]
    _, records = search.select_raster_equivalent_candidate(programs, recovery)
    anchors = visible_endpoints(existing, features, events)
    for program, record in zip(programs, records, strict=True):
        record["claims_witnesses"] = claims_scope(program)
        record["eligible"] = record["eligible"] and retains_endpoints(
            program, anchors, graph.image_shape
        )
    return programs[choose_with_witnesses(programs, records, base)]


def configuration():
    study = yaml.safe_load((ROOT / "configs/v10.yaml").read_text(encoding="utf-8"))
    return _deep_merge(
        load_config(ROOT / study["base_config"]), study["config_overrides"]
    )


def prepare_observation(image, config):
    preprocess_config = _preprocess_config(config, True)
    branch = "full"

    def foreground_model(gray, **kwargs):
        nonlocal branch
        foreground, polarity, threshold = pipeline.soft_foreground(gray, **kwargs)
        branch, corrected, _ = correct_observation(
            gray, foreground, polarity, threshold
        )
        return corrected, polarity, threshold

    features = pipeline.preprocess_image(
        image, config=preprocess_config, foreground_model=foreground_model
    )
    period, events = {}, []
    if branch == "full":
        features, period, events = bridge_observation(features, preprocess_config)
        if events:
            branch = "bridge"
    return features, branch, period, events


def recover_from_observation(
    features, period, events, config, *, native_recovery=search.recover_program
):
    graph = build_overcomplete_graph(features, _graph_config(config))
    cover_config = _cover_config(config)
    covers = generate_initial_covers(graph, cover_config)
    recovery = _base_recovery(config)
    result = native_recovery(features, graph, covers, config=recovery)
    program = (
        choose_gap_program(
            result, features, graph, cover_config, recovery, period, events
        )
        if events
        else result.best_state
    )
    return program, graph


def recover(image, config=None):
    config = config or configuration()
    features, branch, period, events = prepare_observation(image, config)
    program, _ = recover_from_observation(features, period, events, config)
    return program, branch
