"""Full V10 recovery from a rectified observation."""

from pathlib import Path

import yaml

from keyfret.cli import _graph_config
from keyfret.config import load_config
from keyfret.experiments.runner import _base_recovery, _deep_merge
from keyfret.graph.primitive_graph import build_overcomplete_graph

from .periodic_units import better_band_program
from .recover import algorithm, recover_with_revision

ROOT = Path(__file__).resolve().parents[3]


def settings():
    study = yaml.safe_load((ROOT / "configs/v10.yaml").read_text(encoding="utf-8"))
    config = _deep_merge(
        load_config(ROOT / study["base_config"]), study["config_overrides"]
    )
    return study, config, _base_recovery(config)


def v10(
    image,
    observation,
    config,
    recovery,
    *,
    native_recovery=algorithm.search.recover_program,
    expand=True,
    refine_phase=True,
    tracker=None
):
    from .phase import select_phase_program

    features, route, period, events = observation
    program, _, hypothesis, rewrites = recover_with_revision(
        image,
        config,
        observation=observation,
        native_recovery=native_recovery,
        expand=expand,
        tracker=tracker,
    )
    band = None
    phase = {"selected": False, "reason": "existing_bridge_evidence"}
    if not events:
        program, band = better_band_program(
            program,
            lambda: algorithm.recover_from_observation(
                features, period, events, config, native_recovery=native_recovery
            )[0],
            features,
        )
        if refine_phase:
            program, phase = select_phase_program(
                program,
                features,
                lambda: build_overcomplete_graph(features, _graph_config(config)),
                recovery,
                tracker=tracker,
            )
        else:
            phase = {"selected": False}
    return program, dict(
        observation_route=route,
        selected_hypothesis=hypothesis,
        final_rewrites=rewrites,
        band_revision=band,
        phase=phase,
    )
