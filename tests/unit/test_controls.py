from pathlib import Path

import numpy as np
import pytest
import yaml

from keyfret.experiments.controls import VARIANTS
from keyfret.experiments.metrics import operator_metrics
from keyfret.preprocess.pipeline import preprocess_image, soft_foreground
from keyfret.program.serialization import load_program
from keyfret.program.types import NodeType
from keyfret.search.objective import ScoreTracker
from keyfret.v10.engine import settings

ROOT = Path(__file__).resolve().parents[2]


def test_controls_match_release_configuration():
    config = yaml.safe_load(
        (ROOT / "configs/ablations.yaml").read_text(encoding="utf8")
    )
    assert set(config["variants"]) == VARIANTS
    _, _, search = settings()
    assert search.beam.beam_width == 4
    assert search.beam.pre_rank.caps.hierarchy == 0
    assert (
        search.initial_optimization_steps,
        search.proposal_optimization_steps,
        search.final_optimization_steps,
    ) == (0, 0, 0)


def test_score_limits_are_local_to_each_run_and_resolution():
    first = ScoreTracker({"64": 1, "192": 2})
    second = ScoreTracker()
    first.record(64)
    first.record(192)
    with pytest.raises(RuntimeError, match="exhausted"):
        first.record(64)
    assert first.remaining(192) == 1
    assert first.counts == {"64": 1, "192": 1}
    assert second.counts == {"64": 0, "192": 0}
    assert second.remaining(64) is None


def test_restricted_operator_counts_do_not_change_default_matching():
    path = ROOT / "data/synthetic/references/syn_0121.json"
    state = load_program(path)
    before = operator_metrics(state, state)
    assert before["operator_matches"] == 2
    for kind in (NodeType.CONNECT, NodeType.REPEAT):
        row = operator_metrics(state, state, operator_type=kind)
        assert row["operator_matches"] == row["predicted_operator_count"] == 1
        assert row["reference_operator_count"] == 1
    assert operator_metrics(state, state) == before


def test_foreground_callback_is_local_to_one_call():
    path = ROOT / "data/synthetic/images/syn_0014.png"
    original = preprocess_image(path)
    calls = []

    def foreground(gray, **options):
        calls.append(gray.shape)
        return soft_foreground(gray, **options)

    custom = preprocess_image(path, foreground_model=foreground)
    default = preprocess_image(path)
    assert len(calls) == 1
    np.testing.assert_array_equal(custom.foreground, original.foreground)
    np.testing.assert_array_equal(default.foreground, original.foreground)
