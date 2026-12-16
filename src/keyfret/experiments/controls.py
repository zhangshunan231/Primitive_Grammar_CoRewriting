"""Per-image controls for the common observation protocol."""

from dataclasses import replace

from keyfret.search import pipeline
from keyfret.search.objective import ScoreTracker
from keyfret.v10 import engine

PER_COVER = {"per_cover_b1_budget_matched": 1, "per_cover_b4_budget_matched": 4}
VARIANTS = {
    "full",
    "without_global_expansion",
    "without_phase_relocation",
    "without_both_modules",
    "no_prototype_assignment_rewrites",
    "sequential_recovery",
    *PER_COVER,
}


def infer_variant(variant, image, features, budget=None):
    """Run one control. Each call owns its counters and optional cached native search."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if (variant in PER_COVER) != (budget is not None):
        raise ValueError("Only per-cover variants require a Full score budget")
    _, config, recovery = engine.settings()
    tracker = ScoreTracker(
        budget["objective_evaluations"] if budget is not None else None
    )
    cores = []
    cached = None
    reused_calls = []

    def native(features, graph, covers, *, config):
        nonlocal cached
        independent_budget = None
        if variant == "sequential_recovery":
            config = replace(config, rewrite_mode="sequential_fixed")
        if budget is not None:
            if cached is not None:
                reused_calls.append(
                    "same v10 native recovery from the same common observation"
                )
                return cached
            config = replace(
                config,
                beam=replace(config.beam, beam_width=PER_COVER[variant]),
                greedy_per_initial_cover=True,
            )
            independent_budget = (
                budget["objective_evaluations"]["64"],
                budget["core_calls"][0]["192"],
            )
        before = tracker.counts.copy()
        result = pipeline.recover_program(
            features,
            graph,
            covers,
            config=config,
            tracker=tracker,
            independent_score_budget=independent_budget,
            reuse_terminal_score=budget is not None,
            exclude_assignment_rewrites=variant == "no_prototype_assignment_rewrites",
            skip_infeasible_reflections=True,
        )
        cores.append({key: tracker.counts[key] - before[key] for key in before})
        if budget is not None:
            cached = result
        return result

    program, audit = engine.v10(
        image,
        (features, "full", {}, []),
        config,
        recovery,
        native_recovery=native,
        tracker=tracker,
        expand=variant not in ("without_global_expansion", "without_both_modules"),
        refine_phase=variant
        not in ("without_phase_relocation", "without_both_modules"),
    )
    return program, {
        **audit,
        "objective_evaluations": tracker.counts,
        "core_calls": cores,
        "reused_core_calls": reused_calls,
    }
