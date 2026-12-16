from dataclasses import replace

from keyfret.program.types import NodeType

from . import algorithm
from .lattice import program_for_hypothesis, propose_hypotheses
from .transforms import propose_symmetries


def translation_candidates(baseline, features):
    periods, proposals, vertical = propose_hypotheses(baseline, features)
    states = []
    survivors = []
    seen = set()
    for candidate in proposals:
        key = candidate.pitch, candidate.first, candidate.count
        if key in seen:
            continue
        seen.add(key)
        program = program_for_hypothesis(baseline, candidate, features, vertical)
        states.append(program)
        survivors.append(candidate)
        if len(survivors) == 6:
            break
    return states, survivors, periods, vertical


GLOBAL_RELATIONS = {
    NodeType.REPEAT,
    NodeType.REFLECT,
    NodeType.ROTATE_REPEAT,
    NodeType.NEST,
}
SYMMETRY_CANDIDATES = {"reflection", "rotation", "mirrored_repeat"}


def select_expanded_candidates(
    base, features, events, period, config, graph=None, *, tracker=None
):
    recovery = algorithm._base_recovery(config)
    remaining = tracker.remaining(recovery.final_rerank_resolution) if tracker else None
    if remaining is not None and remaining < 2:
        return [base], ["observation_only"], 0, 0
    translations, slots, _, _ = translation_candidates(base, features)
    symmetries, _ = propose_symmetries(base, features)
    if remaining is not None:
        # Reserve one score for the base, then prefer translations before symmetries.
        limit = remaining - 1
        translations, slots = translations[:limit], slots[:limit]
        symmetries = symmetries[: limit - len(translations)]
    candidates = [base, *translations, *(state for state, _ in symmetries)]
    tags = [
        "observation_only",
        *("translation" for _ in slots),
        *(info["kind"] for _, info in symmetries),
    ]
    if len(candidates) == 1:
        return candidates, tags, 0, 0

    if graph is None:
        graph = algorithm.build_overcomplete_graph(
            features, algorithm._graph_config(config)
        )
    objective = algorithm.ProgramObjective(
        algorithm.search.observation_target(features),
        algorithm.build_atomic_reference_program(graph),
        tracker=tracker,
        config=replace(recovery.objective, resolution=recovery.final_rerank_resolution),
    )
    candidates = [objective(program) for program in candidates]
    best, records = algorithm.search.select_raster_equivalent_candidate(
        candidates, recovery
    )
    anchors = algorithm.visible_endpoints(candidates[0], features, events)
    supported = [
        event
        for event in events
        if algorithm.repeat_claims_witnesses(
            candidates[0], event, period, graph.image_shape
        )
    ]
    for candidate, record in zip(candidates, records, strict=True):
        record["claims_witnesses"] = algorithm.retains_endpoints(
            candidate, anchors, graph.image_shape
        ) and all(
            algorithm.repeat_claims_witnesses(
                candidate, event, period, graph.image_shape
            )
            for event in supported
        )
    guarded = algorithm.choose_with_witnesses(candidates, records, 0)
    return candidates, tags, best, guarded


def selection_policy(base, route, best_candidate=None):
    if any(node.node_type in GLOBAL_RELATIONS for node in base.nodes.values()):
        if route != "bridge" and best_candidate in SYMMETRY_CANDIDATES:
            return "unrestricted"
        return "observation_only"
    return "guarded" if route == "bridge" else "unrestricted"


def recover(
    image,
    config=None,
    *,
    terminal_guard=None,
    observation=None,
    native_recovery=algorithm.search.recover_program,
    expand=True,
    tracker=None
):
    config = config or algorithm.configuration()
    if observation is None:
        observation = algorithm.prepare_observation(image, config)
    features, route, period, events = observation
    base, graph = algorithm.recover_from_observation(
        features, period, events, config, native_recovery=native_recovery
    )
    if not expand:
        return base, route, "observation_only"
    if route == "bridge" and selection_policy(base, route) == "observation_only":
        return base, route, "observation_only"
    programs, tags, unrestricted, guarded = select_expanded_candidates(
        base, features, events, period, config, graph, tracker=tracker
    )
    choice = selection_policy(base, route, tags[unrestricted])
    index = {"guarded": guarded, "unrestricted": unrestricted, "observation_only": 0}[
        choice
    ]
    if (
        terminal_guard is not None
        and choice == "observation_only"
        and route != "bridge"
        and unrestricted == guarded
        and tags[guarded] == "translation"
        and terminal_guard(programs[0], programs[guarded], features.foreground.shape)
    ):
        return programs[guarded], route, "terminal_absorption"
    return programs[index], route, tags[index]
