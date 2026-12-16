from .combined import algorithm, recover
from .refine import refine
from .terminal_guard import absorbs_observed_terminal


def recover_with_revision(
    image,
    config=None,
    *,
    observation=None,
    native_recovery=algorithm.search.recover_program,
    expand=True,
    tracker=None
):
    config = config or algorithm.configuration()
    if observation is None:
        observation = algorithm.prepare_observation(image, config)
    program, route, hypothesis = recover(
        image,
        config,
        terminal_guard=absorbs_observed_terminal,
        observation=observation,
        native_recovery=native_recovery,
        expand=expand,
        tracker=tracker,
    )
    features, _, _, events = observation
    changes = []
    if not events:
        program, changes = refine(program, features.foreground)
    return program, route, hypothesis, changes
