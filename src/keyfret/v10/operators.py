"""One-to-one matching restricted to each evaluated operator type."""

from keyfret.experiments import metrics
from keyfret.program.canonicalize import canonicalize_program
from keyfret.program.types import NodeType

KINDS = (NodeType.CONNECT, NodeType.REPEAT, NodeType.REFLECT, NodeType.ROTATE_REPEAT)
NAMES = dict(zip(KINDS, ("Connect", "Repeat", "Reflect", "RotateRepeat"), strict=True))


def operator_counts(program, reference, settings):
    program = canonicalize_program(program)
    occurrence = metrics._match_primitive_occurrences(
        program, reference, path_tolerance=settings["occurrence_tolerance"]
    )
    totals = {}
    for kind in KINDS:
        values = metrics.operator_metrics(
            program,
            reference,
            operator_type=kind,
            occurrence_match=occurrence,
            path_tolerance=settings["occurrence_tolerance"],
            parameter_tolerance=settings["operator_parameter_tolerance"],
            count_tolerance=settings["operator_count_tolerance"],
            scope_f1_threshold=settings["operator_scope_f1_threshold"],
        )
        totals[kind] = (
            int(values["operator_matches"]),
            int(values["predicted_operator_count"]),
            int(values["reference_operator_count"]),
        )
    return totals
