from keyfret.program.canonicalize import canonicalize_program
from keyfret.rewrite.base import RewriteProposal, apply_rewrite
from keyfret.search.pipeline import initialize_fixed_prototype_assignments
from keyfret.synthetic import make_flat_operator_program


def test_fixed_assignment_clusters_initial_similar_instances():
    state = make_flat_operator_program(42, "repeat")

    initialized = initialize_fixed_prototype_assignments(state)

    assert len({item.prototype_id for item in initialized.instances.values()}) == 1
    assert initialized.search_depth == 0
    assert initialized.rewrite_record is None


def test_split_creates_independent_frozen_prototypes():
    state = initialize_fixed_prototype_assignments(
        make_flat_operator_program(42, "repeat")
    )
    split = apply_rewrite(
        state,
        RewriteProposal(
            "split:test",
            "split",
            ("node_00",),
            metadata={"split_index": 2},
        ),
    )
    split = canonicalize_program(split)
    created = [
        instance
        for instance_id, instance in split.instances.items()
        if "split" in instance_id
    ]

    assert len(created) == 2
    assert len({instance.prototype_id for instance in created}) == 2
