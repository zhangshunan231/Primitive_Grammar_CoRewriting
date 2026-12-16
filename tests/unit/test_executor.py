import pytest

from keyfret.program.executor import execute_program
from keyfret.synthetic import make_synthetic_program


def test_repeat_expands_to_requested_count():
    paths = execute_program(make_synthetic_program(42, "repeat"))
    assert len(paths) == 4
    starts = [path.points[0] for path in paths]
    assert [point.x for point in starts] == pytest.approx([0.08, 0.30, 0.52, 0.74])


def test_reflect_mirrors_across_vertical_axis():
    paths = execute_program(make_synthetic_program(42, "reflect"))
    assert len(paths) == 2
    assert paths[0].points[0].x == pytest.approx(0.12)
    assert paths[1].points[0].x == pytest.approx(0.88)


def test_rotate_repeat_expands_four_quadrants():
    paths = execute_program(make_synthetic_program(42, "rotate_repeat"))
    assert len(paths) == 4
    starts = [(path.points[0].x, path.points[0].y) for path in paths]
    expected = [(0.5, 0.16), (0.84, 0.5), (0.5, 0.84), (0.16, 0.5)]
    for actual, target in zip(starts, expected):
        assert actual == pytest.approx(target)
