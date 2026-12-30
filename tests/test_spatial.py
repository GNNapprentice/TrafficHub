from types import SimpleNamespace

import pytest

from odlab.spatial import RoadTransport


def test_distance_via_junctions():
    # Two close parallel roads with a connection at one end only.
    network = SimpleNamespace(
        points=[(0, 0), (100, 0), (100, 10), (0, 10)],
        roads=[(0, 1, 5), (1, 2, 10), (2, 3, 5), (1, 0, 5)],
    )
    solver = RoadTransport(network, [0, 2, 3])
    x, y = [1, 0, 0], [0, 1, 0]
    assert solver.distance(x, y) == 110
    assert solver.distance(y, x) == 110
    assert solver.distance(x, [1, 1, 0]) == 55
    assert solver.distance(x, [0, 0, 1]) == 100
    assert solver.distance(y, [0, 12, 0]) == 0
    assert solver.distance(y, [0, 0, 0]) is None
    for bad in ([1, 2], [-1, 1, 0], [0.5, 0, 0], [1, float("nan"), 0]):
        with pytest.raises(ValueError):
            solver.distance(x, bad)


def test_disconnected_components():
    network = SimpleNamespace(
        points=[(0, 0), (1, 0), (2, 0), (3, 0)], roads=[(0, 1, 5), (2, 3, 5)]
    )
    assert RoadTransport(network, [0, 1]).distance([1, 0], [0, 1]) is None
