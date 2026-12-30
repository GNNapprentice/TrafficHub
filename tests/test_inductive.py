import numpy as np
import pytest
import torch

from odlab.inductive import RouteGraph, graph_transfer, intervals, route_graph
from odlab.network import example


def graph(n):
    network = example()
    network.zones = network.zones[:n]
    return route_graph(network, list(range(len(network.roads))))


def test_route_order_equivariance():
    a = graph(4)
    assert torch.all(a.diag() == 0)
    assert torch.allclose(
        a.sum(1)[a.sum(1) > 0], torch.ones_like(a.sum(1)[a.sum(1) > 0])
    )
    x = torch.randn(3, 12, 13)
    net = RouteGraph(13)
    idx = torch.randperm(12)
    torch.testing.assert_close(net(x[:, idx], a[idx][:, idx]), net(x, a)[:, idx])
    assert torch.isfinite(net(x[:, :2], graph(2))).all()


def test_graph_draws_change_topology_and_reproduce():
    rng = np.random.default_rng(17)
    args = (
        rng.normal(size=(6, 6, 13)),
        rng.integers(1, 8, size=(6, 6)),
        graph(3),
        rng.normal(size=(3, 12, 13)),
        graph(4),
        12,
        40,
    )
    state = torch.get_rng_state()
    point, samples, count = graph_transfer(*args)
    assert torch.equal(state, torch.get_rng_state())
    assert point.shape == (3, 12)
    assert samples.shape == (64, 3, 12)
    assert (samples >= 0).all() and samples.sum(-1).max() <= 40.0001
    assert samples.std(0).mean() > 0
    repeated = graph_transfer(*args)
    np.testing.assert_array_equal(repeated[0], point)
    np.testing.assert_array_equal(repeated[1], samples)
    assert count == repeated[2]


def test_interval_penalty():
    draws = np.ones((64, 1, 3))
    report = intervals(draws, np.array([[0, 1, 3]]))
    assert report["coverage"] == pytest.approx(1 / 3)
    assert report["width"] == 0
    assert report["interval_score"] == 20


def test_target_labels_do_not_affect_replayed_estimates(tmp_path):
    from uuid import uuid4

    from odlab.library import Pair, transfer
    from odlab.study import Study, study

    pair = Pair(source=uuid4(), target=uuid4())
    for count, key in [(3, pair.source), (4, pair.target)]:
        network = example()
        network.zones = network.zones[:count]
        s = Study(network=network, size=4, test=1, horizon=65, cadence=5, demand=30)
        study(s, cache=tmp_path / "datasets" / key.hex)
        (tmp_path / (key.hex + ".json")).write_text("{}")
    before = transfer(tmp_path, pair)
    path = tmp_path / "datasets" / pair.target.hex / "0000.npz"
    with np.load(path) as f:
        data = dict(f)
    data["demand"] = data["demand"] + 20
    np.savez(path, **data)
    after = transfer(tmp_path, pair)
    assert len(before["scores"]) == 8
    for a, b in zip(before["scores"], after["scores"], strict=True):
        assert a["case_mae"] == b["case_mae"]
        assert a["od"] != b["od"]
