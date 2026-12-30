from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from odlab import api, library
from odlab.network import example
from odlab.simulation import available, demand
from odlab.study import Study, adjacency, neural_fit, study
from odlab.worker import dispatch


def test_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "runs", tmp_path)
    c = TestClient(api.app)

    def send(route, payload):
        return dispatch(c, {"route": route, "payload": payload})

    s = Study(network=example())
    s.network.lanes = {"0:1": 2}
    s.network.signals = [1]
    a = send("draft", {"name": "Experiment", "settings": s.model_dump()})
    s.seed += 1
    b = send("draft", {"name": "Experiment", "settings": s.model_dump()})
    assert len(send("library", {})) == 2
    assert send("open", a)["settings"]["seed"] == 42
    assert send("open", b)["settings"]["network"]["signals"] == [1]


@pytest.mark.parametrize("n", range(2, 9))
def test_sizes(n):
    net = example()
    net.zones = list(range(n))
    s = Study(network=net, size=16, test=4, horizon=300)
    assert len(demand(s, 42)) == n * (n - 1)
    r = study(s)
    assert all(len(v["estimates"][0]) == n * (n - 1) for v in r["rows"])


@pytest.mark.parametrize("diffuse", [False, True])
def test_neural(diffuse):
    n = example()
    x = np.ones((5, 12, 4))
    y = np.ones((5, 30))
    pred, _ = neural_fit(x, y, x[:1], adjacency(n, [0, 1, 2, 3]), 42, diffuse)
    assert pred.shape == (1, 30)


def test_transfer(tmp_path):
    ids = [uuid4(), uuid4()]
    for key, count in zip(ids, [3, 5]):
        n = example()
        n.zones = list(range(count))
        s = Study(network=n, size=16, test=4, horizon=300)
        study(s, cache=tmp_path / "datasets" / key.hex)
        (tmp_path / (key.hex + ".json")).write_text("{}")
    r = library.transfer(tmp_path, library.Pair(source=ids[0], target=ids[1]))
    assert r["size"] == 16 and r["test"] == 4
    assert all(v["traffic"] >= 0 for v in r["scores"])


@pytest.mark.skipif(not available(), reason="Needs SUMO")
def test_signals():
    n = example()
    n.zones = [0, 1, 2]
    n.lanes = {"0:1": 2}
    n.signals = [1]
    s = Study(network=n, engine="Micro", horizon=300)
    assert len(api.scene(s)["frames"]) == 300


def test_checkpoint(tmp_path):
    import json

    n = example()
    n.zones = [8, 42, 39]
    key = uuid4()
    s = Study(network=n, size=16, test=4, horizon=300, cadence=5, neural=True)
    r = study(s, cache=tmp_path / "datasets" / key.hex)
    (tmp_path / (key.hex + ".json")).write_text(json.dumps(r))
    for index in [5, 6]:
        request = library.Fresh(id=key, row=index, seed=813)
        a = library.fresh(tmp_path, request)
        assert a == library.fresh(tmp_path, request)
        assert len(a["predicted"]) == 6 and a["traffic"] >= 0


@pytest.mark.skipif(not available(), reason="Needs SUMO")
@pytest.mark.parametrize("engine", ["Micro", "Meso"])
def test_fleet_replay(engine):
    n = example()
    s = Study(network=n, engine=engine, trucks=25, reroute=30, horizon=300)
    scene = api.scene(s)
    assert [len(f) // 5 for f in scene["frames"][14::15]] == [
        sum(f) for f in api.run(s)["frames"]
    ]
