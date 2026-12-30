import json
from uuid import uuid4
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient

from odlab import api, worker
from odlab.network import example
from odlab.routes import route_mlp
from odlab.simulation import available, demand, schedule, simulate, write_project
from odlab.study import Study, study


def test_shared_regressor():
    rng = np.random.default_rng(10)
    x = rng.normal(size=(5, 6, 9))
    y = rng.integers(1, 15, size=(5, 6))
    query = rng.normal(size=(2, 12, 9))
    a = route_mlp(x, y, query, 42)
    assert a.shape == (2, 12) and (a >= 0).all()
    np.testing.assert_allclose(
        a[:, ::-1], route_mlp(x, y, query[:, ::-1].copy(), 42), rtol=1e-5
    )


def test_driver_config(tmp_path):
    s = Study(
        network=example(),
        engine="Micro",
        horizon=120,
        headway=1.6,
        gap=3.1,
        departure_percent=20,
        concentration=0.2,
    )
    y = demand(s, 12)
    trips = schedule(s, y, 12)
    assert max(t for t, _ in trips) < 24
    paths = list(s.network.paths())
    write_project(tmp_path, s, paths, trips, 12, y)
    xml = ET.parse(tmp_path / "trips.rou.xml")
    assert xml.find("vType").attrib["tau"] == "1.6"
    assert xml.find("vType").attrib["minGap"] == "3.1"
    assert xml.find("vehicle").attrib["type"] == "passenger"
    if available():
        assert simulate(s, paths, y, 12, tmp_path).sum() > 0


def test_reopen_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "runs", tmp_path)
    ids = [uuid4().hex for _ in range(2)]
    for i, key in enumerate(ids):
        result = study(
            Study(network=example(), size=5, test=1, horizon=60, seed=43 + i)
        )
        (tmp_path / (key + ".json")).write_text(json.dumps(result))
    with TestClient(api.app) as client:
        for _ in range(2):
            reports = worker.dispatch(
                client, dict(route="compare", payload={"ids": ids})
            )
            assert [r["id"] for r in reports] == ids
            assert reports[1]["scores"][0]["traffic"] >= 0
        assert worker.dispatch(client, dict(route="comparisons", payload={})) == [ids]
        with pytest.raises(ValueError):
            worker.dispatch(client, dict(route="compare", payload={"ids": ids * 2}))
