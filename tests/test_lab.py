import io
import json
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from odlab import api
from odlab.network import Network, example, osm
from odlab.simulation import Scenario, available, demand, free, schedule, simulate
from odlab.study import Study, study


def test_network():
    w = {
        "nodes": [0, 1, 2, 3, 0],
        "geometry": [
            dict(lon=x, lat=y)
            for x, y in [(0, 0), (0.01, 0), (0.01, 0.01), (0, 0.01), (0, 0)]
        ],
        "tags": {"highway": "residential", "oneway": "yes"},
    }
    net = osm({"elements": [w]}, [0, 0, 0.02, 0.02])
    assert len(net.roads) == 4 and len(list(net.paths())) == 12
    with pytest.raises(ValueError):
        Network(**{**net.model_dump(), "zones": [1, 2, 3, 3]})
    with pytest.raises(ValueError):
        osm({"elements": [w]}, [0, 0, 0.1, 0.2])


def test_schedule_and_cadence():
    s = Scenario(network=example(), cadence=5)
    paths = list(s.network.paths())
    y = demand(s, 123, 200)
    trips = schedule(s, y, 123)
    assert sum(y) == len(trips) == 200
    assert np.array_equal(np.bincount([p for t, p in trips], minlength=12), y)
    raw = free(s, paths, trips)
    assert raw.sum() > 0
    for c in [10, 15, 30, 60]:
        assert np.array_equal(
            raw[c // 5 - 1 :: c // 5],
            free(s.model_copy(update={"cadence": c}), paths, trips),
        )


def test_split():
    s = Study(network=example(), size=16, test=4)
    r = study(s)
    assert len(set(r["seeds"])) == 20
    assert len(r["rows"]) == 30
    for row in r["rows"]:
        assert row["mae"] == pytest.approx(
            np.abs(np.array(row["estimates"]) - r["truth"]).mean(), abs=0.001
        )
        if row["model"] == "Mean":
            labels = [demand(s, seed) for seed in r["seeds"][4 : 4 + row["size"]]]
            assert np.allclose(row["estimates"][0], np.mean(labels, axis=0).round(3))


def test_api(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "runs", tmp_path)
    c = TestClient(api.app)
    network = c.get("/api/start").json()["network"]
    cfg = {"network": network}
    assert c.post("/api/run", json=cfg).status_code == 403
    c.headers.update({"X-OD-Lab": "1"})
    assert c.post("/api/run", json={**cfg, "demand": 50000}).status_code == 422
    sim = c.post("/api/run", json=cfg).json()
    assert len(sim["frames"]) == 40
    zipped = ZipFile(io.BytesIO(c.post("/api/export", json=cfg).content))
    assert (
        json.loads(zipped.read("manifest.json"))["requestedODOffDiagonalRowMajor"]
        == sim["truth"]
    )
    assert len(ET.fromstring(zipped.read("trips.rou.xml")).findall("vehicle")) == 180
    key = c.post("/api/study", json={**cfg, "size": 16, "test": 4}).json()["id"]
    for _ in range(100):
        res = c.get("/api/study/" + key).json()
        if "result" in res:
            break
        time.sleep(0.02)
    assert len(res["result"]["truth"]) == 4
    assert key in c.get("/api/start").json()["history"]


@pytest.mark.skipif(not available(), reason="Eclipse SUMO binaries unavailable")
@pytest.mark.parametrize("engine", ["Micro", "Meso"])
def test_sumo(engine, tmp_path):
    s = Scenario(network=example(), engine=engine, seed=97)
    x = simulate(s, list(s.network.paths()), demand(s, 97), 97, tmp_path)
    assert x.shape == (40, len(s.network.roads)) and x.sum() > 0


@pytest.mark.parametrize("attr", ['lane="12_0"', 'edge="12"'])
def test_fcd_mapping(tmp_path, attr):
    from odlab.simulation import parse_fcd

    s = Scenario(network=example(), cadence=60, horizon=300)
    path = tmp_path / "vehicles.xml"
    path.write_text(
        "<fcd-export>"
        + "".join(
            f'<timestep time="{i * 60}.00"><vehicle {attr}/><vehicle lane=":7_0_0"/></timestep>'
            for i in range(6)
        )
        + "</fcd-export>"
    )
    x = parse_fcd(path, s)
    assert x.sum() == 5 and np.all(x[:, 12] == 1)


def test_boundary_ownership():
    s = Scenario(
        network=Network(
            points=[(0, 0), (50, 0), (50, 50), (0, 50)],
            roads=[(0, 1, 10), (1, 2, 10), (2, 3, 10), (3, 0, 10)],
            zones=[0, 1, 2, 3],
            source="square",
        ),
        cadence=5,
    )
    x = free(s, [[0, 1]], [(0, 0), (5, 0)])
    assert x[:3].tolist() == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]


def test_arbon_recording():
    from pathlib import Path
    import numpy as np

    data = json.loads(Path("results/arbon.json").read_text())
    net = Network(**data["settings"]["network"])
    assert (
        net.model_dump(mode="json")
        == json.loads(Path("web/src/arbon.json").read_text())["network"]
    )
    assert len(set(sum(net.paths(), []))) == 110
    frames = np.asarray(json.loads(Path("results/arbon-frames.json").read_text()))
    assert frames.shape == (40, 755) and frames.max() > 0
    assert len(data["rows"]) == 24
    for row in data["rows"]:
        err = np.asarray(data["truth"]) - np.asarray(row["estimates"])
        assert err.shape == (16, 12)
        assert abs(np.abs(err).mean() - row["mae"]) < 0.001


def test_replay_metric_and_integerization():
    from odlab.replay import compare, integer_od

    y = integer_od([0.49] * 12)
    assert y.sum() == 6 and set(y) == {0, 1}
    with pytest.raises(ValueError):
        integer_od([-1] * 12)
    obs = np.array([[2, 0], [1, 3]])
    moved = compare(obs, obs[:, ::-1])
    assert moved["volume"] == obs.sum(axis=1).tolist()
    assert moved["mae"] == moved["rmse"] == 2
    assert moved["timeline"] == [4, 4] and moved["linkError"] == [4, 4]
    assert compare(obs, obs)["mae"] == 0


@pytest.mark.skipif(not available(), reason="Eclipse SUMO binaries unavailable")
@pytest.mark.parametrize("engine", ["Micro", "Meso"])
def test_forward_validation(engine):
    from odlab.replay import evaluate

    s = Scenario(network=example(), engine=engine, horizon=300)
    truth = [demand(s, 4, 100).tolist()]
    r = dict(
        truth=truth,
        seeds=[4],
        edges=sorted(set(sum(s.network.paths(), []))),
        rows=[dict(estimates=truth), dict(estimates=[[0] * 12])],
    )
    evaluate(r, s)
    exact, empty = [v["replay"]["cases"][0] for v in r["rows"]]
    control = r["replay"]["cases"][0]
    assert control["seed"] != 4
    assert control["control"]["mae"] == exact["mae"] and exact["mae"] > 0
    assert empty["timeline"] == control["observed"]
    assert len(empty["timeline"]) == 60 and sum(empty["volume"]) == 0
    assert empty["mae"] == pytest.approx(
        sum(empty["timeline"]) / (60 * len(r["edges"]))
    )


def test_recorded_replay():
    from pathlib import Path

    r = json.loads(Path("results/arbon.json").read_text())
    for row in r["rows"]:
        scores = row["replay"]["cases"]
        assert len(scores) == len(r["truth"])
        for v in scores:
            assert sum(v["linkError"]) == sum(v["timeline"])
            assert v["mae"] == pytest.approx(
                sum(v["timeline"]) / (len(v["timeline"]) * len(r["edges"]))
            )
        assert np.mean([v["mae"] for v in scores]) == pytest.approx(
            row["replay"]["mae"]
        )
        assert np.sqrt(np.mean([v["rmse"] ** 2 for v in scores])) == pytest.approx(
            row["replay"]["rmse"]
        )
