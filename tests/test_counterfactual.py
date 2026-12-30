import pytest
from fastapi.testclient import TestClient

from odlab.api import app
from odlab.counterfactual import Experiment, diversions, experiment
from odlab.network import example
from odlab.simulation import Scenario, available


def scenario(engine="Free flow", **kwargs):
    n = example()
    return Experiment(
        base=Scenario(network=n, engine=engine), network=n, start=0, end=450, **kwargs
    )


def test_control():
    r = experiment(scenario(transfer=True))
    assert r["before"] == r["after"]
    assert r["x"] == r["z"]
    assert r["mae"][0] == r["mae"][1]
    assert len(r["critical"]) == 12


@pytest.mark.parametrize("engine", ["Free flow", "Micro", "Meso"])
def test_paired(engine):
    if engine != "Free flow" and not available():
        pytest.skip("SUMO unavailable")
    p = scenario(engine, blocked=[(8, 16)], extra=60)
    r = experiment(p)
    assert r["before"]["requested"] == 180 and r["after"]["requested"] == 240
    assert 0 < r["after"]["completed"] <= 240
    assert r["after"]["travel"] > 0
    idx = p.network.graph()[8][16]["index"]
    assert sum(frame[idx] for frame in r["x"]) > 0
    assert all(frame[idx] == 0 for frame in r["z"])


def test_disconnect():
    n = example()
    with pytest.raises(ValueError, match="disconnect"):
        list(diversions(n, [(a, b) for a, b, v in n.roads if a == 8]))


def test_timing():
    p = scenario(blocked=[(8, 16)])
    p.start, p.end = 451, 500
    r = experiment(p)
    assert r["x"] == r["z"]
    p.end = 700
    assert (
        TestClient(app)
        .post("/api/counterfactual", json=p.model_dump(), headers={"X-OD-Lab": "1"})
        .status_code
        == 400
    )
