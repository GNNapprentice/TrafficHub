from pathlib import Path
import json, gzip, base64
import numpy as np
import pytest
from fastapi.testclient import TestClient
from odlab.api import app
from odlab.worker import dispatch
from odlab.network import example
from odlab.study import Study, study
from odlab.simulation import available
from odlab.routes import design


def test_dispatch():
    with TestClient(app) as client:
        assert dispatch(client, dict(route="start"))["network"]["roads"]
        with pytest.raises(ValueError):
            dispatch(client, dict(route="../"))
        with pytest.raises(ValueError):
            dispatch(client, dict(route="study/0/invalid"))


@pytest.mark.skipif(not available(), reason="SUMO unavailable")
@pytest.mark.parametrize("engine", ["Micro", "Meso"])
def test_vehicle_frames(engine):
    with TestClient(app) as client:
        payload = dict(network=example().model_dump(), engine=engine, horizon=300)
        scene = dispatch(client, dict(route="scene", payload=payload))
        original = dispatch(client, dict(route="run", payload=payload))
        assert scene["lanes"] and len(scene["frames"]) == 300
        assert [len(f) // 5 for f in scene["frames"][14::15]] == [
            sum(f) for f in original["frames"]
        ]


def test_arbon_movies():
    data = json.loads(Path("results/arbon-refit.json").read_text())
    bundle = json.loads(Path("recordings/Arbon.json").read_text())
    for i, v in enumerate(data["replay"]["cases"]):
        for j, row in enumerate([None] + data["rows"]):
            frames = json.loads(
                gzip.decompress(base64.b64decode(bundle[f"{i}/{j - 1}"]))
            )
            target = (
                v["observed"] if row is None else row["replay"]["cases"][i]["volume"]
            )
            assert [len(f) for f in frames] == [5 * k for k in target]


def test_epochs_and_models():
    history = []
    s = Study(network=example(), size=16, test=4, horizon=300, cadence=5, neural=True)
    r = study(s, on_epoch=history.append)
    assert len(history) == 4 * 320 and history == r["training"]
    assert all(np.isfinite(v["loss"]) for v in history)
    assert design(s.network, r["edges"]).shape == (len(r["edges"]), 12)
    assert len(r["rows"]) == 28
    assert all(len(row["replay"]["cases"]) == 4 for row in r["rows"])
