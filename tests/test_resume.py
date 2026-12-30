import json
import time
from uuid import uuid4

import pytest
import torch
from fastapi.testclient import TestClient

from odlab import api, worker
from odlab.network import example
from odlab.study import Study, Training, study


def config():
    return Study(
        network=example(),
        horizon=60,
        cadence=5,
        size=5,
        test=1,
        neural=True,
        training_config=Training(
            graph_epochs=14, diffusion_epochs=13, batch=2, rate=0.002
        ),
    )


@pytest.mark.parametrize("model", ["ST-GNN", "Diffusion"])
def test_replay_identical_after_interrupt(tmp_path, model, monkeypatch):
    s = config()
    expected = study(s)

    def stop(row):
        if row["model"] == model and row["epoch"] == 12 and row["size"] == 5:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        study(s, cache=tmp_path, recover=True, on_epoch=stop)
    assert (tmp_path / f"{model}-5-5.partial").exists()
    assert (tmp_path / "ST-GNN-5-2.pt").exists()
    steps = 0
    original = torch.optim.AdamW.step

    def count_step(self, *args, **kw):
        nonlocal steps
        steps += 1
        return original(self, *args, **kw)

    monkeypatch.setattr(torch.optim.AdamW, "step", count_step)
    restored = study(s, cache=tmp_path, recover=True)
    # At 5s only unfinished epochs remain. At 60s both training sizes remain.
    assert steps == (17 if model == "ST-GNN" else 3) * 3 + (14 + 13) * (1 + 3)
    assert not list(tmp_path.glob("*.partial"))
    expected["checkpoints"] = True
    assert restored == expected


def test_resume_api(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "runs", tmp_path)
    monkeypatch.setattr(api, "jobs", {})
    key = uuid4().hex
    folder = tmp_path / "datasets" / key

    def stop(f, msg):
        if f > 0:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        study(config(), progress=stop, cache=folder, recover=True)
    monkeypatch.setenv("TRAFFICHUB_COMPUTE", "modal")
    with TestClient(api.app) as client:
        route = "study/" + key + "/resume"
        assert (
            client.post(
                "/api/study/" + uuid4().hex + "/resume", headers={"X-OD-Lab": "1"}
            ).status_code
            == 404
        )
        assert api.catalog()[0]["kind"] == "paused"
        settings = folder / "settings.json"
        settings.write_text(json.dumps(dict(config().model_dump(), size=8)))
        with pytest.raises(ValueError):
            worker.dispatch(client, dict(route=route))
        settings.write_text(config().model_dump_json())
        reply = worker.dispatch(client, dict(route=route))
        assert reply["settings"] == config().model_dump(mode="json")
        with pytest.raises(ValueError):
            worker.dispatch(client, dict(route=route))
        for _ in range(300):
            status = worker.dispatch(client, dict(route="study/" + key))
            if "result" in status or "error" in status:
                break
            time.sleep(0.05)
        assert status["result"]["compute"] == "cpu"
        assert api.catalog()[0]["kind"] == "study"
        with pytest.raises(ValueError):
            worker.dispatch(client, dict(route=route))
