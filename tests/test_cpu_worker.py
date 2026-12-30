import time
from uuid import uuid4
import httpx
import pytest
from fastapi.testclient import TestClient
from odlab import api, compute, cpu_worker, worker


def test_preflight(monkeypatch):
    owner = str(uuid4())

    def respond(req):
        if req.headers["apikey"] == "sb_publishable_demo":
            return httpx.Response(403, json={"code": "42501"})
        return httpx.Response(200, json=[{"uid": owner}])

    original = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    assert (
        cpu_worker.inspect_owner(
            "https://demo.supabase.co", "sb_secret_demo", "sb_publishable_demo"
        )
        == owner
    )
    with pytest.raises(ValueError):
        cpu_worker.inspect_owner(
            "https://unrelated.example", "sb_secret_demo", "sb_publishable_demo"
        )
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[])), **kw
        ),
    )
    with pytest.raises(ValueError, match="anonymous"):
        cpu_worker.inspect_owner(
            "https://demo.supabase.co", "sb_secret_demo", "sb_publishable_demo"
        )


def test_cpu_workflow(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "runs", tmp_path)
    monkeypatch.setattr(api, "jobs", {})
    for name in list(cpu_worker.os.environ):
        if name.startswith(
            ("MODAL_", "GRAFANA_LOKI_", "SUPABASE_", "ODLAB_OWNER_", "CUDA_")
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv("TRAFFICHUB_COMPUTE", "modal")
    monkeypatch.setenv("TRAFFICHUB_ALLOW_GPU", "yes")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    cpu_worker.pin_cpu()
    assert compute.backend(True) == "cpu"
    with TestClient(api.app) as client:

        def call(route, payload=None):
            return worker.dispatch(client, dict(route=route, payload=payload))

        config = dict(
            network=call("start")["network"],
            size=7,
            test=2,
            cadence=7,
            horizon=65,
            demand=32,
        )
        draft = call("draft", dict(name="smoke", settings=config))
        assert call("open", draft)["settings"]["size"] == 7
        key = call("study", config)["id"]
        for _ in range(200):
            state = call("study/" + key)
            if "result" in state or "error" in state:
                break
            time.sleep(0.05)
        assert state["result"]["compute"] == "cpu"
        assert state["result"]["replay"]["step"] == 5
        assert len(state["result"]["truth"]) == 2
