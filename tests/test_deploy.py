import pytest
from odlab import compute, telemetry
from odlab.study import Study
from odlab.network import example
from pydantic import ValidationError


def test_closed(monkeypatch):
    for k in ["TRAFFICHUB_COMPUTE", "TRAFFICHUB_ALLOW_GPU"]:
        monkeypatch.delenv(k, raising=False)
    assert compute.backend(True) == "cpu"
    with pytest.raises(ValueError):
        compute.remote_fit(None, None, None, None, None, None, None)
    with pytest.raises(ValidationError):
        Study(network=example(), compute="modal")
    monkeypatch.setenv("TRAFFICHUB_COMPUTE", "modal")
    with pytest.raises(ValueError):
        compute.backend(True)
    assert compute.backend(False) == "cpu"


def test_event(monkeypatch):
    calls = []

    def send(url, **kw):
        calls.append(kw["json"])
        raise telemetry.httpx.ConnectError("offline")

    monkeypatch.setattr(telemetry.httpx, "post", send)
    monkeypatch.setenv("GRAFANA_LOKI_USER", "user")
    monkeypatch.setenv("GRAFANA_LOKI_TOKEN", "dummy")
    monkeypatch.setenv(
        "GRAFANA_LOKI_URL", "https://logs.example.grafana.net/loki/api/v1/push"
    )
    telemetry.event("training_completed", seconds=1, project="private")
    assert len(calls) == 1 and "private" not in str(calls) and "dummy" not in str(calls)
