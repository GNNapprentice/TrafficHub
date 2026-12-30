import json

import httpx
import pytest

from odlab import worker


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("phase", ["claim", "reply"])
def test_timeout_restart(monkeypatch, tmp_path, phase, accepted):
    row = {"id": "item", "state": "waiting", "route": "draft"}
    calls = []
    monkeypatch.setattr(
        worker, "dispatch", lambda *_: calls.append(1) or {"id": "saved"}
    )
    timeout = [phase]

    def handle(req):
        q = req.url.params
        assert q["uid"] == "eq.owner"
        if req.method == "DELETE":
            assert "running" not in q["state"]
            return httpx.Response(204)
        if req.method == "GET":
            return httpx.Response(200, json=[row])
        assert q["id"] == "eq.item"
        action = "claim" if q["state"] == "eq.waiting" else "reply"
        fail = timeout == [action]
        if fail:
            timeout.clear()
        if (not fail or accepted) and q["state"] == "eq." + row["state"]:
            if action == "reply":
                assert q["response->>claim"] == "eq." + row["response"]["claim"]
            row.update(json.loads(req.content))
        if fail:
            raise httpx.ReadTimeout("lost reply")
        return httpx.Response(200, json=[{"id": "item"}])

    with httpx.Client(
        base_url="https://example.invalid", transport=httpx.MockTransport(handle)
    ) as db:
        with pytest.raises(httpx.ReadTimeout):
            worker.Bridge(db, None, "owner", tmp_path).tick()
        file = tmp_path / "pending.json"
        assert file.stat().st_mode & 0o077 == 0
        worker.Bridge(db, None, "owner", tmp_path).tick()
        assert not file.exists()
        if phase == "reply":
            assert calls == [1]
            assert row["state"] == "done" and row["response"] == {"id": "saved"}
        else:
            assert calls == []
            assert row["state"] == ("error" if accepted else "waiting")


def test_reconnect(monkeypatch, capsys):
    events, delays = [], []
    monkeypatch.setattr(worker, "event", events.append)
    monkeypatch.setattr(worker.time, "sleep", delays.append)
    attempts = iter(
        [httpx.ConnectTimeout("private"), httpx.ReadTimeout("private"), True]
    )

    class Fake:
        def tick(self):
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

    with pytest.raises(StopIteration):
        worker.poll(Fake())
    assert delays == [2, 4]
    assert events == ["queue_disconnected", "queue_recovered", "heartbeat"]
    logs = capsys.readouterr().out
    assert "private" not in logs and "reconnected" in logs


def test_startup_retry(monkeypatch):
    from odlab import cpu_worker

    delays = []
    monkeypatch.setattr(cpu_worker.time, "sleep", delays.append)

    def inspect(*args):
        if len(delays) < 2:
            raise httpx.ConnectTimeout("offline")
        return "owner"

    monkeypatch.setattr(cpu_worker, "_inspect_owner", inspect)
    assert cpu_worker.inspect_owner("url", "secret", "public") == "owner"
    assert delays == [2, 4]
