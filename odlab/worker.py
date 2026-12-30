"""Single-owner, outbound-only Supabase bridge to local TrafficHub operations."""

import base64
import fcntl
import json
import os
import re
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from fastapi.testclient import TestClient

from .api import app, runs
from .telemetry import event

ROUTES = re.compile(
    r"start|fresh|library|draft|open|compare|comparisons|transfer|scene|counterfactual|run|export|crop|study|study/[a-f0-9]{32}(?:/cancel|/resume)?|movie/[a-f0-9]{32}/[0-9]{1,2}/(?:-1|[0-9]{1,3})"
)


def dispatch(client, job):
    route = job["route"]
    if not ROUTES.fullmatch(route):
        raise ValueError("Unknown route")
    method = (
        "GET"
        if route == "start"
        or route.startswith("movie/")
        or re.fullmatch("study/[a-f0-9]{32}", route)
        else "POST"
    )
    response = client.request(
        method, "/api/" + route, json=job.get("payload"), headers={"X-OD-Lab": "1"}
    )
    if response.is_error:
        raise ValueError(
            "Request rejected. Check network size, parameters and study ID."
        )
    if route == "export":
        return {"zip": base64.b64encode(response.content).decode()}
    return response.json()


ENDPOINT = "od_lab_requests"


def cutoff(seconds):
    return (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat()


class Bridge:
    """One outstanding reply per owner. Never repeat a local side effect."""

    def __init__(self, db, client, owner, folder):
        self.db, self.client = db, client
        self.owner = {"uid": "eq." + owner}
        self.file = folder / "pending.json"
        self.pending = (
            json.loads(self.file.read_bytes()) if self.file.exists() else None
        )
        self.cleanup = 0
        self.verified = False

    def save(self, entry):
        with tempfile.NamedTemporaryFile(dir=self.file.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(json.dumps(entry, allow_nan=False).encode())
                f.flush()
                os.fsync(f.fileno())
                tmp.replace(self.file)
            finally:
                tmp.unlink(missing_ok=True)
        self.pending = entry

    def forget(self):
        self.file.unlink(missing_ok=True)
        self.pending = None

    def deliver(self):
        item = self.pending
        # An interrupted process cannot safely repeat an operation with unknown outcome.
        out = item.get(
            "out",
            {
                "state": "error",
                "response": "Worker interrupted. Check saved projects and active studies before retrying.",
            },
        )
        self.db.patch(
            ENDPOINT,
            params={
                **self.owner,
                "id": "eq." + item["id"],
                "state": "eq.running",
                "response->>claim": "eq." + item["claim"],
            },
            json=out,
            headers={"Prefer": "return=minimal"},
        ).raise_for_status()
        self.forget()

    def tick(self):
        if not self.verified:
            if (
                not self.db.get("od_lab_owner", params=self.owner)
                .raise_for_status()
                .json()
            ):
                raise RuntimeError("Supabase owner is not configured")
            self.verified = True
            print(
                "Owner verified. Keep this terminal open. Ctrl+C stops service.",
                flush=True,
            )
        if self.pending:
            self.deliver()
            return True
        if time.monotonic() >= self.cleanup:
            self.db.delete(
                ENDPOINT,
                params={
                    **self.owner,
                    "created_at": "lt." + cutoff(3600),
                    "state": "in.(waiting,done,error)",
                },
                headers={"Prefer": "return=minimal"},
            ).raise_for_status()
            self.cleanup = time.monotonic() + 600
        rows = (
            self.db.get(
                ENDPOINT,
                params={
                    **self.owner,
                    "state": "eq.waiting",
                    "order": "created_at.asc",
                    "limit": 1,
                    "created_at": "gt." + cutoff(90),
                },
            )
            .raise_for_status()
            .json()
        )
        if not rows:
            return False
        job = rows[0]
        entry = {"id": job["id"], "claim": uuid4().hex}
        self.save(entry)
        claimed = (
            self.db.patch(
                ENDPOINT,
                params={
                    **self.owner,
                    "id": "eq." + job["id"],
                    "state": "eq.waiting",
                    "select": "id",
                },
                json={
                    "state": "running",
                    "payload": None,
                    "response": {"claim": entry["claim"]},
                },
                headers={"Prefer": "return=representation"},
            )
            .raise_for_status()
            .json()
        )
        if not claimed:
            self.forget()
            return True
        try:
            out = {"state": "done", "response": dispatch(self.client, job)}
        except Exception as err:  # noqa: BLE001 - isolate each local API request
            out = {
                "state": "error",
                "response": str(err)
                if type(err) is ValueError
                else "Worker failed. Check local configuration.",
            }
        self.save({**entry, "out": out})
        self.deliver()
        if out["state"] == "error":
            event("request_failed")
        return True


def poll(bridge):
    failures = 0
    heartbeat = 0
    while True:
        try:
            busy = bridge.tick()
        except (httpx.HTTPError, json.JSONDecodeError) as err:
            failures += 1
            delay = min(30, 2 ** min(failures, 5))
            reason = type(err).__name__
            if isinstance(err, httpx.HTTPStatusError):
                reason = f"HTTP {err.response.status_code}"
                if err.response.status_code in (401, 403):
                    raise RuntimeError(
                        "Supabase access denied. Verify the worker key and grants."
                    ) from None
            if failures <= 3 or failures % 10 == 0:
                print(
                    f"Supabase {reason} · attempt {failures} · retry in {delay}s",
                    flush=True,
                )
            if failures == 1:
                event("queue_disconnected")
            time.sleep(delay)
            continue
        if failures:
            print("Supabase reconnected. Queue active.", flush=True)
            failures = 0
            event("queue_recovered")
        if time.monotonic() >= heartbeat:
            event("heartbeat")
            heartbeat = time.monotonic() + 60
        if not busy:
            time.sleep(1)


def serve():
    url = os.environ["SUPABASE_URL"].rstrip("/")
    if not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", url):
        raise ValueError("Expected a Supabase project URL")
    owner = os.environ["ODLAB_OWNER_ID"]
    key = os.environ["SUPABASE_SECRET_KEY"]
    headers = {"apikey": key}
    if key.startswith("eyJ"):
        headers["Authorization"] = "Bearer " + key
    folder = runs / ".queue" / url.split("/")[2] / str(UUID(owner))
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (
        (folder / "worker.lock").open("a") as lock,
        httpx.Client(
            base_url=url + "/rest/v1/", headers=headers, timeout=40, trust_env=False
        ) as db,
        TestClient(app) as client,
    ):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This workspace already has a running worker.") from None
        poll(Bridge(db, client, owner, folder))


if __name__ == "__main__":
    serve()
