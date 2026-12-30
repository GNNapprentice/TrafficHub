"""Single-owner, outbound-only Supabase bridge to local TrafficHub operations."""

import os, re, time, base64
from datetime import datetime, timedelta, timezone
import httpx
from fastapi.testclient import TestClient
from .api import app
from .telemetry import event

ROUTES = re.compile(
    r"start|fresh|library|draft|open|transfer|scene|counterfactual|run|export|crop|study|study/[a-f0-9]{32}(?:/cancel)?|movie/[a-f0-9]{32}/[0-9]{1,2}/(?:-1|[0-9]{1,2})"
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


def serve():
    url = os.environ["SUPABASE_URL"].rstrip("/")
    if not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", url):
        raise ValueError("Expected a Supabase project URL")
    owner = os.environ["ODLAB_OWNER_ID"]
    key = os.environ["SUPABASE_SECRET_KEY"]
    headers = {"apikey": key, "Prefer": "return=representation"}
    if key.startswith("eyJ"):
        headers["Authorization"] = "Bearer " + key
    with (
        httpx.Client(base_url=url + "/rest/v1/", headers=headers, timeout=40) as db,
        TestClient(app) as client,
    ):
        endpoint = "od_lab_requests"

        def cutoff(seconds):
            return (
                "lt."
                + (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
            )

        if (
            not db.get("od_lab_owner", params={"uid": "eq." + owner})
            .raise_for_status()
            .json()
        ):
            raise RuntimeError("Supabase owner is not configured")
        heartbeat = 0
        cleanup = 0
        while True:
            try:
                if time.monotonic() >= heartbeat:
                    event("heartbeat")
                    heartbeat = time.monotonic() + 60
                if time.monotonic() >= cleanup:
                    db.delete(
                        endpoint,
                        params={"uid": "eq." + owner, "created_at": cutoff(3600)},
                        headers={"Prefer": "return=minimal"},
                    ).raise_for_status()
                    cleanup = time.monotonic() + 600
                rows = (
                    db.get(
                        endpoint,
                        params={
                            "uid": "eq." + owner,
                            "state": "eq.waiting",
                            "order": "created_at.asc",
                            "limit": 1,
                            "created_at": "gt." + cutoff(90)[3:],
                        },
                    )
                    .raise_for_status()
                    .json()
                )
                if not rows:
                    time.sleep(1)
                    continue
                job = rows[0]
                params = {"id": "eq." + job["id"], "state": "eq.waiting"}
                claimed = (
                    db.patch(
                        endpoint,
                        params=params,
                        json={"state": "running", "payload": None},
                    )
                    .raise_for_status()
                    .json()
                )
                if not claimed:
                    continue
                try:
                    out = {"state": "done", "response": dispatch(client, job)}
                except Exception as err:
                    out = {
                        "state": "error",
                        "response": str(err)
                        if type(err) is ValueError
                        else "Worker failed. Check local configuration.",
                    }
                if out["state"] == "error":
                    event("request_failed")
                params["state"] = "eq.running"
                db.patch(
                    endpoint,
                    params=params,
                    json=out,
                    headers={"Prefer": "return=minimal"},
                ).raise_for_status()
            except httpx.HTTPError as err:
                print("Supabase connection failed", type(err).__name__, flush=True)
                time.sleep(10)


if __name__ == "__main__":
    serve()
