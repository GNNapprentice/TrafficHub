"""Optional, bounded Grafana Cloud Loki event transport."""

import json
import os
import re
import time

import httpx


def event(name, **fields):
    url = os.getenv("GRAFANA_LOKI_URL", "")
    user = os.getenv("GRAFANA_LOKI_USER", "")
    token = os.getenv("GRAFANA_LOKI_TOKEN", "")
    if not (
        user
        and token
        and re.fullmatch(r"https://[a-z0-9.-]+\.grafana\.net/loki/api/v1/push", url)
    ):
        return
    public = {k: v for k, v in fields.items() if k in ("backend", "seconds", "status")}
    line = json.dumps({"event": name, **public})
    try:
        httpx.post(
            url,
            auth=(user, token),
            timeout=3,
            json={
                "streams": [
                    {
                        "stream": {"service_name": "traffichub"},
                        "values": [[str(time.time_ns()), line]],
                    }
                ]
            },
        ).raise_for_status()
    except httpx.HTTPError as err:
        reason = type(err).__name__
        if isinstance(err, httpx.HTTPStatusError):
            reason = f"HTTP {err.response.status_code}"
        print(f"Grafana delivery failed ({reason}). Worker continues.", flush=True)
