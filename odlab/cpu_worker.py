"""Interactive single-owner bridge. Keep secrets in process memory only."""

import getpass
import os
import re
import sys
import time
from pathlib import Path
from uuid import UUID

import httpx


def pin_cpu():
    for name in list(os.environ):
        if name.startswith(("MODAL_", "GRAFANA_LOKI_", "SUPABASE_", "ODLAB_OWNER_")):
            del os.environ[name]
    os.environ.update(
        TRAFFICHUB_ALLOW_GPU="no", TRAFFICHUB_COMPUTE="cpu", CUDA_VISIBLE_DEVICES=""
    )


def inspect_owner(url, secret, public):
    for delay in (2, 4, 8, None):
        try:
            return _inspect_owner(url, secret, public)
        except httpx.HTTPError as err:
            if delay is None or (
                isinstance(err, httpx.HTTPStatusError)
                and err.response.status_code < 500
                and err.response.status_code not in (408, 429)
            ):
                raise
            print(f"Owner check unavailable. Retrying in {delay}s.", flush=True)
            time.sleep(delay)


def _inspect_owner(url, secret, public):
    if not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", url):
        raise ValueError("Use the dedicated project's https://…supabase.co address.")
    if not re.fullmatch(r"sb_publishable_[a-zA-Z0-9_-]+", public) or not re.fullmatch(
        r"sb_secret_[a-zA-Z0-9_-]+", secret
    ):
        raise ValueError("Expected matching publishable and secret keys.")
    with httpx.Client(base_url=url + "/rest/v1/", timeout=15, trust_env=False) as db:
        for table in ("od_lab_owner", "od_lab_requests"):
            probe = db.get(
                table, headers={"apikey": public}, params={"select": "uid", "limit": 1}
            )
            if (
                probe.status_code not in (401, 403)
                or probe.json().get("code") != "42501"
            ):
                raise ValueError(
                    "Check the publishable key, migration and anonymous access restrictions."
                )
        headers = {"apikey": secret}
        owners = (
            db.get("od_lab_owner", params={"select": "uid"}, headers=headers)
            .raise_for_status()
            .json()
        )
        if len(owners) != 1:
            raise ValueError(
                "Register one confirmed owner in the TrafficHub database first."
            )
        db.get(
            "od_lab_requests",
            params={"select": "id,state", "limit": 1},
            headers=headers,
        ).raise_for_status()
        return str(UUID(owners[0]["uid"]))


def main():
    if not sys.stdin.isatty():
        raise ValueError("Start interactively from a private terminal.")
    pin_cpu()
    from .simulation import available

    if not available():
        raise ValueError(
            "Activate the TrafficHub environment with SUMO and netconvert first."
        )
    print(
        "TrafficHub · local CPU only · no GPU submission. Use a dedicated Free project."
    )
    url = input("Supabase project URL: ").strip().rstrip("/")
    public = input("Publishable key (sb_publishable_…): ").strip()
    secret = getpass.getpass("Worker key (sb_secret_…, hidden): ").strip()
    owner = inspect_owner(url, secret, public)
    root = Path(".runs") / "hosted" / url.split("/")[2] / owner
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ.update(
        SUPABASE_URL=url,
        SUPABASE_SECRET_KEY=secret,
        ODLAB_OWNER_ID=owner,
        TRAFFICHUB_RUNS=str(root),
    )
    if (
        input("Enable logs to a verified Free Grafana stack? [y/N] ").strip().lower()
        == "y"
    ):
        endpoint = input("Loki push URL: ").strip()
        if not re.fullmatch(
            r"https://logs-[a-z0-9.-]+\.grafana\.net/loki/api/v1/push", endpoint
        ):
            raise ValueError("Invalid Grafana Cloud logs endpoint.")
        os.environ.update(
            GRAFANA_LOKI_URL=endpoint,
            GRAFANA_LOKI_USER=input("Logs user: ").strip(),
            GRAFANA_LOKI_TOKEN=getpass.getpass("Logs-write token (hidden): ").strip(),
        )
    from .worker import serve

    serve()


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPError:
        sys.exit(
            "Could not reach the owner queue. Check credentials, network and database grants."
        )
    except (ValueError, RuntimeError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("Worker stopped.")
