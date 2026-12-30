import io
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles

from . import library
from .compute import backend, remote_fit
from .counterfactual import Experiment, experiment
from .movie import case_movie, movie
from .network import example, osm
from .simulation import Scenario, available, demand, export, simulate
from .study import Study, signature, study
from .telemetry import event

app = FastAPI()
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
pool = ThreadPoolExecutor(max_workers=1)
lock = threading.Lock()
runs = Path(os.getenv("TRAFFICHUB_RUNS", ".runs"))
runs.mkdir(exist_ok=True)
jobs = {}


@app.middleware("http")
async def local(request: Request, call_next):
    if request.method == "POST" and (
        request.headers.get("x-od-lab") != "1"
        or int(request.headers.get("content-length", "99999999")) > 8000000
    ):
        return Response(status_code=403)
    return await call_next(request)


@app.get("/api/start")
def start():
    return dict(
        network=example(),
        sumo=available(),
        active=next(
            (
                key
                for key, state in list(jobs.items())
                if "done" not in state and "error" not in state
            ),
            None,
        ),
        history=sorted(
            [f.stem for f in runs.glob("*.json")],
            key=lambda x: (runs / (x + ".json")).stat().st_mtime,
            reverse=True,
        )[:20],
    )


@app.post("/api/fresh")
def fresh_case(req: library.Fresh):
    with lock:
        if any("done" not in j and "error" not in j for j in jobs.values()):
            raise HTTPException(
                409, "Wait for training to finish before running inference."
            )
        return library.fresh(runs, req)


@app.post("/api/library")
def catalog():
    with lock:
        return [
            row
            for row in library.catalog(runs)
            if row["kind"] != "paused"
            or row["id"] not in jobs
            or "error" in jobs[row["id"]]
        ]


@app.post("/api/draft")
def draft(d: library.Draft):
    return library.store(runs, d)


@app.post("/api/open")
def restore(ref: library.Reference):
    return library.read(runs, ref.id)


@app.post("/api/compare")
def saved_comparison(request: library.Comparison):
    return library.save_comparison(runs, request)


@app.post("/api/comparisons")
def comparisons():
    return library.saved_views(runs)


@app.post("/api/transfer")
def transfer(pair: library.Pair):
    with lock:
        if any("done" not in j and "error" not in j for j in jobs.values()):
            raise HTTPException(409, "Wait for the active study before transferring.")
        return library.transfer(runs, pair)


@app.post("/api/crop")
def crop(body: dict):
    try:
        return osm(body["data"], body["bounds"])
    except (ValueError, KeyError, TypeError, IndexError) as e:
        raise HTTPException(400, str(e)[:240])


@app.post("/api/scene")
def scene(s: Scenario):
    return movie(s, demand(s, s.seed, s.demand), s.seed)


@app.get("/api/movie/{key}/{index}/{row}")
def recorded(key: uuid.UUID, index: int, row: int):
    saved = status(key)
    if "result" not in saved:
        raise HTTPException(409, "Study is still running")
    return case_movie(saved["result"], index, row)


@app.post("/api/counterfactual")
def compare_scenarios(p: Experiment):
    return experiment(p)


@app.post("/api/run")
def run(s: Scenario):
    y = demand(s, s.seed, s.demand)
    with TemporaryDirectory() as d:
        x = simulate(s, list(s.network.paths()), y, s.seed, Path(d))
    return dict(frames=x.tolist(), truth=y.tolist())


@app.exception_handler(ValueError)
async def bad_request(request, exc):
    return Response(
        json.dumps(dict(detail=str(exc)[:500])),
        status_code=400,
        media_type="application/json",
    )


@app.post("/api/export")
def archive(s: Scenario):
    f = io.BytesIO()
    export(s, f)
    return Response(f.getvalue(), media_type="application/zip")


def work(key, s, compute="cpu"):
    started = time.monotonic()
    event("training_started", backend=compute)

    def progress(f, msg):
        if jobs[key].get("cancel"):
            raise ValueError("Cancelled")
        jobs[key].update(progress=f, message=msg)

    try:

        def epoch(record):
            jobs[key]["tail"] = (jobs[key].get("tail", []) + [record])[-220:]

        result = study(
            s,
            progress,
            cache=runs / "datasets" / key,
            on_epoch=epoch,
            recover=compute == "cpu",
            fit=remote_fit if compute == "modal" else None,
        )
        result["compute"] = compute
        progress(1, "Saving")
        path = runs / (key + ".json")
        path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
        path.with_suffix(".tmp").replace(path)
        jobs[key] = {"done": True}
        event(
            "training_completed",
            backend=compute,
            seconds=round(time.monotonic() - started, 2),
        )
    except Exception as e:
        jobs[key] = {
            "error": str(e)[:500]
            if compute == "cpu"
            else "Remote study interrupted. Check worker logs."
        }
        event("training_failed", backend=compute)


@app.post("/api/study")
def launch(s: Study):
    with lock:
        if any("done" not in j and "error" not in j for j in jobs.values()):
            raise HTTPException(409, "A study is already running.")
        compute = backend(s.neural)
        key = uuid.uuid4().hex
        jobs[key] = {"progress": 0, "message": "Starting"}
        pool.submit(work, key, s, compute)
        return {"id": key}


@app.post("/api/study/{key}/resume")
def resume(key: uuid.UUID):
    with lock:
        if any("done" not in j and "error" not in j for j in jobs.values()):
            raise HTTPException(409, "A study is already running.")
        folder = runs / "datasets" / key.hex
        marker = folder / "resume.json"
        if (runs / (key.hex + ".json")).exists():
            raise HTTPException(409, "Study already complete.")
        if not marker.is_file():
            raise HTTPException(404, "No CPU recovery point.")
        try:
            settings = Study.model_validate_json((folder / "settings.json").read_text())
            if json.loads(marker.read_text())["signature"] != signature(settings):
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(409, "Recovery settings missing or changed.") from None
        jobs[key.hex] = {"progress": 0, "message": "Restoring CPU study"}
        pool.submit(work, key.hex, settings, "cpu")
        return {"id": key.hex, "settings": settings}


@app.get("/api/study/{key}")
def status(key: uuid.UUID):
    p = runs / (key.hex + ".json")
    if p.exists():
        return {"result": json.loads(p.read_text())}
    if key.hex not in jobs:
        raise HTTPException(404, "Unknown study")
    return jobs[key.hex]


@app.post("/api/study/{key}/cancel")
def cancel(key: uuid.UUID):
    if key.hex in jobs:
        jobs[key.hex]["cancel"] = True
    return {}


if Path("web/dist").exists():
    app.mount("/", StaticFiles(directory="web/dist", html=True))
