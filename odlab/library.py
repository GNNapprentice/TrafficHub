"""Immutable draft revisions and comparisons from completed training caches."""

import json
from uuid import UUID, uuid4

import numpy as np
from pydantic import BaseModel, Field

from .replay import evaluate
from .routes import calibrate, features
from .study import Study


class Draft(BaseModel):
    name: str = Field(min_length=1, max_length=80, pattern=r"\S")
    settings: Study


class Reference(BaseModel):
    id: UUID


class Pair(BaseModel):
    source: UUID
    target: UUID


def store(root, draft):
    folder = root / "projects"
    folder.mkdir(exist_ok=True, parents=True)
    key = uuid4().hex
    path = folder / (key + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(draft.model_dump_json())
    tmp.replace(path)
    return {"id": key}


def read(root, key):
    path = root / "projects" / (key.hex + ".json")
    if not path.exists():
        raise ValueError("Unknown draft")
    return Draft.model_validate_json(path.read_text())


def catalog(root):
    rows = []
    for folder, kind in [(root / "projects", "draft"), (root / "datasets", "study")]:
        for p in folder.glob("*.json" if kind == "draft" else "*/settings.json"):
            key = p.stem if kind == "draft" else p.parent.name
            if len(key) != 32:
                continue
            if kind == "study" and not (root / (key + ".json")).exists():
                continue
            obj = json.loads(p.read_text())
            s = obj["settings"] if kind == "draft" else obj
            rows.append(
                {
                    "kind": kind,
                    "id": key,
                    "name": obj.get("name")
                    or s.get("project")
                    or s["network"]["source"],
                    "network": s["network"]["source"],
                    "zones": len(s["network"]["zones"]),
                    "engine": s["engine"],
                    "size": s["size"],
                    "time": p.stat().st_mtime,
                }
            )
    return sorted(rows, key=lambda r: -r["time"])


def transfer(root, pair):
    def config(key):
        folder = root / "datasets" / key.hex
        if (
            not (root / (key.hex + ".json")).exists()
            or not (folder / "settings.json").exists()
        ):
            raise ValueError("Select a completed study with a saved dataset.")
        return Study.model_validate_json((folder / "settings.json").read_text())

    a, b = config(pair.source), config(pair.target)
    if a.network == b.network:
        raise ValueError("Choose different networks or connector layouts.")
    if (a.engine, a.horizon, a.demand, a.reroute, a.trucks) != (
        b.engine,
        b.horizon,
        b.demand,
        b.reroute,
        b.trucks,
    ):
        raise ValueError(
            "Match engine, duration, vehicle mix, rerouting and demand to isolate network changes."
        )
    size = min(a.size, b.size)
    test = min(8, b.test)

    def batch(key, s, indices):
        xs = []
        ys = []
        seeds = []
        edges = (
            list(range(len(s.network.roads)))
            if s.reroute
            else sorted({e for path in s.network.paths() for e in path})
        )
        for i in indices:
            path = root / "datasets" / key.hex / f"{i:04d}.npz"
            if not path.exists():
                raise ValueError("Incomplete simulation cache.")
            with np.load(path, allow_pickle=False) as f:
                if not np.array_equal(edges, f["edges"]):
                    raise ValueError("Cached road layout differs.")
                xs.append(f["snapshots"][5 // s.clock - 1 :: 5 // s.clock])
                ys.append(f["demand"])
                seeds.append(int(f["seed"]))
        x = np.asarray(xs)
        return features(s.network, edges, x, 5), np.asarray(ys), seeds, x, edges

    query, truth, seeds, original, edges = batch(pair.target, b, range(test))
    rows = []
    for name, key, s in [
        ("Transferred", pair.source, a),
        ("Target fit", pair.target, b),
    ]:
        train, y, ids, _, _ = batch(key, s, range(s.test, s.test + size))
        if set(ids) & set(seeds):
            raise ValueError("Training and test seeds overlap. Change the seed.")
        pred = calibrate(train, y, query)
        rows.append(
            {
                "model": name,
                "estimates": pred.round(3).tolist(),
                "mae": float(np.abs(pred - truth).mean()),
            }
        )
    result = evaluate(
        {"truth": truth.tolist(), "seeds": seeds, "edges": edges, "rows": rows},
        b,
        original,
    )
    return {
        "size": size,
        "test": test,
        "control": result["replay"]["control"]["mae"],
        "scores": [
            {
                "name": r["model"],
                "od": r["mae"],
                "traffic": r["replay"]["mae"],
                "rmse": r["replay"]["rmse"],
            }
            for r in rows
        ],
    }


class Fresh(Reference):
    row: int = Field(ge=0, le=41)
    seed: int = Field(ge=0, le=10000000)


def fresh(root, req):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import torch

    from .simulation import demand, simulate
    from .study import adjacency, modules, predict

    folder = root / "datasets" / req.id.hex
    file = root / (req.id.hex + ".json")
    if not file.exists():
        raise ValueError("Unknown study.")
    saved = json.loads(file.read_text())
    if not saved.get("checkpoints") or req.row >= len(saved["rows"]):
        raise ValueError("Train a new neural study to create checkpoints.")
    row = saved["rows"][req.row]
    step, size, name = row["step"], row["size"], row["model"]
    if name not in ("Diffusion", "ST-GNN"):
        raise ValueError("Choose a neural model.")
    if req.seed in saved["seeds"]:
        raise ValueError("Select a new seed outside the study.")
    s = Study(**saved["settings"])
    clock = s.clock
    s = s.model_copy(update={"cadence": clock})
    edges = saved["edges"]
    y = demand(s, req.seed, s.demand)
    with TemporaryDirectory() as d:
        x = simulate(s, list(s.network.paths()), y, req.seed, Path(d))[:, edges]
    with np.load(folder / f"norm-{step}-{size}.npz", allow_pickle=False) as f:
        obs = (x[step // clock - 1 :: step // clock] - f["mu"]) / f["scale"]
    weights = torch.load(
        folder / f"{name}-{step}-{size}.pt", map_location="cpu", weights_only=True
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(req.seed)
        encoder, head = modules(
            adjacency(s.network, edges), len(y), name == "Diffusion"
        )
        encoder.load_state_dict(weights["encoder"])
        head.load_state_dict(weights["head"])
        output, _ = predict(
            encoder,
            head,
            torch.tensor(obs[None], dtype=torch.float32),
            weights["mean"],
            weights["std"],
            name == "Diffusion",
        )
    estimated = output.round(3).tolist()
    payload = {
        "truth": [y.tolist()],
        "seeds": [req.seed],
        "edges": edges,
        "rows": [{"estimates": estimated}],
    }
    r = evaluate(payload, s, [x[5 // clock - 1 :: 5 // clock]])
    return {
        "seed": req.seed,
        "observed": y.tolist(),
        "predicted": estimated[0],
        "traffic": r["rows"][0]["replay"]["mae"],
        "control": r["replay"]["control"]["mae"],
        "od": float(np.abs(output[0] - y).mean()),
    }
