"""Immutable draft revisions and comparisons from completed training caches."""

import json
from uuid import UUID, uuid4

import numpy as np
from pydantic import BaseModel, Field

from .inductive import graph_transfer, inputs, intervals, route_graph
from .replay import evaluate
from .routes import calibrate, features, route_mlp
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
            entry_kind = kind
            if kind == "study" and not (root / (key + ".json")).exists():
                if not (p.parent / "resume.json").is_file():
                    continue
                entry_kind = "paused"
            try:
                obj = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            s = obj["settings"] if kind == "draft" else obj
            rows.append(
                {
                    "kind": entry_kind,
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


def transfer(root, pair, objective="velocity"):
    def config(key):
        folder = root / "datasets" / key.hex
        if (
            not (root / (key.hex + ".json")).exists()
            or not (folder / "settings.json").exists()
        ):
            raise ValueError("Select a completed study with a saved dataset.")
        return Study.model_validate_json((folder / "settings.json").read_text())

    a, b = config(pair.source), config(pair.target)
    if a.network.model_dump(exclude={"source", "bounds"}) == b.network.model_dump(
        exclude={"source", "bounds"}
    ):
        raise ValueError("Choose different networks or connector layouts.")
    protocol = (
        "engine",
        "horizon",
        "demand",
        "reroute",
        "trucks",
        "headway",
        "gap",
        "departure_percent",
        "departure_alpha",
        "departure_beta",
        "segment_length",
        "free_headway",
        "concentration",
    )
    if any(getattr(a, k) != getattr(b, k) for k in protocol):
        raise ValueError(
            "Match engine, duration, vehicle settings, rerouting and demand distribution to isolate network changes."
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
    q = inputs(b.network, edges, original, query)
    graph = route_graph(b.network, edges)
    cap = b.demand * 3 // 2
    rows = []
    for name, key, s in [
        ("Transferred", pair.source, a),
        ("Target fit", pair.target, b),
    ]:
        train, y, ids, frames, links = batch(key, s, range(s.test, s.test + size))
        if set(ids) & set(seeds):
            raise ValueError("Training and test seeds overlap. Change the seed.")
        point, draws, clipped = graph_transfer(
            inputs(s.network, links, frames, train),
            y,
            route_graph(s.network, links),
            q,
            graph,
            a.seed,
            cap,
            objective,
        )
        for method, pred in (
            ("Route ridge", calibrate(train, y, query)),
            ("Route MLP", route_mlp(train, y, query, a.seed)),
            ("Route GNN", point),
            ("Graph diffusion", draws.mean(axis=0)),
        ):
            # Keep a bounded projection for out-of-distribution replay.
            factor = np.maximum(1, pred.sum(1, keepdims=True) / cap)
            pred = pred / factor
            rows.append(
                dict(
                    model=f"{method} · {name}",
                    uncertainty=dict(**intervals(draws, truth), capped_draws=clipped)
                    if method == "Graph diffusion"
                    else None,
                    estimates=pred.round(3).tolist(),
                    capped=int((factor > 1).sum()),
                    mae=float(np.abs(pred - truth).mean()),
                )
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
                "capped": r["capped"],
                "uncertainty": r["uncertainty"],
                "case_mae": [v["mae"] for v in r["replay"]["cases"]],
                "od": r["mae"],
                "traffic": r["replay"]["mae"],
                "rmse": r["replay"]["rmse"],
            }
            for r in rows
        ],
    }


class Fresh(Reference):
    row: int = Field(ge=0, le=167)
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


class Comparison(BaseModel):
    ids: list[UUID] = Field(min_length=2, max_length=8)


def compare_studies(root, request):
    if len(set(request.ids)) != len(request.ids):
        raise ValueError("Choose distinct studies.")
    output = []
    for key in request.ids:
        path = root / (key.hex + ".json")
        if not path.is_file():
            raise ValueError("Select completed studies.")
        result = json.loads(path.read_text())
        settings = Study.model_validate(result["settings"])
        output.append(
            dict(
                id=key.hex,
                name=settings.project or settings.network.source,
                network=settings.network.source,
                control=result["replay"]["control"]["mae"],
                settings=settings.model_dump(exclude={"network"}),
                scores=[
                    dict(
                        model=r["model"],
                        size=r["size"],
                        step=r["step"],
                        od=r["mae"],
                        traffic=r["replay"]["mae"],
                        rmse=r["replay"]["rmse"],
                    )
                    for r in result["rows"]
                ],
            )
        )
    return output


def save_comparison(root, request):
    data = compare_studies(root, request)
    folder = root / "comparisons"
    folder.mkdir(exist_ok=True, parents=True)
    key = "-".join(k.hex for k in request.ids)
    from uuid import NAMESPACE_OID, uuid5

    path = folder / (uuid5(NAMESPACE_OID, key).hex + ".json")
    if not path.exists():
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(mode="w", dir=folder, delete=False) as stream:
            stream.write(request.model_dump_json())
        from pathlib import Path

        Path(stream.name).replace(path)
    return data


def saved_views(root):
    return [
        [k.hex for k in Comparison.model_validate_json(p.read_text()).ids]
        for p in sorted(
            (root / "comparisons").glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    ]
