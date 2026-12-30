"""Offline, CPU-only paired transfer benchmark on simplified road layouts."""

import argparse
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from xml.etree import ElementTree as ET

import networkx as nx
import sumo

from odlab.library import Pair, transfer
from odlab.network import Network
from odlab.study import Study, study


def ingolstadt():
    path = Path(sumo.__file__).parent / "tools/game/fkk_in/ingolstadt.net.xml.gz"
    with gzip.open(path) as f:
        xml = ET.parse(f)
    nodes = {
        n.get("id"): (float(n.get("x")), float(n.get("y")))
        for n in xml.findall("junction")
    }
    g = nx.DiGraph()
    for e in xml.findall("edge"):
        if not e.get("from"):
            continue
        for lane in e.findall("lane"):
            if "passenger" in lane.get("allow", "passenger").split() and not {
                "passenger",
                "all",
            }.intersection(lane.get("disallow", "").split()):
                g.add_edge(e.get("from"), e.get("to"), speed=float(lane.get("speed")))
                break
    core = sorted(max(nx.strongly_connected_components(g), key=len))
    sub = g.subgraph(core)
    ids = {k: i for i, k in enumerate(core)}
    return Network(
        points=[nodes[k] for k in core],
        roads=sorted(
            (ids[a], ids[b], speed) for a, b, speed in sub.edges(data="speed")
        ),
        zones=[0, len(core) // 3, 2 * len(core) // 3, len(core) - 1],
        source="Ingolstadt",
    )


def benchmark(root, networks, seeds, size, test, engine, objective="velocity"):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        keys = []
        for network in networks:
            s = Study(
                network=network,
                size=size,
                test=test,
                seed=seed,
                horizon=180,
                cadence=5,
                demand=60,
                engine=engine,
            )
            key = uuid5(NAMESPACE_URL, s.model_dump_json() + version("eclipse-sumo"))
            keys.append(key)
            result = root / (key.hex + ".json")
            if not result.exists():
                data = study(s, cache=root / "datasets" / key.hex)
                tmp = result.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, allow_nan=False))
                tmp.replace(result)
        for i, source in enumerate(networks):
            for j, target in enumerate(networks):
                if i == j:
                    continue
                scores = transfer(root, Pair(source=keys[i], target=keys[j]), objective)
                rows.append(
                    dict(
                        seed=seed, source=source.source, target=target.source, **scores
                    )
                )
                print(seed, source.source, target.source, flush=True)
    return dict(
        objective=objective,
        engine=engine,
        horizon=180,
        cadence=5,
        demand=60,
        sumo=version("eclipse-sumo"),
        networks=[
            dict(
                city=n.source,
                junctions=len(n.points),
                roads=len(n.roads),
                zones=n.zones,
                sha256=hashlib.sha256(n.model_dump_json().encode()).hexdigest(),
            )
            for n in networks
        ],
        runs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 107])
    parser.add_argument(
        "--objective", choices=["clean", "velocity"], default="velocity"
    )
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--test", type=int, choices=range(1, 9), default=3)
    parser.add_argument(
        "--engine", choices=["Micro", "Meso", "Free flow"], default="Micro"
    )
    parser.add_argument(
        "--unequal-zones",
        action="store_true",
        help="Use three Ingolstadt zones and four Arbon zones.",
    )
    parser.add_argument("--networks", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.networks:
        networks = [Network.model_validate_json(p.read_text()) for p in args.networks]
        if len(networks) < 2:
            parser.error("Provide at least two network files.")
    else:
        networks = [
            Network.model_validate(
                json.loads(Path("web/src/arbon.json").read_text())["network"]
            ),
            ingolstadt(),
        ]
    if args.unequal_zones:
        if args.networks:
            parser.error("Use --unequal-zones with the bundled layouts.")
        networks[1].zones = networks[1].zones[:3]
    if args.output is None:
        if (
            args.networks
            or args.seeds != [42, 73, 107]
            or (args.size, args.test, args.engine) != (16, 3, "Micro")
        ):
            args.output = Path(".runs/custom-benchmark.json")
        elif args.objective == "clean":
            args.output = Path(
                "results/clean-target-unequal.json"
                if args.unequal_zones
                else "results/clean-target-matched.json"
            )
        else:
            args.output = Path(
                "results/unequal.json" if args.unequal_zones else "results/cities.json"
            )
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Each seed must be distinct.")
    report = benchmark(
        Path(".runs/cities"),
        networks,
        args.seeds,
        args.size,
        args.test,
        args.engine,
        args.objective,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}")
