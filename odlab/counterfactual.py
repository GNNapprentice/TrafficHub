"""Paired experiments on one set of zones, with departure-time diversions."""

import math
from itertools import pairwise, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from .network import Network
from .routes import calibrate, features
from .simulation import (
    Scenario,
    available,
    convert,
    demand,
    free,
    schedule,
    snapshots,
    write_project,
)


class Experiment(BaseModel, extra="forbid"):
    base: Scenario
    network: Network
    blocked: list[tuple[int, int]] = Field(default_factory=list, max_length=24)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    extra: int = Field(default=0, ge=0, le=300)
    transfer: bool = False


def diversions(net, blocked):
    g = net.graph()
    for link in set(blocked):
        if not g.has_edge(*link):
            raise ValueError("Incident road is missing from the edited network.")
        g.remove_edge(*link)
    try:
        for a, b in permutations(net.zones, 2):
            nodes = nx.shortest_path(g, a, b, weight="time")
            yield [g[u][v]["index"] for u, v in pairwise(nodes)]
    except nx.NetworkXNoPath:
        raise ValueError(
            "Incident would disconnect zones. Keep a diversion open."
        ) from None


def critical(net, y):
    # Screen the most traversed directed edges without re-running the simulator.
    paths = list(net.paths())
    pairs = list(permutations(net.zones, 2))
    graph = net.graph()
    times = [math.dist(net.points[a], net.points[b]) / v for a, b, v in net.roads]
    exposure = [
        sum(int(count) for count, p in zip(y, paths) if e in p)
        for e in range(len(times))
    ]
    rows = []
    for e in sorted(range(len(times)), key=exposure.__getitem__, reverse=True)[:12]:
        if not exposure[e]:
            break
        a, b, _ = net.roads[e]
        graph.remove_edge(a, b)
        lost = 0
        delay = 0.0
        for (u, v), p, count in zip(pairs, paths, y.tolist()):
            if e not in p or not count:
                continue
            try:
                dt = nx.shortest_path_length(graph, u, v, weight="time") - sum(
                    times[i] for i in p
                )
                delay += count * max(0, dt)
            except nx.NetworkXNoPath:
                lost += count
        graph.add_edge(a, b, time=times[e])
        rows.append(
            {
                "a": a,
                "b": b,
                "trips": exposure[e],
                "lost": lost,
                "minutes": round(delay / 60, 2),
            }
        )
    return sorted(rows, key=lambda r: (r["lost"], r["minutes"]), reverse=True)


def run_one(s, trips, blocked, start, end):
    paths = list(s.network.paths())
    if blocked:
        paths += list(diversions(s.network, blocked))
    assignments = [
        (t, k + s.network.pairs if blocked and start <= t < end else k)
        for t, k in trips
    ]
    y = np.bincount([k for _, k in trips], minlength=s.network.pairs)
    if s.engine == "Free flow":
        frames = free(s, paths, assignments)
        net = s.network
        times = [math.dist(net.points[a], net.points[b]) / v for a, b, v in net.roads]
        durations = [sum(times[i] for i in p) for p in paths]
        completed = [
            durations[k] for t, k in assignments if t + durations[k] <= s.horizon
        ]
        loss = 0.0
    else:
        if not available():
            raise ValueError("Install SUMO to use this engine.")
        with TemporaryDirectory() as d:
            root = Path(d)
            write_project(root, s, paths, assignments, s.seed, y)
            convert(root)
            frames = snapshots(root, s, tripinfo=True)
            info = ET.parse(root / "trips.xml").findall("tripinfo")
            completed = [
                float(v.attrib["duration"]) + float(v.attrib["departDelay"])
                for v in info
            ]
            loss = sum(
                float(v.attrib["timeLoss"]) + float(v.attrib["departDelay"])
                for v in info
            )
    return (
        frames,
        y,
        {
            "requested": len(trips),
            "completed": len(completed),
            "p90": round(float(np.percentile(completed, 90)), 2) if completed else None,
            "travel": round(sum(completed) / len(completed), 2) if completed else None,
            "delay": round(loss / len(completed), 2) if completed else None,
        },
    )


def probe(s, other, x, z, y, w):
    # Fit on independent source-only free-flow simulations. No evaluation labels enter fit.
    paths = list(s.network.paths())
    labels = []
    train = []
    for seed in range(s.seed + 1, s.seed + 17):
        target = demand(s, seed)
        train.append(free(s, paths, schedule(s, target, seed)))
        labels.append(target)

    def encode(net, obs):
        edges = sorted({i for path in net.paths() for i in path})
        return features(net, edges, np.asarray(obs)[:, :, edges], s.cadence)

    query = np.concatenate([encode(s.network, [x]), encode(other, [z])])
    pred = calibrate(encode(s.network, train), np.asarray(labels), query)
    return np.abs(pred - np.stack([y, w])).mean(axis=1).round(3).tolist()


def experiment(p: Experiment):
    s = p.base
    if p.blocked and s.reroute:
        raise ValueError(
            "Choose fixed routing for temporary incidents to keep vehicles on assigned diversions."
        )
    if p.network.points != s.network.points or p.network.zones != s.network.zones:
        raise ValueError("Preserve junctions and zones for paired experiments.")
    if not p.start < p.end <= s.horizon:
        raise ValueError("Choose a valid time window within the simulation.")
    y = demand(s, s.seed, s.demand)
    trips = schedule(s, y, s.seed)
    scenario = list(trips)
    if p.extra:
        rng = np.random.default_rng([s.seed, 97])
        scenario += list(
            zip(
                rng.integers(p.start, p.end, p.extra).tolist(),
                rng.choice(len(y), p.extra, p=y / y.sum()).tolist(),
            )
        )
        scenario.sort(key=lambda v: v[0])
    x, y, left = run_one(s, trips, [], 0, 0)
    z, w, right = run_one(
        s.model_copy(update={"network": p.network}), scenario, p.blocked, p.start, p.end
    )
    return {
        "before": left,
        "after": right,
        "x": x.tolist(),
        "z": z.tolist(),
        "critical": critical(s.network, y),
        "mae": probe(s, p.network, x, z, y, w) if p.transfer else None,
    }
