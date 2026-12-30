import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from pydantic import BaseModel, Field, model_validator

from .network import Network


class Scenario(BaseModel, extra="forbid"):
    network: Network
    departure_percent: int = Field(default=75, ge=1, le=100)
    concentration: float = Field(default=1.5, ge=0.05, le=100)
    headway: float = Field(default=1, ge=1, le=5)
    gap: float = Field(default=2.5, ge=0.5, le=15)
    departure_alpha: float = Field(default=1, ge=0.1, le=50)
    departure_beta: float = Field(default=1, ge=0.1, le=50)
    segment_length: float = Field(default=98, ge=10, le=1000)
    free_headway: float = Field(default=1.13, ge=0.2, le=10)
    reroute: int = Field(default=0, ge=0, le=3600)
    trucks: int = Field(default=0, ge=0, le=100)
    engine: Literal["Free flow", "Micro", "Meso"] = "Free flow"
    seed: int = Field(default=42, ge=0, le=10000000)
    demand: int = Field(default=180, ge=1, le=2000)
    horizon: int = Field(default=600, ge=60, le=3600)
    cadence: int = Field(default=15, ge=1, le=3600)

    @model_validator(mode="after")
    def validate_frames(self):
        if self.cadence > self.horizon:
            raise ValueError("Snapshot interval cannot exceed duration.")
        if (self.horizon // self.cadence) * len(self.network.roads) > 4000000:
            raise ValueError(
                "Over 4 million link observations. Increase interval or reduce duration or crop."
            )
        return self


def available():
    return all(shutil.which(x) for x in ["sumo", "netconvert"])


def demand(s, seed, total=None):
    rng = np.random.default_rng(seed)
    size = (
        total
        if total is not None
        else int(rng.integers(max(1, s.demand // 2), s.demand * 3 // 2 + 1))
    )
    return rng.multinomial(
        size, rng.dirichlet(np.ones(s.network.pairs) * s.concentration)
    )


def schedule(s, y, seed):
    rng = np.random.default_rng([seed, 37])
    pairs = np.repeat(np.arange(s.network.pairs), y)
    rng.shuffle(pairs)
    span = max(1, s.horizon * s.departure_percent // 100)
    if s.departure_alpha == s.departure_beta == 1:
        times = rng.integers(0, span, len(pairs))
    else:
        times = (
            (span * rng.beta(s.departure_alpha, s.departure_beta, len(pairs)))
            .astype(int)
            .clip(0, span - 1)
        )
    return list(zip(np.sort(times).tolist(), pairs.tolist()))


def free(s, paths, trips):
    # Continuous motion at nominal speed, observed at the end of each cadence.
    times = np.arange(s.cadence, s.horizon + 1, s.cadence)
    x = np.zeros((len(times), len(s.network.roads)), np.int32)
    durations = [
        math.dist(s.network.points[a], s.network.points[b]) / v
        for a, b, v in s.network.roads
    ]
    for depart, k in trips:
        for e in paths[k]:
            exit_at = depart + durations[e]
            x[
                max(0, math.ceil(depart / s.cadence) - 1) : math.ceil(
                    exit_at / s.cadence
                )
                - 1,
                e,
            ] += 1
            depart = exit_at
    return x


def write_project(root, s, paths, trips, seed, y):
    nodes = ET.Element("nodes")
    for i, (x, z) in enumerate(s.network.points):
        ET.SubElement(
            nodes,
            "node",
            id=str(i),
            x=str(x),
            y=str(z),
            type="traffic_light" if i in s.network.signals else "priority",
        )
    edges = ET.Element("edges")
    for i, (a, b, v) in enumerate(s.network.roads):
        ET.SubElement(
            edges,
            "edge",
            {
                "id": str(i),
                "from": str(a),
                "to": str(b),
                "speed": str(v),
                "numLanes": str(s.network.lanes.get(f"{a}:{b}", 1)),
            },
        )
    routes = ET.Element("routes")
    custom = s.engine == "Micro" and (s.headway != 1 or s.gap != 2.5)
    if custom:
        ET.SubElement(
            routes,
            "vType",
            id="passenger",
            vClass="passenger",
            tau=str(s.headway),
            minGap=str(s.gap),
        )
    if s.trucks:
        ET.SubElement(
            routes,
            "vType",
            id="freight",
            vClass="truck",
            length="10",
            accel="1.1",
            maxSpeed="25",
        )
    fleet = np.random.default_rng([seed, 71])
    for k, path in enumerate(paths):
        ET.SubElement(routes, "route", id=f"r{k}", edges=" ".join(map(str, path)))
    for i, (t, k) in enumerate(trips):
        vehicle = ET.SubElement(
            routes, "vehicle", id=f"v{i}", depart=str(t), route=f"r{k}"
        )
        if s.trucks and fleet.integers(100) < s.trucks:
            vehicle.set("type", "freight")
        elif custom:
            vehicle.set("type", "passenger")
    config = ET.Element("configuration")
    for key, options in {
        "input": {"net-file": "city.net.xml", "route-files": "trips.rou.xml"},
        "time": {"begin": 0, "end": s.horizon + 1, "step-length": 1},
        "mesoscopic": {"mesosim": str(s.engine == "Meso").lower()},
        "random_number": {"seed": seed},
    }.items():
        group = ET.SubElement(config, key)
        for name, val in options.items():
            ET.SubElement(group, name, value=str(val))
    if s.engine == "Meso":
        meso = config.find("mesoscopic")
        ET.SubElement(meso, "meso-edgelength", value=str(s.segment_length))
        ET.SubElement(meso, "meso-tauff", value=str(s.free_headway))
    if s.reroute:
        group = ET.SubElement(config, "routing")
        ET.SubElement(group, "device.rerouting.probability", value="1")
        ET.SubElement(group, "device.rerouting.period", value=str(s.reroute))
    for name, obj in [
        ("city.nod.xml", nodes),
        ("city.edg.xml", edges),
        ("trips.rou.xml", routes),
        ("city.sumocfg", config),
    ]:
        ET.indent(obj)
        ET.ElementTree(obj).write(root / name, encoding="utf-8", xml_declaration=True)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                **s.model_dump(),
                "seed": seed,
                "requestedODOffDiagonalRowMajor": y.tolist(),
                "attribution": "© OpenStreetMap contributors, ODbL https://www.openstreetmap.org/copyright"
                if s.network.bounds
                else "Synthetic",
            }
        )
    )
    (root / "README.txt").write_text(
        "Run from this directory with Eclipse SUMO installed.\nnetconvert -n city.nod.xml -e city.edg.xml -o city.net.xml\nsumo-gui -c city.sumocfg\nFree flow previews export to microscopic SUMO. See manifest.json for routing. Simplified junctions and optional SUMO-generated signals. See manifest.json for provenance.\n"
    )


def execute(root, *args):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SUPABASE_", "GRAFANA_LOKI_", "MODAL_", "ODLAB_OWNER_"))
    }
    p = subprocess.run(
        args, cwd=root, capture_output=True, text=True, timeout=60, env=env
    )
    if p.returncode:
        raise ValueError(p.stderr[-500:] or "SUMO command failed.")
    return p.stdout


def convert(root):
    execute(
        root,
        "netconvert",
        "-n",
        "city.nod.xml",
        "-e",
        "city.edg.xml",
        "-o",
        "city.net.xml",
    )


def export(s, file):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        y = demand(s, s.seed, s.demand)
        write_project(
            root, s, list(s.network.paths()), schedule(s, y, s.seed), s.seed, y
        )
        if available():
            convert(root)
        with ZipFile(file, "w", ZIP_DEFLATED) as archive:
            for path in root.iterdir():
                archive.write(path, path.name)


def snapshots(root, s, tripinfo=False):
    execute(
        root,
        "sumo",
        "-c",
        "city.sumocfg",
        "--fcd-output",
        "vehicles.xml",
        "--fcd-output.attributes",
        "id,edge" if s.engine == "Meso" else "id,lane",
        "--device.fcd.period",
        str(s.cadence),
        "--no-step-log",
        *(["--tripinfo-output", "trips.xml"] if tripinfo else []),
    )
    return parse_fcd(root / "vehicles.xml", s)


def parse_fcd(path, s):
    x = np.zeros((s.horizon // s.cadence, len(s.network.roads)), np.int32)
    seen = set()
    for _, node in ET.iterparse(path):
        if node.tag != "timestep":
            continue
        t = int(float(node.attrib["time"]))
        if t and t % s.cadence == 0 and t <= s.horizon:
            seen.add(t)
            for veh in node.findall("vehicle"):
                edge = (
                    veh.attrib.get("edge")
                    or veh.attrib.get("lane", "").rsplit("_", 1)[0]
                )
                if not edge:
                    raise ValueError("Missing FCD lane or edge")
                if not edge.startswith(":"):
                    x[t // s.cadence - 1, int(edge)] += 1
        node.clear()
    if len(seen) != len(x):
        raise ValueError("Incomplete SUMO snapshots.")
    return x


def simulate(s, paths, y, seed, root):
    trips = schedule(s, y, seed)
    if s.engine == "Free flow":
        return free(s, paths, trips)
    if not available():
        raise ValueError("Install eclipse-sumo first.")
    write_project(root, s, paths, trips, seed, y)
    if not (root / "city.net.xml").exists():
        convert(root)
    return snapshots(root, s)
