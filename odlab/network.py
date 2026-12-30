"""Directed networks in local metres. Zones are junctions in the pilot."""

import math
from itertools import permutations

import networkx as nx
from pydantic import BaseModel, ConfigDict, Field, model_validator


MAX_ZONES = 26


class Network(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    points: list[tuple[float, float]] = Field(min_length=2, max_length=4000)
    roads: list[tuple[int, int, float]] = Field(min_length=2, max_length=10000)
    zones: list[int] = Field(min_length=2, max_length=MAX_ZONES)
    lanes: dict[str, int] = Field(default_factory=dict, max_length=10000)
    signals: list[int] = Field(default_factory=list, max_length=4000)
    source: str = Field(max_length=100)
    bounds: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def connected(self):
        nodes = set(range(len(self.points)))
        if len(set(self.zones)) != len(self.zones) or not set(self.zones) <= nodes:
            raise ValueError("Select distinct junctions.")
        if any(abs(x) > 20000 for pt in self.points for x in pt):
            raise ValueError("Network too large.")
        for a, b, v in self.roads:
            if (
                a not in nodes
                or b not in nodes
                or not 1 <= v <= 60
                or math.dist(self.points[a], self.points[b]) < 1
            ):
                raise ValueError("Invalid road geometry or speed.")
        if not set(self.signals) <= nodes or any(
            v not in range(1, 13) for v in self.lanes.values()
        ):
            raise ValueError("Invalid signal or lane count.")
        graph = self.graph()
        if graph.size() != len(self.roads) or not any(
            set(self.zones) <= component
            for component in nx.strongly_connected_components(graph)
        ):
            raise ValueError("Zones must be mutually reachable on distinct roads.")
        return self

    @property
    def pairs(self):
        return len(self.zones) * (len(self.zones) - 1)

    def graph(self):
        g = nx.DiGraph()
        g.add_nodes_from(range(len(self.points)))
        for i, (a, b, v) in enumerate(self.roads):
            g.add_edge(
                a, b, time=math.dist(self.points[a], self.points[b]) / v, index=i
            )
        return g

    def paths(self):
        g = self.graph()
        for a, b in permutations(self.zones, 2):
            path = nx.shortest_path(g, a, b, weight="time")
            yield [g[u][v]["index"] for u, v in zip(path, path[1:])]


def example():
    pts = [
        (x * 180 + 32 * math.sin(y + x * 0.4), y * 150 + 29 * math.sin(x + y * 0.6))
        for y in range(6)
        for x in range(8)
    ]
    roads = []
    for i in range(48):
        for j in [i + 1, i + 8]:
            if (
                j >= 48
                or (j == i + 1 and j % 8 == 0)
                or (i, j)
                in [
                    (2, 10),
                    (16, 17),
                    (20, 28),
                    (26, 27),
                    (35, 43),
                    (13, 14),
                    (29, 37),
                    (8, 9),
                    (33, 34),
                ]
            ):
                continue
            speed = (
                16
                if (i // 8 == 2 and j == i + 1) or (i % 8 == 4 and j == i + 8)
                else 10
            )
            roads.extend([(i, j, speed), (j, i, speed)])
    return Network(
        points=pts, roads=roads, zones=[8, 42, 39, 5], source="Westbank · synthetic"
    )


def osm(data, bounds):
    """Bounded Overpass JSON. Keep drivable segments inside the rectangle."""
    west, south, east, north = bounds
    if not (
        -180 <= west < east <= 180
        and -85 <= south < north <= 85
        and max(east - west, north - south) <= 0.06
    ):
        raise ValueError("Zoom in to a smaller area.")
    g = nx.DiGraph()
    speed = {
        "motorway": 28,
        "trunk": 22,
        "primary": 16,
        "secondary": 14,
        "tertiary": 12,
        "residential": 8,
        "unclassified": 10,
        "living_street": 4,
    }
    for way in data["elements"]:
        t = way.get("tags", {})
        kind = t.get("highway", "").removesuffix("_link")
        if kind not in speed or any(
            t.get(k) in ["no", "private"]
            for k in ("vehicle", "access", "motor_vehicle")
        ):
            continue
        direction = t.get(
            "oneway",
            "yes" if kind == "motorway" or t.get("junction") == "roundabout" else "no",
        )
        ids = way["nodes"]
        geom = way["geometry"]
        for n, (a, b) in enumerate(zip(ids, ids[1:])):
            pair = geom[n : n + 2]
            if not all(
                p and west <= p["lon"] <= east and south <= p["lat"] <= north
                for p in pair
            ):
                continue
            xy = [
                (
                    (p["lon"] - west) * 111320 * math.cos(math.radians(south)),
                    (p["lat"] - south) * 111320,
                )
                for p in pair
            ]
            if math.dist(*xy) < 2:
                continue
            for node, pt in zip([a, b], xy):
                g.add_node(node, point=pt)
            if direction != "-1":
                g.add_edge(a, b, v=speed[kind])
            if direction not in ["yes", "true", "1"]:
                g.add_edge(b, a, v=speed[kind])
    core = sorted(max(nx.strongly_connected_components(g), key=len, default=[]))
    if len(core) < 2:
        raise ValueError("No connected road loop. Widen the crop or move inland.")
    if len(core) > 4000:
        raise ValueError("More than 4000 connected nodes. Reduce the crop.")
    idx = {n: i for i, n in enumerate(core)}
    pts = [g.nodes[n]["point"] for n in core]
    roads = [(idx[a], idx[b], v) for a, b, v in g.subgraph(core).edges(data="v")]
    zones = [0]
    while len(zones) < min(4, len(core)):
        zones.append(
            max(
                range(len(core)),
                key=lambda i: min(math.dist(pts[i], pts[j]) for j in zones),
            )
        )
    return Network(
        points=pts,
        roads=roads,
        zones=zones,
        source="OpenStreetMap · simplified",
        bounds=bounds,
    )
