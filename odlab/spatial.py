"""Graph W1 of time-integrated link occupancy, in metres."""

from math import dist

import networkx as nx
import numpy as np


class RoadTransport:
    def __init__(self, network, edges):
        # Separate directional midpoints, with symmetric travel via junctions.
        graph = nx.Graph()
        self.centres = [len(network.points) + int(i) for i in edges]
        monitored = set(edges)
        for i, (a, b, _) in enumerate(network.roads):
            half = round(500 * dist(network.points[a], network.points[b]))
            if i in monitored:
                centre = len(network.points) + i
                graph.add_edge(a, centre, weight=half)
                graph.add_edge(b, centre, weight=half)
            else:
                graph.add_edge(a, b, weight=2 * half)
        self.graph = graph.to_directed()

    def distance(self, observed, replay):
        a, b = np.asarray(observed), np.asarray(replay)
        for v in (a, b):
            if (
                v.shape != (len(self.centres),)
                or not np.isfinite(v).all()
                or (v < 0).any()
                or (v != np.floor(v)).any()
            ):
                raise ValueError("Expected integer occupancy totals per monitored road")
        x, y = sum(map(int, a)), sum(map(int, b))
        if not x or not y:
            return None
        # Clear denominators before solving to keep all demands integral.
        balance = {
            node: int(j) * x - int(i) * y
            for node, i, j in zip(self.centres, a, b, strict=True)
        }
        if not any(balance.values()):
            return 0.0
        nx.set_node_attributes(self.graph, balance, "demand")
        try:
            cost, _ = nx.network_simplex(self.graph)
        except nx.NetworkXUnfeasible:
            return None
        return cost / (1000 * x * y)
