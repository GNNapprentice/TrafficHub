"""Validate the Arbon graph scores against a dense Kantorovich transport plan."""

import json
import math
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron, vstack
from scipy.sparse.csgraph import dijkstra

from odlab.spatial import RoadTransport

with open("results/paired-arbon.json") as file:
    r = json.load(file)
p = r["layout"]["points"]
roads = r["layout"]["roads"]
g = np.zeros((len(p) + len(roads),) * 2)
for i, (a, b, _) in enumerate(roads):
    for k in (a, b):
        g[k, len(p) + i] = round(math.dist(p[a], p[b]) * 500) / 1000
ids = np.array(r["edges"]) + len(p)
D = dijkstra(csr_matrix(g), directed=False, indices=ids)[:, ids]
solver = RoadTransport(SimpleNamespace(**r["layout"]), r["edges"])
errors = []
for row in r["rows"] + [r["reference"]]:
    for x, y, c in zip(r["occupancy"], row["occupancy"], row["spatial"], strict=True):
        assert solver.distance(x, y) == c
        x = np.array(x) / sum(x)
        y = np.array(y) / sum(y)
        cost = D[x > 0][:, y > 0]
        m, n = cost.shape
        A = vstack([kron(eye(m), np.ones((1, n))), kron(np.ones((1, m)), eye(n))])
        res = linprog(
            cost.ravel(), A_eq=A, b_eq=np.r_[x[x > 0], y[y > 0]], method="highs"
        )
        assert res.success
        errors.append(abs(res.fun - c))
print(len(errors), max(errors))
assert len(errors) == 768 and max(errors) < 1e-8
