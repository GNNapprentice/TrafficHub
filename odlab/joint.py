"""Balanced transport on directed link midpoints × sample times."""

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

TIME_PRICE = 5.0  # metres per second of mismatch
MAX_PAIRS = 500_000


def road_costs(road):
    nodes = list(road.graph)
    indexes = {n: i for i, n in enumerate(nodes)}
    centres = [indexes[i] for i in road.centres]
    graph = nx.to_scipy_sparse_array(road.graph, nodelist=nodes, dtype=float)
    return dijkstra(graph, indices=centres)[:, centres] / 1000


def joint(x, y, roads, step=5, price=TIME_PRICE):
    """Cancel common mass, then solve the residual Kantorovich problem."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or y.shape != x.shape
        or roads.shape != (x.shape[1],) * 2
        or not np.isfinite([step, price]).all()
        or min(step, price) <= 0
        or any(not np.isfinite(v).all() or (v < 0).any() for v in (x, y))
    ):
        raise ValueError("Expected aligned nonnegative counts and positive time scale")
    if not x.sum() or not y.sum():
        return None
    delta = x / x.sum() - y / y.sum()
    t, i = np.nonzero(delta > 1e-14)
    u, j = np.nonzero(delta < -1e-14)
    m, n = len(i), len(j)
    if not m and not n:
        return 0.0
    if not m or not n or m * n > MAX_PAIRS:
        return None
    c = roads[i[:, None], j] + price * step * np.abs(t[:, None] - u)
    rhs = np.r_[delta[t, i], -delta[u, j]]
    # Seed a feasible monotone coupling plus short arcs. A disconnected
    # network needs all finite arcs to establish feasibility.
    if np.isfinite(c).all():
        left, right = rhs[:m].cumsum(), rhs[m:].cumsum()
        mask = (left[:, None] >= np.r_[0, right[:-1]]) & (
            right >= np.r_[0, left[:-1]][:, None]
        )
        mask |= c <= np.partition(c, min(n - 1, 6), axis=1)[:, min(n - 1, 6), None]
        mask |= c <= np.partition(c, min(m - 1, 3), axis=0)[min(m - 1, 3)]
    else:
        mask = np.isfinite(c)
    while True:
        a, b = np.nonzero(mask)
        if not len(a):
            return None
        cols = np.arange(len(a))
        matrix = coo_matrix(
            (np.ones(2 * len(a)), (np.r_[a, m + b], np.r_[cols, cols])),
            shape=(m + n, len(a)),
        ).tocsc()
        result = linprog(
            c[a, b],
            A_eq=matrix,
            b_eq=rhs,
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-10, "presolve": False},
        )
        if result.status == 2:
            return None
        if not result.success:
            raise RuntimeError("Joint transport optimization failed")
        dual = result.eqlin.marginals
        reduced = c - dual[:m, None] - dual[m:]
        reduced[mask] = np.inf
        if reduced.min() >= -1e-7:
            return float(result.fun)
        # Add most violated constraints from both sides.
        mask |= (reduced < -1e-7) & (
            (reduced <= reduced.min(axis=1)[:, None]) | (reduced <= reduced.min(axis=0))
        )
