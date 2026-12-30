import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack

from odlab.joint import joint


def test_swap_and_limits():
    d = np.array([[0, 80], [80, 0]])
    x = np.eye(2)
    y = x[::-1]
    assert joint(x, y, d, step=10) == 50
    assert joint(y, x, d, step=10, price=12) == 80
    assert joint(x, 2 * x, d) == 0
    assert joint(x, x * 0, d) is None
    assert joint([[1, 0], [0, 0]], [[0, 0], [0, 1]], d) == 105
    assert joint([[1, 0]], [[0, 1]], np.array([[0, np.inf], [np.inf, 0]])) is None
    assert joint(np.tile(x, (400, 1)), np.tile(y, (400, 1)), d) is None
    with pytest.raises(ValueError):
        joint(x, -y, d)


def test_against_full_plan():
    rng = np.random.default_rng(123)
    loc = np.arange(4) * 37
    d = np.abs(loc[:, None] - loc)
    t = np.arange(6) * 25
    cost = np.tile(d, (6, 6)) + np.repeat(np.repeat(np.abs(t[:, None] - t), 4, 0), 4, 1)
    mat = vstack([kron(eye(24), np.ones((1, 24))), kron(np.ones((1, 24)), eye(24))])
    for _ in range(10):
        x, y = rng.integers(0, 10, size=(2, 6, 4))
        rhs = np.r_[x.ravel() / x.sum(), y.ravel() / y.sum()]
        full = linprog(cost.ravel(), A_eq=mat, b_eq=rhs)
        assert full.success
        assert joint(x, y, d) == pytest.approx(full.fun, abs=1e-7)


def test_marginal_bound():
    r = json.loads(Path("results/paired-arbon.json").read_text())
    for row in [*r["rows"], r["reference"]]:
        assert len(row["joint"]) == 12
        for score, road, time in zip(
            row["joint"], row["spatial"], row["timing"], strict=True
        ):
            assert score + 1e-7 >= road + r["timePrice"] * time
