"""Shared path features for fixed-route, multi-zone problems."""

import math

import numpy as np
from scipy.optimize import nnls


def design(network, edges):
    travel = np.array(
        [
            math.dist(network.points[u], network.points[v]) / speed
            for u, v, speed in network.roads
        ]
    )
    indices = {edge: row for row, edge in enumerate(edges)}
    matrix = np.zeros((len(edges), network.pairs))
    for column, path in enumerate(network.paths()):
        for edge in path:
            if edge in indices:
                matrix[indices[edge], column] = travel[edge]
    return matrix


def features(network, edges, x, step):
    # Approximate vehicle-seconds = route traversal time times trip counts.
    a = design(network, edges)
    b = x.sum(1) * step
    fit = np.stack([nnls(a, v)[0] for v in b])
    route = a > 0
    unique = route & (route.sum(1, keepdims=True) == 1)

    def avg(mask):
        return (b @ mask) / np.maximum((a * mask).sum(0), 0.01)

    tt = a.sum(0)
    unique_share = (a * unique).sum(0) / tt
    total = fit.sum(1, keepdims=True)
    common = (
        avg(route),
        avg(unique),
        fit,
        fit**0.5,
        fit * unique_share,
        fit / np.maximum(total, 1) * 180,
        total / fit.shape[1] + 0 * fit,
        tt + 0 * fit,
        unique_share + 0 * fit,
    )
    return np.stack(common, axis=-1)


def calibrate(f, y, q):
    train = f.reshape(-1, f.shape[-1])
    mu = train.mean(0)
    scale = train.std(0).clip(0.001)
    z = (train - mu) / scale
    weights = np.linalg.solve(
        z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (y.reshape(-1) - y.mean())
    )
    return (y.mean() + (q - mu) / scale @ weights).clip(0)


def pooled(x, y, q):
    # Network-specific ridge on time-integrated link counts.
    z = x.sum(1)
    center = z.mean(0)
    std = z.std(0).clip(1)
    z = (z - center) / std
    w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 2, z.T @ (y - y.mean(0)))
    return (y.mean(0) + (q.sum(1) - center) / std @ w).clip(0)


def route_mlp(features_train, labels, query, seed):
    """One shared nonlinear regressor across OD pairs, irrespective of zone count."""
    import torch
    from torch import nn

    x = features_train.reshape(-1, features_train.shape[-1])
    center, scale = x.mean(0), x.std(0).clip(0.01)

    def encode(values):
        return torch.tensor(
            ((values - center) / scale).clip(-6, 6), dtype=torch.float32
        )

    x = encode(x)
    y = torch.tensor(labels.reshape(-1, 1), dtype=torch.float32)
    mean, std = y.mean(), y.std().clamp_min(1)
    target = (y - mean) / std
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(120):
            ids = torch.randint(len(x), (min(1024, len(x)),))
            loss = (net(x[ids]) - target[ids]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            return (net(encode(query)).squeeze(-1) * std + mean).clamp_min(0).numpy()
