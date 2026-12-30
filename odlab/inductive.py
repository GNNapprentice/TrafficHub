"""CPU transfer over the graph of OD routes that share directed links."""

import numpy as np
import torch
from torch import nn

from .routes import design


def route_graph(network, edges):
    incidence = (design(network, edges) > 0).astype(float)
    overlap = incidence.T @ incidence
    np.fill_diagonal(overlap, 0)
    return torch.tensor(
        overlap / overlap.sum(1, keepdims=True).clip(1), dtype=torch.float32
    )


def inputs(network, edges, frames, features):
    # Pool observations separately in four time windows along every route.
    travel = design(network, edges)
    route = (travel > 0) / travel.sum(0).clip(0.01)
    windows = [part.sum(1) @ route * 5 for part in np.array_split(frames, 4, axis=1)]
    return np.concatenate([features, np.stack(windows, axis=2)], axis=2)


class RouteGraph(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 24), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x, graph):
        h = self.encode(x)
        return self.readout(torch.cat([h, graph @ h], dim=-1)).squeeze(-1)


def denoise(net, x, graph, noisy, t):
    return net(
        torch.cat([x, noisy[..., None], t.expand_as(noisy)[..., None]], dim=-1), graph
    )


def graph_transfer(
    train,
    labels,
    source_graph,
    query,
    target_graph,
    seed,
    ceiling,
    objective="velocity",
):
    """Return point estimates and 64 joint OD draws. No target labels enter here."""
    if objective not in ("velocity", "clean"):
        raise ValueError("Unsupported diffusion training objective.")
    x, q = [torch.as_tensor(a, dtype=torch.float32) for a in (train, query)]
    mu = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.01)
    x, q = [((v - mu) / scale).clamp(-6, 6) for v in (x, q)]
    y = torch.tensor(labels, dtype=torch.float32)
    # Express each pair relative to uniform demand on the training network.
    total = y.sum(1).mean()
    y = y * y.shape[1] / total - 1
    points = []
    with torch.random.fork_rng(devices=[]):
        for diffuse in (False, True):
            torch.random.default_generator.manual_seed(int(seed) + int(diffuse))
            net = RouteGraph(x.shape[-1] + 2 * int(diffuse))
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
            batch = min(len(x), max(1, 1024 // x.shape[1]))
            for _ in range(180 if diffuse else 120):
                ids = torch.randint(len(x), (batch,))
                truth = y[ids]
                if diffuse:
                    t = torch.randint(1, 17, (batch, 1)) / 16
                    angle = t * torch.pi / 2
                    noise = torch.randn_like(truth)
                    noisy = angle.cos() * truth + angle.sin() * noise
                    if objective == "velocity":
                        truth = angle.cos() * noise - angle.sin() * truth
                    output = denoise(net, x[ids], source_graph, noisy, t)
                else:
                    output = net(x[ids], source_graph)
                loss = (output - truth).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                unit = total / q.shape[1]
                if not diffuse:
                    points.append(
                        ((net(q, target_graph) + 1) * unit).clamp_min(0).numpy()
                    )
                    continue
                # Deterministic cosine-schedule DDIM updates from independent noise.
                angles = torch.linspace(0, torch.pi / 2, 17)
                draws = []
                repeats = min(64, max(1, 2048 // (len(q) * q.shape[1])))
                for offset in range(0, 64, repeats):
                    values = q.repeat(min(repeats, 64 - offset), 1, 1)
                    z = torch.randn(values.shape[:2])
                    for step in range(16, 0, -1):
                        predicted = denoise(
                            net, values, target_graph, z, torch.tensor(step / 16)
                        )
                        if objective == "velocity":
                            clean = (
                                angles[step].cos() * z - angles[step].sin() * predicted
                            )
                            noise = (
                                angles[step].sin() * z + angles[step].cos() * predicted
                            )
                        else:
                            clean = predicted
                            noise = (z - angles[step].cos() * clean) / angles[
                                step
                            ].sin()
                        z = (
                            angles[step - 1].cos() * clean
                            + angles[step - 1].sin() * noise
                        )
                    draws.append(
                        ((z + 1) * unit).clamp_min(0).reshape(-1, len(q), q.shape[1])
                    )
                raw = torch.cat(draws)
                factor = (raw.sum(-1, keepdim=True) / ceiling).clamp_min(1)
                samples = (raw / factor).numpy()
    return points[0], samples, int((factor > 1).sum())


def intervals(samples, truth):
    low, high = np.quantile(samples, [0.05, 0.95], axis=0)
    width = high - low
    score = width + 20 * (np.maximum(low - truth, 0) + np.maximum(truth - high, 0))
    return dict(
        draws=len(samples),
        coverage=float(((truth >= low) & (truth <= high)).mean()),
        width=float(width.mean()),
        interval_score=float(score.mean()),
    )
