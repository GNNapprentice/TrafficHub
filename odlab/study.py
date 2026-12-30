"""Paired exploratory comparisons. The final evaluation split stays separate."""

import hashlib
import json
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from pydantic import BaseModel, Field, model_validator
from torch import nn

from .replay import evaluate
from .routes import calibrate, features, pooled
from .simulation import Scenario, demand, simulate

torch.set_num_threads(2)


class Training(BaseModel, extra="forbid"):
    graph_epochs: int = Field(default=100, ge=1, le=1000)
    diffusion_epochs: int = Field(default=220, ge=1, le=1000)
    batch: int = Field(default=32, ge=1, le=512)
    rate: float = Field(default=0.003, ge=0.000001, le=0.1)


class Study(Scenario):
    training_config: Training = Field(default_factory=Training)
    project: str = Field(default="", max_length=80)
    size: int = Field(default=64, ge=4, le=512)
    test: int = Field(default=16, ge=1, le=64)
    neural: bool = False

    training_sizes: list[int] | None = Field(default=None, min_length=1, max_length=24)
    input_intervals: list[int] | None = Field(default=None, min_length=1, max_length=24)

    @property
    def sizes(self):
        return sorted(set(self.training_sizes or [self.size // 2, self.size]))

    @property
    def intervals(self):
        return sorted(set(self.input_intervals or [5, self.cadence, 60]))

    @model_validator(mode="after")
    def check_grid(self):
        if min(self.sizes) < 2 or max(self.sizes) != self.size:
            raise ValueError(
                "Training sizes must start at 2 or above and include the full training count as their maximum."
            )
        if (
            min(self.intervals) < 1
            or max(self.intervals) > self.horizon
            or self.cadence not in self.intervals
        ):
            raise ValueError(
                "Use intervals within the simulation and include the selected cadence."
            )
        if len(self.sizes) * len(self.intervals) > 24:
            raise ValueError("Use at most 24 training size and interval combinations.")
        return self

    @property
    def clock(self):
        # Finest common timeline needed for input and replay comparisons.
        return gcd(5, *self.intervals)


def adjacency(network, edges):
    # Incoming messages between consecutive directed segments except U turns.
    roads = [network.roads[i][:2] for i in edges]
    a = torch.tensor([[float(v == x and u != y) for u, v in roads] for x, y in roads])
    return a / a.sum(1, keepdim=True).clamp(min=1)


class Encoder(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.register_buffer("a", a)
        self.temporal = nn.Sequential(
            nn.Conv2d(2, 8, (3, 1), padding=(1, 0)),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, None)),
        )
        self.readout = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * len(a), 48), nn.SiLU()
        )

    def forward(self, x):
        features = torch.stack([x, x @ self.a.T], 1)
        return self.readout(self.temporal(features))


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def neural_fit(
    x,
    y,
    test,
    a,
    seed,
    diffuse,
    log=lambda *args: None,
    checkpoint=None,
    device="cpu",
    *,
    config=None,
    recover=False,
):
    config = config or Training()
    torch.manual_seed(seed)
    train, truth, query = [
        torch.as_tensor(z, dtype=torch.float32, device=device) for z in (x, y, test)
    ]
    mean = truth.mean(0)
    std = truth.std(0).clamp(min=1)
    target = (truth - mean) / std
    encoder, head = modules(a, truth.shape[1], diffuse)
    encoder.to(device)
    head.to(device)
    optim = torch.optim.AdamW(
        [*encoder.parameters(), *head.parameters()], lr=config.rate
    )
    steps = 32
    alpha = 1 - torch.linspace(0.001, 0.30, steps, device=query.device)
    bar = alpha.cumprod(0)
    epochs = config.diffusion_epochs if diffuse else config.graph_epochs
    losses = []
    if recover:
        partial = checkpoint.with_suffix(".partial")
        saved = checkpoint if checkpoint.exists() else partial
        if saved.exists():
            state = torch.load(saved, map_location="cpu", weights_only=True)
            encoder.load_state_dict(state["encoder"])
            head.load_state_dict(state["head"])
            losses = state["losses"]
            if len(losses) < epochs:
                optim.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            for i, loss_value in enumerate(losses, 1):
                log(i, epochs, loss_value)
            if len(losses) == epochs:
                partial.unlink(missing_ok=True)
                return predict(encoder, head, query, mean, std, diffuse)

    for epoch in range(len(losses) + 1, epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(train), device=device).split(config.batch):
            context = encoder(train[idx])
            label = target[idx]
            if diffuse:
                t = torch.randint(steps, (len(idx), 1), device=device)
                noise = torch.randn_like(label)
                z = bar[t].sqrt() * label + (1 - bar[t]).sqrt() * noise
                context = torch.cat([context, z, t.float() / steps], 1)
                label = noise
            loss = (head(context) - label).square().mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / len(train))
        if recover and (epoch % 10 == 0 or epoch == epochs):
            state = dict(
                encoder=encoder.state_dict(),
                head=head.state_dict(),
                mean=mean,
                std=std,
                losses=losses,
                rng=torch.get_rng_state(),
            )
            if epoch == epochs:
                atomic_save(state, checkpoint)
                partial.unlink(missing_ok=True)
            else:
                atomic_save(dict(state, optimizer=optim.state_dict()), partial)
        log(epoch, epochs, losses[-1])
    if checkpoint and not recover:
        torch.save(
            dict(
                encoder=encoder.state_dict(), head=head.state_dict(), mean=mean, std=std
            ),
            checkpoint,
        )
    return predict(encoder, head, query, mean, std, diffuse)


def modules(a, outputs, diffuse):
    return Encoder(a), nn.Sequential(
        nn.Linear(49 + outputs if diffuse else 48, 96),
        nn.SiLU(),
        nn.Linear(96, outputs),
    )


def predict(encoder, head, query, mean, std, diffuse):
    outputs = len(mean)
    steps = 32
    alpha = 1 - torch.linspace(0.001, 0.30, steps, device=query.device)
    bar = alpha.cumprod(0)
    with torch.no_grad():
        context = encoder(query)
        if diffuse:
            context = context.repeat(32, 1)
            z = torch.randn(len(context), outputs, device=query.device)
            for i in reversed(range(steps)):
                pred = head(
                    torch.cat(
                        [
                            context,
                            z,
                            torch.full((len(z), 1), i / steps, device=query.device),
                        ],
                        1,
                    )
                )
                z = (z - (1 - alpha[i]) * pred / (1 - bar[i]).sqrt()) / alpha[i].sqrt()
                if i:
                    z += (
                        (1 - alpha[i]) * (1 - bar[i - 1]) / (1 - bar[i])
                    ).sqrt() * torch.randn_like(z)
            samples = (
                (mean + std * z)
                .clamp(min=0)
                .reshape(32, len(query), outputs)
                .cpu()
                .numpy()
            )
            return samples.mean(0), samples
        return (mean + std * head(context)).clamp(min=0).cpu().numpy(), None


def signature(s):
    # Preserve recovery records written before driver controls existed.
    defaults = {"gap": 2.5, "headway": 1, "concentration": 1.5, "departure_percent": 75}
    defaults.update(
        training_sizes=None,
        input_intervals=None,
        departure_alpha=1,
        departure_beta=1,
        segment_length=98,
        free_headway=1.13,
    )
    skip = {key for key, value in defaults.items() if getattr(s, key) == value}
    return hashlib.sha256(s.model_dump_json(exclude=skip).encode()).hexdigest()


def study(
    s,
    progress=lambda *args: None,
    cache=None,
    on_epoch=lambda record: None,
    fit=None,
    recover=False,
):
    if recover and (fit is not None or cache is None):
        raise ValueError("Recovery requires local CPU storage.")
    if fit is not None and s.neural and s.training_config != Training():
        raise ValueError("Custom training settings require CPU mode.")
    local_options = (
        dict(config=s.training_config, recover=recover) if fit is None else {}
    )
    fit = fit or neural_fit
    history = []
    paths = list(s.network.paths())
    active = (
        list(range(len(s.network.roads)))
        if s.reroute
        else sorted({i for path in paths for i in path})
    )
    if len(active) > 512:
        raise ValueError(
            "Study exceeds 512 observed links. Select closer zones or use fixed routing."
        )
    if (s.size + s.test) * (s.horizon // s.clock) * len(active) > 16000000:
        raise ValueError(
            "Study exceeds 16 million cached link counts. Reduce duration, sample size or observed links, or use a multiple of 5 seconds."
        )
    base = s.model_copy(update={"cadence": s.clock})
    n = s.size + s.test
    x, y = [], []
    seeds = (
        np.random.SeedSequence([s.seed, 917]).generate_state(n).astype("int64")
        % 2147483647
    )
    if len(set(seeds)) != n:
        raise ValueError("Scenario seed collision. Select another study seed.")
    if cache is not None:
        cache.mkdir(exist_ok=True, parents=True)
        config = cache / "settings.json"
        if config.exists() and Study.model_validate_json(config.read_text()) != s:
            raise ValueError("Study cache settings changed. Use a fresh dataset.")
        if not config.exists():
            tmp = config.with_suffix(".tmp")
            tmp.write_text(s.model_dump_json())
            tmp.replace(config)
        if recover:
            marker = cache / "resume.json"
            if marker.exists():
                if json.loads(marker.read_text())["signature"] != signature(s):
                    raise ValueError(
                        "Saved study settings do not match the checkpoint."
                    )
            else:
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(signature=signature(s))))
                tmp.replace(marker)
    with TemporaryDirectory() as directory:
        for i, seed in enumerate(seeds):
            progress(i / n * 0.45, f"Scenario {i + 1} / {n}")
            label = demand(s, int(seed))
            file = cache / f"{i:04d}.npz" if cache else None
            if file and file.exists():
                with np.load(file, allow_pickle=False) as archive:
                    if (
                        archive["seed"] != seed
                        or not np.array_equal(archive["demand"], label)
                        or not np.array_equal(archive["edges"], active)
                    ):
                        raise ValueError("Dataset cache mismatch.")
                    frame = archive["snapshots"]
            else:
                frame = simulate(base, paths, label, int(seed), Path(directory))[
                    :, active
                ]
                if file:
                    tmp = file.with_suffix(".tmp")
                    with tmp.open("wb") as out:
                        np.savez_compressed(
                            out, snapshots=frame, demand=label, seed=seed, edges=active
                        )
                    tmp.replace(file)
            x.append(frame)
            y.append(label)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    # Fixed test prefix, disjoint nested training subsets.
    rows = []
    cells = [(step, size) for step in s.intervals for size in s.sizes]
    for i, (step, size) in enumerate(cells):
        progress(0.45 + 0.25 * i / len(cells), f"Fitting {size} runs · {step}s")
        obs = x[: s.test + size, step // s.clock - 1 :: step // s.clock]
        train = obs[s.test :]
        truth = y[s.test : s.test + size]
        mu = train.mean(0)
        scale = max(1.0, train.std())
        norm = (obs - mu) / scale
        if cache and s.neural:
            np.savez(cache / f"norm-{step}-{size}.npz", mu=mu, scale=scale)
        flat = norm.reshape(len(obs), -1)
        z = flat[s.test :]
        center = truth.mean(0)
        weights = np.linalg.solve(z @ z.T + np.eye(size) * 5, truth - center)
        preds = {
            "Mean": (np.tile(center, (s.test, 1)), None),
            "Ridge": ((center + flat[: s.test] @ z.T @ weights).clip(0), None),
        }
        f = features(s.network, active, obs, step)
        preds["Route NNLS"] = (f[: s.test, :, 2], None)
        preds["Route ridge"] = (calibrate(f[s.test :], truth, f[: s.test]), None)
        preds["Pooled ridge"] = (pooled(train, truth, obs[: s.test]), None)
        if s.neural:
            for name in ("ST-GNN", "Diffusion"):

                def log(epoch, epochs, loss):
                    record = dict(
                        model=name,
                        step=step,
                        size=size,
                        epoch=epoch,
                        epochs=epochs,
                        loss=loss,
                        batch=min(size, s.training_config.batch),
                        rate=s.training_config.rate,
                        compute="cpu" if fit is neural_fit else "remote",
                    )
                    history.append(record)
                    on_epoch(record)
                    frac = (epoch / epochs + int(name == "Diffusion")) / 2
                    progress(
                        0.45 + 0.25 * (i + frac) / len(cells),
                        f"{name} · n={size} · {step}s · epoch {epoch}/{epochs} · loss {loss:.5f}",
                    )

                preds[name] = fit(
                    norm[s.test :],
                    truth,
                    norm[: s.test],
                    adjacency(s.network, active),
                    s.seed,
                    name == "Diffusion",
                    log,
                    **local_options,
                    checkpoint=cache / f"{name}-{step}-{size}.pt" if cache else None,
                )
        for model, (values, samples) in preds.items():
            err = values - y[: s.test]
            rows.append(
                dict(
                    model=model,
                    size=size,
                    step=step,
                    mae=float(abs(err).mean()),
                    rmse=float(np.sqrt((err**2).mean())),
                    estimates=values.round(3).tolist(),
                    draws=None if samples is None else samples[:8].round(2).tolist(),
                )
            )
    result = dict(
        checkpoints=bool(cache and s.neural),
        training=history,
        rows=rows,
        truth=y[: s.test].tolist(),
        seeds=seeds.tolist(),
        settings=s.model_dump(),
        edges=active,
    )
    return evaluate(
        result,
        s,
        x[: s.test, 5 // s.clock - 1 :: 5 // s.clock],
        lambda f, msg: progress(0.70 + 0.29 * f, msg),
    )
