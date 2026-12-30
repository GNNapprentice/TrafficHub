"""Forward validation on a common 5 s clock, independent of inference cadence."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .joint import TIME_PRICE, joint, road_costs
from .network import MAX_ZONES
from .simulation import simulate
from .spatial import RoadTransport


def integer_od(values):
    """Largest remainders preserve the rounded predicted total without using truth."""
    y = np.asarray(values, dtype=float)
    if (
        y.shape not in {(n * (n - 1),) for n in range(2, MAX_ZONES + 1)}
        or not np.isfinite(y).all()
        or (y < 0).any()
    ):
        raise ValueError("Invalid predicted trip counts")
    floor = np.floor(y).astype(int)
    remaining = int(np.rint(y.sum())) - int(floor.sum())
    floor[np.argsort(-(y - floor), kind="stable")[:remaining]] += 1
    return floor


def transport(observed, replayed, step=5):
    """W1 on time (normalized occupancy mass) and on counts (uniform snapshots)."""
    a, b = (np.asarray(v, dtype=np.float64) for v in (observed, replayed))
    if (
        a.ndim != 1
        or a.size == 0
        or b.shape != a.shape
        or not np.isfinite(step)
        or step <= 0
        or any(not np.isfinite(v).all() or (v < 0).any() for v in (a, b))
    ):
        raise ValueError(
            "Expected aligned nonnegative volume series and a positive step."
        )
    x, y = a.sum(), b.sum()
    seconds = None
    if x and y:
        gap = np.cumsum(a)[:-1] * y - np.cumsum(b)[:-1] * x
        seconds = float(step * np.abs(gap).sum() / (x * y))
    return {
        "timing_w1_s": seconds,
        "count_w1": float(np.abs(np.sort(a) - np.sort(b)).mean()),
    }


def compare(observed, simulated):
    # Sum absolute differences before averaging so spatial errors cannot cancel.
    diff = np.asarray(simulated, dtype=float) - observed
    absolute = np.abs(diff)
    return dict(
        **transport(
            np.asarray(observed).sum(axis=1), np.asarray(simulated).sum(axis=1)
        ),
        mae=float(absolute.mean()),
        rmse=float(np.sqrt(np.mean(diff**2))),
        linkError=absolute.sum(axis=0).astype(int).tolist(),
        timeline=absolute.sum(axis=1).astype(int).tolist(),
        volume=simulated.sum(axis=1).astype(int).tolist(),
    )


def evaluate(result, scenario, originals=None, progress=lambda *args: None):
    base = scenario.model_copy(update={"cadence": 5})
    paths = list(base.network.paths())
    edges = result["edges"]
    rows = result["rows"]
    count = len(result["truth"])

    costs = road_costs(RoadTransport(base.network, edges))

    def case(i):
        local = RoadTransport(base.network, edges)
        seed = int(result["seeds"][i])
        fresh = (
            int(np.random.SeedSequence([base.seed, 801, i]).generate_state(1)[0])
            % 2147483647
        )
        if fresh == seed:
            fresh = (fresh + 1) % 2147483647
        with TemporaryDirectory() as d:

            def render(y, rng):
                return simulate(base, paths, np.array(y, dtype=int), rng, Path(d))[
                    :, edges
                ]

            truth = result["truth"][i]
            obs = render(truth, seed) if originals is None else originals[i]
            totals = obs.sum(axis=0).astype(int).tolist()
            cache = {}

            def score(od):
                key = tuple(od)
                if key not in cache:
                    sim = render(od, fresh)
                    links = sim.sum(axis=0).astype(int).tolist()
                    cache[key] = dict(
                        **compare(obs, sim),
                        joint_w1_m=joint(obs, sim, costs),
                        spatial_w1_m=local.distance(totals, links),
                        occupancy=links,
                    )
                return cache[key]

            control = score(truth)
            info = {
                "seed": fresh,
                "occupancy": totals,
                "observed": obs.sum(axis=1).astype(int).tolist(),
                "control": control,
            }
            predictions = []
            for row in rows:
                od = integer_od(row["estimates"][i])
                predictions.append(dict(od=od.tolist(), **score(od)))
            return info, predictions

    cases = []
    scores = [[] for _ in rows]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, count, 4):
            progress(start / count, f"Replaying traffic · case {start + 1} / {count}")
            for info, values in pool.map(case, range(start, min(count, start + 4))):
                cases.append(info)
                for bucket, v in zip(scores, values):
                    bucket.append(v)

    def aggregate(values):
        scores = [v["joint_w1_m"] for v in values if v["joint_w1_m"] is not None]
        spatial = [v["spatial_w1_m"] for v in values if v["spatial_w1_m"] is not None]
        valid = [v["timing_w1_s"] for v in values if v["timing_w1_s"] is not None]
        return {
            "joint_w1_m": float(np.mean(scores)) if scores else None,
            "joint_cases": len(scores),
            "spatial_w1_m": float(np.mean(spatial)) if spatial else None,
            "spatial_cases": len(spatial),
            "timing_w1_s": float(np.mean(valid)) if valid else None,
            "timing_cases": len(valid),
            "count_w1": float(np.mean([v["count_w1"] for v in values])),
            "mae": float(np.mean([v["mae"] for v in values])),
            "rmse": float(np.sqrt(np.mean([v["rmse"] ** 2 for v in values]))),
        }

    result["replay"] = {
        "step": 5,
        "time_price": TIME_PRICE,
        "cases": cases,
        "links": len(edges),
        "control": aggregate([v["control"] for v in cases]),
    }
    for row, values in zip(rows, scores):
        row["replay"] = dict(cases=values, **aggregate(values))
    return result
