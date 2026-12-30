"""Forward validation on a common 5 s clock, independent of inference cadence."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from .network import MAX_ZONES
from .simulation import simulate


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


def compare(observed, simulated):
    # Sum absolute differences before averaging so spatial errors cannot cancel.
    diff = np.asarray(simulated, dtype=float) - observed
    absolute = np.abs(diff)
    return dict(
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

    def case(i):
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
            cache = {}

            def score(od):
                key = tuple(od)
                if key not in cache:
                    cache[key] = compare(obs, render(od, fresh))
                return cache[key]

            control = score(truth)
            info = dict(
                seed=fresh,
                observed=obs.sum(axis=1).astype(int).tolist(),
                control=control,
            )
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
        return dict(
            mae=float(np.mean([v["mae"] for v in values])),
            rmse=float(np.sqrt(np.mean([v["rmse"] ** 2 for v in values]))),
        )

    result["replay"] = dict(
        step=5,
        cases=cases,
        links=len(edges),
        control=aggregate([v["control"] for v in cases]),
    )
    for row, values in zip(rows, scores):
        row["replay"] = dict(cases=values, **aggregate(values))
    return result
