"""Matched network transfer experiment using existing case caches."""

import json
from pathlib import Path
import numpy as np
from odlab.study import Study
from odlab.routes import features, calibrate, pooled
from odlab.replay import evaluate
from odlab.simulation import demand, simulate
from tempfile import TemporaryDirectory


def dataset(name, folder):
    r = json.loads(Path(name).read_text())
    s = Study(**{**r["settings"], "test": 16, "size": 64})
    paths = list(s.network.paths())
    frames = []
    with TemporaryDirectory() as tmp:
        for i, seed in enumerate(r["seeds"][:80]):
            file = folder / f"{i:04d}.npz"
            if file.exists():
                with np.load(file) as a:
                    assert a["seed"] == seed and a["edges"].tolist() == r["edges"]
                    frames.append(a["snapshots"])
            else:
                frames.append(
                    simulate(
                        s.model_copy(update={"cadence": 5}),
                        paths,
                        demand(s, seed),
                        seed,
                        Path(tmp),
                    )[:, r["edges"]]
                )
    y = np.stack([demand(s, v) for v in r["seeds"][:80]])
    return s, np.stack(frames).astype(float), y, r["edges"], r["seeds"][:80]


def report(datasets):
    rows = []
    for target, (s, x, y, edges, seeds) in datasets.items():
        other = next(k for k in datasets if k != target)
        ss, xx, yy, ee, source_seeds = datasets[other]
        assert set(source_seeds[16:]).isdisjoint(seeds[:16])
        result = dict(rows=[], seeds=seeds, edges=edges, truth=y[:16].tolist())
        for step in (5, 15, 60):
            stride = step // 5
            observations = x[:, stride - 1 :: stride]
            ft = features(s.network, edges, observations, step)
            fs = features(ss.network, ee, xx[16:, stride - 1 :: stride], step)
            for label, p in [
                ("Source mean", np.tile(yy[16:].mean(0), (16, 1))),
                ("Route NNLS", ft[:16, :, 2]),
                ("Transferred", calibrate(fs, yy[16:], ft[:16])),
                ("Target fit", calibrate(ft[16:], y[16:], ft[:16])),
                ("Pooled ridge", pooled(observations[16:], y[16:], observations[:16])),
            ]:
                result["rows"].append(
                    dict(
                        model=label,
                        step=step,
                        mae=float(abs(y[:16] - p).mean()),
                        estimates=p.round(3).tolist(),
                    )
                )
        evaluate(result, s, x[:16])
        for r in result["rows"]:
            row = dict(
                source=other,
                target=target,
                model=r["model"],
                step=r["step"],
                od=r["mae"],
                traffic=r["replay"]["mae"],
                control=result["replay"]["control"]["mae"],
            )
            print(row, flush=True)
            rows.append(row)
    return rows


if __name__ == "__main__":
    from odlab.network import example

    s = Study(network=example(), engine="Micro", size=256, test=64, neural=True)
    import uuid

    uid = uuid.uuid5(uuid.NAMESPACE_URL, "od-lab-v1:" + s.model_dump_json()).hex
    if not Path(".runs", uid + ".json").exists():
        raise SystemExit(
            "First run python batch.py --engine Micro --size 256 --test 64 --seeds 42"
        )
    datasets = {
        "Arbon": dataset("results/arbon.json", Path(".runs/arbon")),
        "Westbank": dataset(Path(".runs", uid + ".json"), Path(".runs/datasets", uid)),
    }
    Path("web/src/transfer.json").write_text(
        json.dumps(report(datasets), allow_nan=False)
    )
