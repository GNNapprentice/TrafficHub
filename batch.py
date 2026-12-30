"""Resumable local comparison. Run from the repository root."""

import argparse
import csv
import json
import uuid
from pathlib import Path

from odlab.network import example
from odlab.replay import evaluate
from odlab.simulation import available
from odlab.study import Study, study


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine", choices=["Free flow", "Micro", "Meso"], default="Free flow"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 107])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--test", type=int, default=32)
    args = parser.parse_args()
    if args.engine != "Free flow" and not available():
        parser.error("SUMO unavailable. Install Eclipse SUMO and netconvert.")
    folder = Path(".runs")
    folder.mkdir(exist_ok=True)
    rows = []
    for seed in args.seeds:
        s = Study(
            network=example(),
            engine=args.engine,
            size=args.size,
            test=args.test,
            neural=True,
            seed=seed,
        )
        key = uuid.uuid5(uuid.NAMESPACE_URL, "od-lab-v1:" + s.model_dump_json()).hex
        path = folder / (key + ".json")
        if not path.exists():
            print(f"Running {s.engine} seed {seed}", flush=True)
            results = study(s, cache=folder / "datasets" / key)
            path.with_suffix(".tmp").write_text(json.dumps(results, allow_nan=False))
            path.with_suffix(".tmp").replace(path)
        result = json.loads(path.read_text())
        if "replay" not in result:
            evaluate(result, s)
            path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
            path.with_suffix(".tmp").replace(path)
        for r in result["rows"]:
            rows.append(
                dict(
                    id=key,
                    seed=seed,
                    engine=s.engine,
                    replay_mae=r["replay"]["mae"],
                    replay_rmse=r["replay"]["rmse"],
                    control_mae=result["replay"]["control"]["mae"],
                    control_rmse=result["replay"]["control"]["rmse"],
                    active_links=result["replay"]["links"],
                    scoring_seconds=result["replay"]["step"],
                    **{k: r[k] for k in ["size", "step", "model", "mae", "rmse"]},
                )
            )
        with (
            folder / (s.engine.replace(" ", "-") + f"-{s.size}-{s.test}-scores.csv")
        ).open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print("Saved", key, flush=True)


if __name__ == "__main__":
    main()
