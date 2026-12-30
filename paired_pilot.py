"""Arbon paired replay experiment. No hosted job or GPU submission."""

import json
from pathlib import Path

from odlab.network import Network
from odlab.study import Study, study


def summarize(result):
    from odlab.replay import transport

    obs = [v["observed"] for v in result["replay"]["cases"]]

    def metrics(cases):
        volumes = [v["volume"] for v in cases]
        distances = [transport(x, y) for x, y in zip(obs, volumes, strict=True)]
        return {
            "volumes": volumes,
            "joint": [v["joint_w1_m"] for v in cases],
            "spatial": [v["spatial_w1_m"] for v in cases],
            "occupancy": [v["occupancy"] for v in cases],
            "timing": [d["timing_w1_s"] for d in distances],
            "counts": [d["count_w1"] for d in distances],
        }

    summary = {
        "settings": {k: v for k, v in result["settings"].items() if k != "network"},
        "network": result["settings"]["network"]["source"],
        "seeds": result["seeds"],
        "observed": obs,
        "layout": {k: result["settings"]["network"][k] for k in ("points", "roads")},
        "edges": result["edges"],
        "occupancy": [v["occupancy"] for v in result["replay"]["cases"]],
        "timePrice": result["replay"]["time_price"],
        "step": result["replay"]["step"],
        "reference": metrics([v["control"] for v in result["replay"]["cases"]]),
        "control": [v["control"]["mae"] for v in result["replay"]["cases"]],
        "rows": [
            {
                "model": r["model"],
                "size": r["size"],
                "step": r["step"],
                "od": r["mae"],
                "cases": [v["mae"] for v in r["replay"]["cases"]],
                **metrics(r["replay"]["cases"]),
            }
            for r in result["rows"]
        ],
    }
    Path("results/paired-arbon.json").write_text(
        json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    network = Network.model_validate(
        json.loads(Path("web/src/arbon.json").read_text())["network"]
    )
    design = Study(
        network=network,
        engine="Micro",
        size=32,
        test=12,
        horizon=180,
        demand=60,
        seed=857,
        cadence=13,
        training_sizes=[8, 16, 32],
        input_intervals=[5, 13, 30],
        neural=True,
        departure_alpha=2,
        departure_beta=4,
        project="Arbon · morning peak",
    )
    folder = Path(".runs/paired-arbon")

    def progress(f, msg):
        if not "epoch" in msg:
            print(msg, flush=True)

    result = study(design, progress, cache=folder, recover=True)
    result["compute"] = "cpu"
    (folder / "report.json").write_text(json.dumps(result, allow_nan=False))
    summarize(result)
