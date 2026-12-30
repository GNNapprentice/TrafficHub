"""Export measured benchmark rows for the web app and summarize MAE."""

import csv
import json
from pathlib import Path
from statistics import mean

rows = []
for engine in ("Micro", "Meso"):
    with open(f"results/{engine}-256-64-scores.csv") as file:
        records = list(csv.DictReader(file))
    assert len(records) == 72
    for row in records:
        assert row["engine"] == engine
        rows.append(
            {
                k: (
                    v
                    if k in ("model", "engine")
                    else float(v)
                    if k.endswith(("mae", "rmse"))
                    else int(v)
                )
                for k, v in row.items()
                if k != "id"
            }
        )
    for n in [128, 256]:
        for step in (5, 15, 60):
            line = []
            for model in ["Mean", "Ridge", "ST-GNN", "Diffusion"]:
                selected = [
                    v
                    for v in rows
                    if (v["engine"], v["model"], v["size"], v["step"])
                    == (engine, model, n, step)
                ]
                assert sorted(v["seed"] for v in selected) == [42, 73, 107]
                line.append(f"{mean(v['mae'] for v in selected):.2f}")
            print(engine, n, step, *line)
Path("web/src/benchmark.json").write_text(json.dumps(rows, allow_nan=False))
