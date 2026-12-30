"""Add forward scores to a previously saved study without fitting again."""

import argparse
import json
from pathlib import Path
from odlab.study import Study
from odlab.replay import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output file.")
    data = json.loads(args.study.read_text())
    evaluate(
        data, Study(**data["settings"]), progress=lambda _, msg: print(msg, flush=True)
    )
    with args.output.open("x") as dest:
        json.dump(data, dest, allow_nan=False)


if __name__ == "__main__":
    main()
