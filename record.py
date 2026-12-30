"""Bundle independently compressed traces for offline playback."""

import base64, gzip, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from odlab.movie import case_movie, movie
from odlab.study import Study
from odlab.simulation import demand


def encode(value):
    return base64.b64encode(
        gzip.compress(
            json.dumps(value, separators=(",", ":")).encode(), compresslevel=4, mtime=0
        )
    ).decode()


def record(path, destination):
    r = json.loads(Path(path).read_text())
    s = Study(**r["settings"])
    scene = movie(s, demand(s, s.seed, s.demand), s.seed)
    bundle = {"scene": encode(scene)}

    def case(i):
        out = {}
        for j in range(-1, len(r["rows"])):
            m = case_movie(r, i, j)
            out[f"{i}/{j}"] = encode(m["frames"])
        print(path, i, flush=True)
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        for out in pool.map(case, range(s.test)):
            bundle.update(out)
    Path(destination).write_text(json.dumps(bundle))


if __name__ == "__main__":
    record(*sys.argv[1:])
