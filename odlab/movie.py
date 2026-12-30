"""SUMO lane shapes and sampled vehicle poses in the same converted coordinates."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import numpy as np
from .simulation import Scenario, convert, execute, schedule, write_project


def movie(s, y, seed, step=1, expected=None):
    if s.engine == "Free flow":
        raise ValueError("Vehicle positions require SUMO.")
    with TemporaryDirectory() as d:
        root = Path(d)
        y = np.asarray(y, dtype=int)
        write_project(root, s, list(s.network.paths()), schedule(s, y, seed), seed, y)
        convert(root)
        net = ET.parse(root / "city.net.xml")
        execute(
            root,
            "sumo",
            "-c",
            "city.sumocfg",
            "--fcd-output",
            "poses.xml",
            "--device.fcd.period",
            str(step),
            "--no-step-log",
        )
        frames = []
        for _, node in ET.iterparse(root / "poses.xml"):
            if node.tag != "timestep":
                continue
            t = int(float(node.get("time")))
            if not t or t > s.horizon:
                continue
            frame = []
            for v in node.findall("vehicle"):
                edge = v.get("edge") or v.get("lane").rsplit("_", 1)[0]
                if edge.startswith(":"):
                    continue
                frame.extend(
                    [
                        int(v.get("id")[1:]),
                        round(float(v.get("x")), 1),
                        round(float(v.get("y")), 1),
                        round(float(v.get("angle"))),
                        round(float(v.get("speed")) * 3.6),
                    ]
                )
            if (
                expected is not None
                and t % 5 == 0
                and len(frame) != 5 * expected[t // 5 - 1]
            ):
                raise ValueError("Playback differs from the scored case.")
            frames.append(frame)
            node.clear()
        if len(frames) != s.horizon // step:
            raise ValueError("Missing vehicle frames")
        return dict(
            step=step,
            frames=frames,
            lanes=[
                l.get("shape")
                for l in net.findall("edge/lane")
                if not l.get("id").startswith(":")
            ],
            junctions=[
                j.get("shape") for j in net.findall("junction") if j.get("shape")
            ],
            bounds=list(
                map(float, net.find("location").get("convBoundary").split(","))
            ),
        )


def case_movie(result, index, row):
    from .study import Study

    s = Study(**result["settings"])
    if index < 0 or index >= s.test or row < -1 or row >= len(result["rows"]):
        raise ValueError("Unknown case")
    trial = result["replay"]["cases"][index]
    if row == -1:
        return movie(
            s, result["truth"][index], result["seeds"][index], 5, trial["observed"]
        )
    item = result["rows"][row]["replay"]["cases"][index]
    return movie(s, item["od"], trial["seed"], 5, item["volume"])
