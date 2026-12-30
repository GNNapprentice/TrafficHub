"""Bundle a measured pilot and a playback example in one offline file."""

import json
import re
from pathlib import Path
import sys

from odlab.api import Scenario, example, run
from odlab.study import Study, study

dist = Path("web/dist")
config = Study(network=example(), size=128, test=32, neural=True)
pilot = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("pilot.json")
if not pilot.exists():
    pilot.write_text(json.dumps(study(config), allow_nan=False))
data = json.loads(pilot.read_text())
config = Study(**data["settings"])
assert (
    config.network.source in ("Arbon", "Westbank · synthetic")
    and config.seed == 42
    and config.cadence == 15
    and config.horizon == 600
)
sim = run(Scenario(network=config.network, engine=config.engine))
html = (dist / "index.html").read_text()


def inline(m):
    file = dist / m.group(1)
    content = file.read_text()
    if file.suffix == ".css":
        return "<style>" + content + "</style>"
    return (
        '<script type="module">'
        + content.replace("</script", r"<\/script")
        + "</script>"
    )


html = re.sub(
    r'<(?:script type="module" crossorigin src|link rel="stylesheet" crossorigin href)="/([^"]+)"[^>]*>(?:</script>)?',
    inline,
    html,
)
name = "Arbon" if config.network.source == "Arbon" else config.engine
recording = Path("recordings", name + ".json")
movies = (
    json.loads(recording.read_text())
    if recording.exists()
    and pilot.stem
    in ("arbon-refit", "b3a59ccb7fc358fe918c6d6ee7994286", "9b86398fbae558ca8786233c1c6120f4")
    else None
)
payload = json.dumps(dict(result=data, frames=sim["frames"], movies=movies)).replace(
    "<", r"\u003c"
)
html = html.replace("<head>", "<head><script>window.pilot=" + payload + "</script>", 1)
out = Path("demo")
out.mkdir(exist_ok=True)
(
    out
    / (
        "Arbon.html"
        if config.network.source == "Arbon"
        else "index.html"
        if config.engine == "Free flow"
        else config.engine + ".html"
    )
).write_text(html)
