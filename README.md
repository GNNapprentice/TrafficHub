# TrafficHub

Which trips could have produced a sequence of traffic snapshots? TrafficHub takes a road graph, assigns two to eight junctions as origins and destinations, simulates trips and estimates a square demand matrix from vehicle counts on directed links.

## Open the app

The local workspace uses Python 3.11, FastAPI, NetworkX, NumPy, PyTorch, Eclipse SUMO, React, TypeScript, MapLibre and Vite. On a Mac with uv and npm available, double-click **TrafficHub.command**. For a manual setup from the repository root use the commands below.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(cd web && npm ci && node --test impact.test.mjs && npm run build)
python -m odlab.launch
```

Keep the terminal open. The app binds to loopback and stores results under `.runs/`. A dedicated worker handles one training study at a time. This local service has no account system. Keep it off the public internet.

1. **Network** starts with Arbon, Switzerland. Drag to pan and zoom to inspect links. Select a zone letter in the inspector and click a node to relocate a connector. For a new area, center the map using latitude and longitude and crop a small neighborhood. Live crops contact OpenStreetMap and Overpass. The presets work offline.
2. **Simulation** lets you run Micro or Meso, inspect a timeline and export a SUMO project ZIP. Free flow is a separate constant-speed approximation. ZIP exports of that mode use microscopic SUMO.
3. **Experiments** trains on two nested sample sizes. Each model sees identical test cases at each cadence. The reference charts below the selected study use the synthetic Westbank grid.
4. **Inference** compares requested counts, estimated counts and signed residuals for held-out cases. For diffusion, inspect eight individual draws or the mean of 32. Download the study JSON to audit scores and seeds.

## Workspace and model lifecycle

- In **Network**, name your work and select **Save draft revision** each time you want a snapshot. Expand **Library** to open a previous draft or completed study. A draft stores the network and study controls. Counterfactual edits have their own JSON download. Names are labels and can repeat. All saved data stays on the worker in `.runs/`. Back up that entire directory to retain training data and weights.
- In **Road inspector**, select a directed link from the map or list. Set speed, one to six lanes and a signal at its downstream junction. SUMO generates the signal program. New zone connectors can be moved by clicking a junction. Fixed-route training accepts 140 active links.
- In **Simulation**, Micro and Meso support a seeded truck probability and periodic SUMO rerouting. A truck is 10 m long and capped at 25 m/s. Adaptive studies use up to 200 directed links and monitor every link since trips may leave nominal paths. Static route features remain an approximation. Use fixed routes for temporary incident diversions.
- In **Inference**, choose a new ST-GNN or diffusion fit and expand **New simulation**. Select an unseen seed. The worker reloads the exact fit for that model, dataset size and cadence, draws a scenario at the configured demand, reconstructs the OD matrix and scores a fresh traffic replay. Old studies remain readable without weights.
- **Transfer** fits route ridge from two saved datasets with matching engine, duration, demand center, vehicle mix and routing. It uses the smaller training size and compares against up to eight held-out target cases at 5 s cadence. No target labels enter the source fit. Differences in network size or zone count change the OD distribution. The learned neural encoders are specific to their source network.
- The [small SUMO transfer check](results/transfer-smoke.json) used independent training and test cases. Its four test cases validate the comparison path only.

## What is measured

Each label is a vector of N × (N − 1) requested trip counts, row-major with the diagonal omitted. Total trips range from half to 1.5 times the chosen center. OD proportions follow a symmetric Dirichlet distribution with concentration 1.5 per pair. Departures are shuffled within the first three quarters of the simulation. Routing uses one fastest nominal path per pair.

A snapshot counts vehicles present on each link at a particular time. Internal SUMO junction edges are excluded. The learner observes the union of nominal route links for fixed routes, or every link for adaptive routes. The first observation is at 5 seconds. Coarser observations subsample that same simulation. Cases at the start of the seeded dataset are held out before fitting, normalization or training. Mean and ridge provide baselines. The graph model combines incoming-neighbor messages with a temporal convolution. Conditional diffusion uses a graph encoder and denoises standardized OD vectors.

The models learn network-specific estimates. Distinct OD matrices can yield similar observations. The samples have no calibration guarantee. New neural studies save weights and input normalization locally for fresh simulation on the same network. External sensor uploads remain unsupported.

## Reproduce

```sh
source .venv/bin/activate
python -m pytest -q
./"Run comparison.command"
python benchmark.py
(cd web && npm run build)
python viewer.py
python viewer.py results/arbon-refit.json
(cd web && node render-test.cjs)
```

The comparison script caches each scenario under `.runs/datasets/`. Use a clean workspace when changing simulator versions or the data-generating process. The browser build reads measured scores from `web/src/benchmark.json`. The recorded Arbon study and separate playback are included in `results/`. Refit with the Arbon preset, Micro, seed 42, 180 center demand, 600 seconds, 15-second sampling and 64 training cases. The viewer writes standalone HTML files to `demo/`.

The Vercel configuration builds a read-only Arbon viewer with the reference benchmark. Live simulations and training require the local app. Production compute, larger studies and external inference are covered in the [engineering plan](docs/PLAN.md).

## Map provenance

Arbon uses a new extract from [OpenStreetMap](https://www.openstreetmap.org/#map=16/47.5140/9.4310). Map geometry and derived network data © OpenStreetMap contributors, available under the [Open Database License](https://www.openstreetmap.org/copyright). The included geometry is in local metres relative to the southwest corner. The routing graph retains a strongly connected subset with simplified one-lane roads, approximate speeds and no explicit signal timing or turn restrictions. Some nodes are shape points. The study accepts up to 140 active links. The map has real geometry and simulated traffic. See [historical benchmark notes](docs/ARBON.md) for the separate thesis network.

[Read the measured pilot results](docs/RESULTS.md)

## Forward validation

**Traffic replay** is the default in Experiments. **OD recovery** retains the original MAE and RMSE in trips per ordered origin–destination pair. These are separate estimands.

For each held-out case, run the study engine again with a model's estimated OD. Keep the route set, horizon, departure policy and traffic settings fixed. Convert the nonnegative estimate to whole trips using largest remainders, preserving its rounded total. For diffusion use the 32-draw mean. Individual draws are available for OD inspection only.

Compare the original link vehicle counts with the rerun at every five seconds, including times between sparse input snapshots. Score the union of directed links on the twelve fixed routes, including zeros. For E links and T times, compute

```text
MAE  = sum over e,t of |replayed[e,t] − original[e,t]| / (E × T)
RMSE = sqrt(sum over e,t of (replayed[e,t] − original[e,t])² / (E × T))
```

Study MAE pools held-out cases. Study RMSE takes the square root after pooling squared errors. Benchmark charts average each metric over three studies. Each case has one fresh seed common to every estimate and a true-demand rerun. Matching seeds does not guarantee identical trip departures when total demand changes. The control quantifies run-to-run variation and is not a lower bound. A smaller error than the control can occur by chance or because a prediction smooths fluctuations. Absolute vehicle counts can also favor underprediction on sparse links.

Inspect **Inference** for a time series of per-link absolute error, total vehicles and the largest link errors. Hover over the chart or scrub the slider. Counts describe occupancy at a time instant. No score here measures throughput, journey time, speed or individual trajectory agreement.

Use `python replay.py saved-study.json scored-study.json` to score an earlier study with its recorded settings and original seeds. Reproduction assumes the same simulator version and network conversion. New studies use the original held-out arrays directly. The JSON records replay seeds, integer trip counts and error traces. CSV columns `replay_mae` and `replay_rmse` report forward errors. Columns `control_mae` and `control_rmse` report true-demand reruns. Columns `mae` and `rmse` retain OD errors.

## New experiment workspace

See [deployment](docs/DEPLOY.md) and the [research review](docs/LITERATURE.md). The Arbon viewer now uses results/arbon-refit.json and recordings/Arbon.json. Generate it with `python viewer.py results/arbon-refit.json`. The original pilot and historical benchmark tables remain available. Use `python transfer.py` after the Micro benchmark to regenerate the two-network comparison.

The original neural fits used a fixed number of random minibatches. New runs visit every training case once per shuffled epoch, for 100 graph or 220 diffusion epochs. The log shows training loss, not validation performance. Training time and optimizer steps depend on sample size. CPU training uses two PyTorch intra-op threads. Replay can run up to four independent simulator processes.

The vehicle player uses SUMO FCD poses and converted lane shapes. Simulation uses one-second frames. The two inference views share a five-second clock and camera, excluding internal junction links to match scoring. Redraw chooses another held-out case. For diffusion select the 32-draw mean. Rebuilding recordings requires the exact matching scored study via `python record.py results/arbon-refit.json recordings/Arbon.json`. The standalone HTML embeds recordings. Vercel loads individual compressed traces on demand.

## Counterfactual Lab

Open **TrafficHub.command** and select **Counterfactual** in the live console. The standalone HTML recordings have no simulation worker. Set the network, zones, simulation engine, demand, horizon, cadence and seed before editing. Changing these settings clears the current comparison.

1. On Arbon, select **Build bridge** and try the 33 ↔ 168 preset at 50 km/h. Run the comparison with no other changes to estimate its effect for this seed.
2. Select **Keep & add another**, then **Incident** and the 33 ↔ 368 preset. Try a window from 150 to 300 seconds. Add 60 trips to stress the same window. All incident edits share the window. For attribution, repeat each intervention separately.
3. Inspect the trip summary and scrub the chart. Choose a directed road or select one of the largest shifts. Download the selected series as CSV or save the full experiment as JSON before leaving. The first snapshot is at one cadence interval. Absent links contribute zero vehicles.
4. Expand **Critical roads** for a screening of the 12 most traversed baseline links. Scores sum extra nominal route minutes over requested trips. Disconnected trips are counted separately. Selecting a road replaces the edit list with that isolated closure. The simulator requires mutually reachable zones.
5. **Test OD transfer** fits shared route ridge on 16 independent free-flow source simulations and compares off-diagonal OD MAE on the two runs. Features use static routes. A change in demand, engine or incident routing can affect the gap. Repeat across seeds before drawing conclusions.
6. **Braess’s paradox** is a separate analytical four-node network with a zero-cost shortcut and symmetric user equilibrium. Explore demand around 4,000 vehicles. SUMO experiments use fixed nominal fastest paths and do not solve for equilibrium.

Baseline and intervention share departure requests and seed. Added departures sample the baseline OD proportions. At their scheduled departure, trips in the incident window take nominal detours. Earlier traffic continues along its original route. A bridge is a straight link with one lane per selected direction and no junctions at crossings. Time loss includes insertion delay. Both time averages exclude trips unfinished at the horizon, so compare completion counts too. Free flow ignores congestion.
