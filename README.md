# TrafficHub

**Estimate travel demand from traffic snapshots, then replay the estimate in SUMO.**

TrafficHub is a research workbench for origin–destination (OD) estimation. Choose a road network, simulate trips, and ask which demand matrices could explain the vehicles observed on each directed link. Compare models on unseen scenarios, inspect individual replays and test how a road closure or a new connection changes traffic.

[Quick start](#quick-start) · [Experiment design](#experiment-design) · [Results](docs/RESULTS.md) · [Deployment](docs/DEPLOY.md) · [Research notes](docs/LITERATURE.md)

## Why replay matters

Two estimates can rank differently depending on whether the goal is to recover trip counts or reproduce the traffic those trips generate. In the [recorded Arbon study](results/arbon.json), the graph model recovered demand more accurately. Ridge produced a closer match to observed traffic.

| Arbon · Micro · 15 s inputs | OD MAE, trips per pair ↓ | Replay MAE, vehicles per link per snapshot ↓ |
|---|---:|---:|
| Ridge | 8.58 | **0.2672** |
| ST-GNN | **7.82** | 0.2722 |
| True demand with new departures | — | 0.2659 |

These are historical results from 64 training and 16 held-out simulations on 110 observed links. Each case used one fresh replay seed. The small differences warrant replication across seeds and networks. [Full benchmark and refit results](docs/RESULTS.md)

## Quick start

Use Python 3.11, Node.js 24 and npm. The pinned Python dependencies include Eclipse SUMO and its network converter. From the repository root on macOS or Linux, run

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sumo --version
netconvert --version
(cd web && npm ci && npm run build)
python -m odlab.launch
```

The launcher opens a local browser tab and prints its address. Leave the terminal running. Press Ctrl+C to stop. On macOS with uv and npm installed, **TrafficHub.command** provides a shortcut.

### First experiment

1. In **Network**, open Arbon or Westbank. Choose the junctions that represent trip origins and destinations. Save a draft revision to keep the graph and settings.
2. In **Simulation**, try Free flow for a fast check or Micro for SUMO vehicle playback. Set demand to 180, duration to 600 seconds and interval to 15 seconds. Run the scenario and inspect the 40 observations. Export a SUMO project ZIP to inspect the converted network. Free flow exports use Micro.
3. In **Experiments**, start with 13 training and 3 held-out cases. Leave neural models off for a quick baseline. The console compares 6 and 13 training cases on the same three unseen scenarios. This small run checks the workflow. Use more cases and seeds for research.
4. In **Inference**, select a model and a case or draw one at random. Compare the OD matrices, scrub the observed and predicted SUMO replays together, and locate the largest link errors. Export the study JSON to retain predictions and seeds.
5. Reopen a study from **Library**. For a saved neural fit, choose **New simulation** and supply an unused seed to test its checkpoint. Back up the entire `.runs/` directory to retain datasets, weights, drafts and results.

## Network and parameter limits

A **junction** is a graph vertex. A **zone** is a selected junction where trips can begin or end. Arbon has 383 vertices and 755 directed roads. Choosing four zones gives 12 ordered OD pairs. Choosing ten gives 90, without changing the road geometry.

| Control | Accepted values |
|---|---|
| OpenStreetMap crop | Up to 0.06° per side, within ±85° latitude |
| Graph | 2–4,000 vertices, 2–10,000 directed roads |
| OD zones | 2–26 distinct, mutually reachable junctions |
| Road | 1–12 lanes, nominal speed 1–60 m/s, downstream signal toggle |
| Engine | Free flow, SUMO Micro or SUMO Meso |
| Duration and interval | 60–3,600 s duration, 1 s through the full duration per snapshot |
| Requested trips or training demand center | 1–2,000 |
| SUMO fleet and routing | 0–100% trucks, 0 for fixed routes or 1–3,600 s between rerouting checks |
| Scenario or study seed | 0–10,000,000 |
| Training and test cases | 4–512 training, 1–64 held out |

Time and count controls accept whole numbers. Sampling starts at one full interval and discards any partial interval at the end. A 67-second run sampled every 7 seconds produces nine snapshots through second 63.

Live crops require network access to map services and Overpass. The importer retains the largest strongly connected component of supported road segments inside the rectangle. Parallel directions between the same ordered endpoints collapse into one link. Self-loops and roads shorter than one metre are invalid. SUMO conversion can still reject an unusable junction or movement. Check the exported network before interpreting results.

**Capacity depends on the combination of settings.** A scenario permits four million road-by-time observations. Studies observe up to 512 directed links, using the union of nominal paths for fixed routing or every road for adaptive routing. The cache budget is 16 million counts across training and test cases, observed links and cached time steps. The cache interval is the greatest common divisor of the selected interval and five seconds. Reduce sample count, shorten the run, choose closer zones or use an interval divisible by five if a study exceeds the budget. These checks limit array sizes. Runtime, playback memory and SUMO conversion also depend on local hardware and traffic density.

## Experiment design

The label contains requested trips in origin-major order, omitting the diagonal. For each training scenario, TrafficHub samples a total around the chosen center (approximately ±50%), draws OD shares from a symmetric Dirichlet distribution with concentration 1.5 per pair and allocates integer trips. Departures occur in the first three quarters of the run. Congestion can prevent some trips from entering or finishing.

Inputs count vehicles present on each monitored road at a given instant. SUMO internal junction edges are excluded. A snapshot measures occupancy. Estimating throughput would require crossing counts. Shared routes and sparse observations can leave multiple OD matrices consistent with the data.

- **Paired comparisons** use the first cases as a fixed test set. Training uses nested subsets of size floor(N/2) and N. The selected interval, 5 s and 60 s are sampled from the same runs, with duplicate intervals removed.
- **Baselines** include mean demand, ridge on flattened snapshots, pooled ridge, route nonnegative least squares and calibrated route ridge. Route features approximate vehicle-seconds using nominal travel times.
- **Neural models** combine temporal convolutions with messages from incoming road segments. ST-GNN estimates counts directly. Conditional diffusion generates multiple estimates. Its point score uses the mean of 32 draws. Epoch logs expose training loss. The training schedule and model architecture are defined in [study.py](odlab/study.py).
- **Transfer** fits route ridge on a saved source dataset and compares it with an equally sized target fit on up to eight unseen target cases at 5 s. Match engine, duration, demand center, truck share and routing. The graphs and zone counts may differ. Neural weights remain network-specific. Changing zone count also changes the demand distribution.

## Forward validation

TrafficHub converts predictions to nonnegative integer trips using largest remainders, preserving the rounded predicted total. It reruns each estimate and the true demand with a common fresh seed. Each replay is compared with the original held-out traffic on a fixed five-second clock, including times between sparse model inputs.

```text
error[e,t] = replayed vehicles[e,t] − observed vehicles[e,t]
MAE        = mean(abs(error))
RMSE       = sqrt(mean(error²))
```

The averages include empty observations across cases, monitored links and evaluation times. The true-demand replay measures variability under new departures. A prediction can occasionally score better than this control. Compare models on matched networks and link sets because many empty links can dilute absolute errors.

## Counterfactual Lab

Start from a saved scenario. Remove directed roads, add a bridge between existing junctions, or apply a temporary incident under fixed routing. Combine edits or inject up to 300 additional trips in a time window. Keep zones reachable. Inspect per-road time series, completed trips and insertion delays. Travel times cover completed trips only, so compare completion counts alongside averages.

For a reproducible Arbon example, add the 33 ↔ 168 connection at 50 km/h. Compare the baseline and intervention, then repeat across seeds. Export the selected series as CSV or the full comparison as JSON. Critical-road screening ranks nominal detour costs. The separate Braess example illustrates equilibrium effects analytically.

## Architecture and deployment

| Component | Responsibility |
|---|---|
| [React, TypeScript and MapLibre](web/src) | Map selection, network editing, playback and analysis |
| [FastAPI and Python](odlab) | Validation, routing, SUMO execution, training, checkpoints and replay |
| [Vercel build](vercel.json) | Recorded public viewer with optional owner access |
| [Supabase](supabase/migrations) and [worker](odlab/worker.py) | Owner authentication, request queue and persistent compute |
| [Optional Modal backend](cloud_gpu.py) | Explicitly enabled remote neural fits |
| [Grafana dashboard](docs/grafana.json) | Worker activity when telemetry is configured |

The local service binds to loopback and has no login. Keep it private. The public viewer runs without a worker. Live hosted jobs require a configured owner account and a running Python worker with persistent storage. CPU is the default. GPU execution requires separate operator configuration. The hosted design supports one owner. Multi-user isolation, quotas and billing remain open work. Follow the [deployment guide](docs/DEPLOY.md) for setup and environment variables.

## Verification and reproduction

With the local environment active, run

```sh
python -m pytest -q
(cd web && node --test impact.test.mjs && npm run build)
python viewer.py
(cd web && node render-test.cjs)
```

To rescore an exported study, run `python replay.py saved-study.json scored-study.json`. Keep simulator versions and network conversion consistent. Use a fresh cache when changing either. See the [benchmark results](docs/RESULTS.md), [reference recordings](recordings) and [engineering plan](docs/PLAN.md).

## Map provenance

Arbon uses [OpenStreetMap geometry](https://www.openstreetmap.org/#map=16/47.5140/9.4310) with simulated demand. Speeds, signals and turn restrictions are simplified. Westbank is synthetic. The [historical thesis network](docs/ARBON.md) is a separate dataset.

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database License.
