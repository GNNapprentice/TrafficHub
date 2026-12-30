# TrafficHub

**Can you recover the trips that produced a traffic pattern?**

TrafficHub is a research workbench for estimating origin–destination (OD) demand from traffic snapshots. Select a road network, generate trips in SUMO, fit seven estimators and replay their predictions. Compare the requested trips with the estimates and see whether the resulting vehicles appear on the right roads at the right times.

[Open the console](https://traffichub-two.vercel.app/) · [User guide](docs/GUIDE.md) · [Experiments and results](docs/RESULTS.md) · [Deployment](docs/DEPLOY.md) · [Research notes](docs/LITERATURE.md)

## Explore the recorded study

Open **Experiments → Recorded experiment → Arbon morning peak**. Select **Wasserstein · road × time**, choose a candidate and reference, and inspect a held-out case. Change the training size or observation interval in the grid to compare the same models under a different sampling design.

The public viewer includes recorded simulations. Run the local workbench for new networks, training and persistent projects. A hosted installation can also connect a single authorized owner to a private worker.

## Why measure space and time together?

Imagine two roads 80 metres apart. Traffic appears on A at 0 seconds and B at 10 seconds. The replay reverses the order. The two roads get the same total occupancy and the two timestamps have the same count. Both marginal Wasserstein distances are zero.

A single transport plan must match each observation to a specific road **and** time. With a time penalty of 5 metres per second, matching across time costs 50 metres and matching across roads costs 80 metres. The optimum is **50 metres**. Try changing the penalty in the two-road example.

For normalized occupancy measures on road–time pairs, TrafficHub computes

$$
W_{1,\lambda}(P,Q)=\min_{\pi\in\Pi(P,Q)}
\sum_{e,t,f,s}\pi_{et,fs}\left[d_G(e,f)+\lambda|t-s|\right].
$$

The road cost uses symmetric shortest paths between directed link midpoints. The timing weight is a modelling choice. The joint score ignores uniform changes in total occupancy, so read it alongside vehicle counts and link MAE. [Method, limitations and solver checks](docs/RESULTS.md#joint-road-and-time-transport)

## Arbon benchmark

The recorded SUMO Micro pilot compares seven methods over three training sizes and three observation intervals. Each fit uses the same 12 held-out scenarios. The table shows 32 training scenarios, 13-second inputs and five-second scoring. Lower values indicate closer agreement.

| Estimator | Link MAE | Timing W₁ (s) | Count W₁ (vehicles) | Road W₁ (m) | Joint W₁ (m) |
|---|---:|---:|---:|---:|---:|
| ST-GNN | 0.2208 | 3.97 | 3.093 | 36.37 | **67.78** |
| Route ridge | 0.2336 | 3.67 | 2.894 | 36.60 | 69.60 |
| Pooled ridge | **0.2197** | 4.55 | 2.764 | 38.89 | 73.28 |
| Route NNLS | 0.2375 | 6.08 | 4.771 | **33.39** | 75.74 |
| Ridge | 0.2212 | 5.02 | **2.757** | 43.27 | 76.63 |
| Conditional diffusion | 0.2384 | **3.47** | 4.669 | 49.66 | 79.12 |
| Mean demand | 0.2955 | 4.80 | 11.822 | 68.70 | 105.60 |

ST-GNN beat ridge on joint distance in seven cases. The mean paired difference was −8.85 m with a 95% bootstrap interval of [−20.44, 2.37] m. This exploratory study uses one simplified network, synthetic demand and one training seed. Replaying the true OD with new departures scored 51.35 m, illustrating the variation in the simulator itself.

## Run locally

Use Python 3.11 and Node.js 24 with npm on macOS or Linux. The Python dependencies include SUMO and netconvert.

```sh
git clone https://github.com/GNNapprentice/TrafficHub.git
cd TrafficHub
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sumo --version
netconvert --version
(cd web && npm ci && npm run build)
python -m odlab.launch
```

Keep the terminal open. The launcher serves the application on loopback. Start with Arbon and a small CPU study. Back up `.runs/` to retain projects, datasets and checkpoints.

| Workspace | What to try |
|---|---|
| Network | Crop OpenStreetMap roads, edit lanes and signals, choose mutually reachable zones and save a revision. |
| Simulation | Compare free flow, microscopic and mesoscopic traffic. Adjust departure profiles, rerouting and sampling cadence. Export a SUMO project. |
| Experiments | Train nested subsets, inspect epoch logs and compare predictions on shared held-out cases. |
| Inference | Scrub paired replays, inspect OD matrices and test a checkpoint with a new seed. |
| Transfer | Compare source and target fits across networks and inspect interval coverage. |
| Counterfactual Lab | Close a road, add a bridge or inject trips. Compare travel times, completion and delays. |

See the [user guide](docs/GUIDE.md) for parameter ranges, network limits, model assumptions and recovery instructions.

## Reproduce and verify

From the repository root with the virtual environment active, run

```sh
python -m pytest -q
(cd web && node --test *.test.mjs && npm run build)
python viewer.py
(cd web && node render-test.cjs && node static.cjs)
```

The static build writes the public viewer to `web/dist/` and a standalone report to `demo/Paired-replay.html`. To regenerate the [recorded benchmark](results/paired-arbon.json), run `python paired_pilot.py` and rebuild. To rescore an exported study without refitting, run `python replay.py saved-study.json scored-study.json`.

## Architecture

[React, TypeScript and MapLibre](web/src) provide the interface. [FastAPI, SUMO, SciPy and PyTorch](odlab) handle simulation, estimation and replay. [Vercel](vercel.json) serves the viewer. Optional [Supabase authentication and queue](supabase/migrations) connect it to an owner-operated worker. Grafana telemetry is optional. CPU is the default. GPU work requires a separately configured backend.

Keep worker credentials off the client. The local service assumes a trusted machine. Public multi-user compute, quotas and billing are outside this release. See the [deployment guide](docs/DEPLOY.md).

## Data and attribution

Arbon uses simplified [OpenStreetMap geometry](https://www.openstreetmap.org/#map=16/47.5140/9.4310) and simulated traffic. Westbank is synthetic. The [historical thesis network](docs/ARBON.md) is a separate dataset.

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database License.
