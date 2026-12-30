# TrafficHub user guide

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

**Capacity depends on the combination of settings.** A scenario permits four million road-by-time observations. Studies observe up to 512 directed links, using the union of nominal paths for fixed routing or every road for adaptive routing. The cache budget is 16 million counts across training and test cases, observed links and cached time steps. The cache interval is the greatest common divisor of all input intervals and five seconds. Reduce sample count, shorten the run, choose closer zones or use an interval divisible by five if a study exceeds the budget. These checks limit array sizes. Runtime, playback memory and SUMO conversion also depend on local hardware and traffic density.

## Experiment design

The label contains requested trips in origin-major order, omitting the diagonal. For each training scenario, TrafficHub samples a total around the chosen center (approximately ±50%), draws OD shares from a symmetric Dirichlet distribution with default concentration 1.5 per pair and allocates integer trips. By default, departures occur during the first three quarters of the run. Under **Demand & driver settings**, adjust this window (1–100%) and OD concentration (0.05–100). Micro also supports passenger car headway (1–5 s) and minimum gap (0.5–15 m). Congestion can prevent some trips from entering or finishing.

Inputs count vehicles present on each monitored road at a given instant. SUMO internal junction edges are excluded. A snapshot measures occupancy. Estimating throughput would require crossing counts. Shared routes and sparse observations can leave multiple OD matrices consistent with the data.

- **Paired comparisons** use the first cases as a fixed test set. By default training uses nested subsets of size floor(N/2) and N at the selected interval, 5 s and 60 s. Under **Experiments → Experiment grid**, enter comma-separated training sizes and intervals. The full training count and selected cadence are included. Up to 24 distinct combinations run on one shared dataset. The scoring clock stays fixed at 5 s.
- **Baselines** include mean demand, ridge on flattened snapshots, pooled ridge, route nonnegative least squares and calibrated route ridge. Route features approximate vehicle-seconds using nominal travel times.
- **Neural models** combine temporal convolutions with messages from incoming road segments. ST-GNN estimates counts directly. Conditional diffusion generates multiple estimates. Its point score uses the mean of 32 draws. Epoch logs expose training loss. The training schedule and model architecture are defined in [study.py](../odlab/study.py).
- **Transfer** fits route ridge, a shared MLP, a route graph neural network and conditional graph diffusion on a saved source dataset and compares it with an equally sized target fit on up to eight unseen target cases at 5 s. Match engine, duration, demand center, truck share and routing. The graphs and zone counts may differ. The three neural transfer models share weights across OD pairs. The graph models exchange information between routes with shared directed roads. The separate ST-GNN and diffusion models remain network-specific. Changing zone count also changes the demand distribution.

### Paired replay evaluations

Use **Evaluation metric** to compare link MAE, Wasserstein timing distance in seconds, Wasserstein count distance in vehicles, road-network Wasserstein distance in metres, or joint road and time distance in metres. The joint view includes a two-road example and the gap between joint and separate optima. Select **Wasserstein · roads** to inspect the occupancy gap on each directed link. Older studies require a replay to recover road totals. For timing and counts, pick a held-out case to see the area between the two curves. The [Arbon results](RESULTS.md#wasserstein-distances-for-traffic-replay) explain how each metric changes the model ranking.

**Experiments** displays a replay heatmap and a case-by-case comparison for studies with replay data. A negative difference favors the candidate. Select any two fits, including the same model at different sample sizes. The true-demand rerun is available as a reference. Download the comparison to preserve case seeds, scores and paired statistics.

Run `python paired_pilot.py` to regenerate the [Arbon morning peak experiment](RESULTS.md#arbon-morning-peak). From `web`, run `node report.mjs` to bundle the recorded scores into a standalone interactive HTML file in `demo/Paired-replay.html`.

Simulation controls support a scaled beta distribution over the departure window. Set both shapes to one for uniform timing. The Meso engine also exposes segment length and the free-flow headway factor. Existing defaults are 98 m and 1.13 s.

### Comparing experiments

In **Experiments → Compare saved studies**, choose two to eight completed studies. Filter the ranked bars by model and switch between traffic MAE, traffic RMSE and OD MAE. The worker stores the selected study IDs under its private comparisons directory. Reopen the selection on that worker or export the scores and settings as JSON. Check the network, engine, demand and held-out split before interpreting a ranking.

**Transfer** includes an [Arbon and Ingolstadt pilot](RESULTS.md#two-city-transfer-pilot). Run `python cities.py` with SUMO on PATH to reproduce the report. Supply `--networks first.json second.json` for custom Network objects and use `--output my-report.json` for custom experiments. The CLI caches each dataset under `.runs/cities`.

### Graph transfer and uncertainty

Open **Transfer → Cross-city replay** to compare three versus four zones or a matched four-zone layout. Switch between traffic MAE, traffic RMSE and OD MAE. Source fits train exclusively on the source dataset. Target fits train on a separate subset of the destination network. Both replay the same held-out target cases.

Graph diffusion produces 64 joint OD draws. The console reports empirical coverage, interval width and the 90% interval score. These experimental intervals can substantially underestimate uncertainty. See [validation results](RESULTS.md#graph-transfer-and-uncertainty) before interpreting them.

### Resuming CPU studies

Under **Experiments**, enable ST-GNN and diffusion to set the epoch counts independently (1–1,000), batch size (1–512) and AdamW learning rate (0.000001–0.1). Defaults are 100 and 220 epochs, batch size 32 and rate 0.003. Each combination of sample size and cadence gets a separate fit. The total shown in the inspector counts all neural epochs.

When the CPU worker stops or you cancel a study, reopen **Experiments** on the same worker and choose **Resume** under **Interrupted studies**. Save any unsaved edits first. Recovery restores the original settings, scenario split and study ID. It reuses cached simulations and completed fits. Every ten epochs the active fit saves weights, optimizer state, CPU random state and loss history. Work since the last checkpoint may repeat. Baselines and traffic replay are recomputed.

Keep the original runs directory and software environment. Recovery applies to new CPU studies with a recovery record. Older results remain readable. Remote training uses the default schedule and has no recovery support.

## Forward validation

TrafficHub converts predictions to nonnegative integer trips using largest remainders, preserving the rounded predicted total. It reruns each estimate and the true demand with a common fresh seed. Each replay is compared with the original held-out traffic on a fixed five-second clock, including times between sparse model inputs.

```text
error[e,t] = replayed vehicles[e,t] − observed vehicles[e,t]
MAE        = mean(abs(error))
RMSE       = sqrt(mean(error²))
```

The averages include empty observations across cases, monitored links and evaluation times. The true-demand replay measures variability under new departures. A prediction can occasionally score better than this control. Compare models on matched networks and link sets because many empty links can dilute absolute errors.

## Counterfactual Lab

Start from a saved scenario. Change speed limits or lane counts, remove directed roads, add a bridge between existing junctions, or apply a temporary incident under fixed routing. Combine edits or inject up to 300 additional trips in a time window. Keep zones reachable. Inspect per-road time series, completed trips and insertion delays. Mean and 90th percentile travel times cover completed trips only, so compare completion counts alongside averages.

For a reproducible Arbon example, add the 33 ↔ 168 connection at 50 km/h. Compare the baseline and intervention, then repeat across seeds. Export the selected series as CSV or the full comparison as JSON. Critical-road screening ranks nominal detour costs. The separate Braess example illustrates equilibrium effects analytically.
