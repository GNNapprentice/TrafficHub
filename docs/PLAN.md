# TrafficHub
## Recovering travel demand from traffic observations

Research roadmap · see [pilot results](RESULTS.md) for completed experiments.

**First paper question.** On one fixed road network, how do observation cadence and the number of independent training simulations affect recovery of a static origin–destination matrix? When observations admit multiple explanations, can a conditional generative model quantify that ambiguity better than a point estimator?

**First product milestone.** Draw a rectangle, correct its zones, run a simulation, export a working SUMO project, then hide the demand and try to reconstruct it. Every result must trace back to its network, settings, observations, split and checkpoint. Keep the original thesis notebooks read-only. Once available, reproduce one old example as a separate reference fixture and record any discrepancies.

Start with the [Arbon benchmark and four-zone identification experiment](ARBON.md). Keep the replication and new study separate.

## 1 · What the model sees

For Z zones, D[i,j] is the integer number of passenger-car trips requested from i to j during one fixed departure window. Predict the full matrix in vehicles, including zero-demand pairs. Exclude same-zone and unreachable pairs by a published mask. Start with four hand-checked zones, hence at most 12 unknowns. This is demand over a window, distinct from the vehicles already on the road at time zero. Start empty and use a fixed departure-time distribution. Dynamic demand D[k,i,j] and unknown initial traffic are later studies.

Each example is one complete simulation. X has dimensions time × directed edge × feature. Inputs include timestamps, a coverage mask, network geometry and static zone membership. Never expose route IDs, vehicle identities, trip endpoints, generator parameters, demand totals, departure files or seeds as model features. Fit preprocessing on training data only.

### Two observation protocols

- **Primary, instantaneous snapshots.** At t = Δ, 2Δ, …, H collect vehicle count and mean speed per monitored edge after stepping SUMO. Mark an empty edge as count zero with undefined speed. Store separate masks for missing sensors and missing speed. Probe the exact subscription outputs on both engines before comparing them.
- **Secondary, interval counts.** For each nonoverlapping interval, record boundary entries from edgeData. Vehicles starting on the edge are a distinct departure category. Document precisely whether they are included. Sum counts when combining intervals. Weight speeds by sampled vehicle time if reported. Do not describe counts over five minutes as instantaneous snapshots.
- Use the same underlying realization at every cadence. Downsample point observations by timestamp without averaging. Run the primary cadence sweep at fixed duration. A second sweep with fixed frame count answers a different question about observation horizon.

### Why ambiguity belongs in the UI

Consider two origins merging into a trunk and then splitting to two destinations. Under synchronized arrivals and symmetric travel times, [[30,10],[10,30]] and [[10,30],[30,10]] produce identical row totals, column totals and trunk volume. Even perfectly observed aggregate counts can lose the pairing. Build this synthetic network first. Confirm equivalence for the chosen sensors and timing before claiming ambiguity. Then enable a distinguishing observation or routing constraint and measure what changes. Show several plausible matrices next to their replayed traffic. This is the clearest test of whether diffusion contributes anything.

## 2 · Product walkthrough

A desktop research workspace with a persistent project/version selector, five tabs, a central map or data view, a right inspector and a collapsible job drawer. Keep the map position, active scenario, units and color scales stable across tabs. Use restrained neutral surfaces, clear type, one accent for selection, sequential colors for volume and a zero-centered diverging palette for residuals. Support numeric bounds, keyboard selection, tabular alternatives and accessible legends. On phones prioritize viewing and playback.

| Workspace | Main interaction | Decision or output |
| --- | --- | --- |
| Network | Search or pan worldwide, draw rectangle, preview highlighted drivable roads, trim and edit zones | Inspect disconnected roads, one-way reachability and boundary connectors. Freeze network revision |
| Simulation | Micro/meso switch, step, horizon, departure window, demand, route policy, seed, sensor coverage and snapshot interval | Run one scenario. Scrub time, inspect an edge series, compare requested, inserted, arrived and pending trips. Download project |
| Dataset | Choose independent scenarios, generator family, split, cadences and storage budget | Inspect demand distribution, failure reasons and resource estimate. Approve a bounded queue |
| Experiments | Select models, train sizes, seeds and metrics. Pin a reference run | Track queued, running, failed and completed jobs. Compare learning curves with uncertainty, export data |
| Inference | Choose a compatible checkpoint and unseen scenario or upload matching snapshots | Reveal truth after prediction. Link OD heatmaps to the map and replay predicted demand. Inspect residuals, intervals and alternate samples |

**Interaction details.** Clicking an OD cell highlights both zones and likely routes. Clicking an edge exposes measured and replayed series. Keep a time cursor synchronized across map and plots. Use identical scales for truth and estimate. Show absolute error and signed bias separately. With uploaded observations, suppress truth metrics unless labels are supplied. Never silently align unknown edge IDs to a different graph. Disable unsupported engine controls and explain why. Offer an estimated runtime range based on measured pilot jobs, plus cancellation and partial retry. No invented live metrics.

## 3 · Network and simulation pipeline

1. Render the basemap using MapLibre GL JS and a licensed tile service with visible OpenStreetMap attribution. Fetch road geometry independently from a bounded OSM extract service or cached regional PBF. Store source date, attribution, clip geometry, buffer, provider and checksum. Do not bulk download public map tiles. Limit initial requests by area and edge count.
2. Clip with a buffer to preserve junctions. Import with netconvert, retaining passenger-car edges, direction, speed limits, permitted turns and signals. Preserve the OSM to SUMO mapping and coordinate projection. Inspect the actual converted network before training. The study interior and simulation buffer are distinct.
3. Propose zones using entry/exit corridors and interior clusters. Allow polygon and connector edits. Explicitly model through traffic via boundary gateways. Display valid source and sink edges, connector weights and route feasibility for every OD pair. For partially reachable zones sample only feasible connector pairs with documented normalization. Freeze zones before generating labels.
4. Draw a seeded total demand, origin and destination propensities and pair interactions. Include sparse, asymmetric and concentrated cases, varying total demand independently of pattern. Allocate integer trips over feasible pairs. Keep a simple independent generator and a held-out family to check prior dependence. Scale loads against pilot congestion, without selecting cases based on test scores.
5. Generate an explicit trip list with exact per-cell counts and randomized departure times. Route with duarouter under a fixed policy, audit counts and save trips and routes. Validate against od2trips on a small example. Reject unintended drops. Do not infer labels from completed trips. Record SUMO version, flags, seed, step, demand, actual insertions, arrivals, teleport events, pending trips and queue conditions. Treat congestion as a result. Separate technical failures from difficult simulations.
6. Use isolated run directories and headless SUMO on a worker. Use TraCI for a first implementation, benchmark libsumo later. Sample at integer multiples of a supported simulation step. Micro and meso share a demand file but their dynamics can differ. Test feature parity and meso timing before offering a shared comparison. Keep unsupported features out of joint studies.
7. Export a portable archive containing the .sumocfg, .net.xml, zones, trips, routes, additional definitions, optional GUI settings, manifest and reproduction instructions with relative paths. Verify it opens in SUMO GUI and runs headlessly after extraction. Keep this archive separate from inference inputs.

## 4 · Comparative study

### Models in build order

| Model | Role | Implementation |
| --- | --- | --- |
| Training mean | Prior-only control | Mean feasible OD matrix, no traffic inputs |
| Regularized nonnegative least squares | Transport baseline | Estimate a time-stacked assignment operator from unit-demand training simulations or fixed routes. Fit nonnegative demand with ridge penalty toward the train mean. Tune only on validation. Report effective rank and singular spectrum |
| Ridge and MLP | Non-graph controls | Same observations, masks and time grid. Compare with an aggregate-only version |
| Spatiotemporal graph network | Point estimate | Directed road edges are graph nodes. Legal turns define adjacency. Temporal convolutions and directional message passing feed zone pooling and an ordered origin/destination pair decoder. Positive output with feasibility mask |
| Conditional diffusion | Multiple plausible solutions | Condition on the same graph encoder architecture. Denoise standardized log(1+D) on feasible cells. Invert, clamp and round for replay. Report sample mean, quantiles and sampling cost |

For snapshot counts the assignment operator represents expected presence on an edge at a time, not simply path incidence. Omit speed for that linear baseline and run a count-only ablation for the neural models. Use a shared mask and known topology. Compare a graph encoder with deterministic and probabilistic heads to isolate the value of diffusion. Include a simple ensemble uncertainty baseline. Evaluate samples as a distribution, never pick the sample closest to test truth. Start per network. Claim cross-network transfer only after testing on entire unseen networks with compatible zone decoding.

### Evaluation protocol

- Pilot on the merge/split fixture, then a small real crop with about four zones. Proposed initial window 900 seconds of departures, 300 seconds of additional observation, 1 second simulation step, 5 second base snapshots. Run 10–20 pilots to check compute, observability, saturation and file size before scaling.
- Generate separate train, validation and locked test pools. Split by latent demand scenario before resampling, rerouting, changing seeds, changing engine or changing cadence. Keep related variations in the same split. Use nested train subsets and the same test scenarios for all models. Sample independent test matrices, not just different SUMO seeds for familiar matrices. Record immutable split identifiers.
- First sweep uses 64, 256, 1024 training scenarios, 128 validation, 256 test and 5, 15, 30, 60 second cadences. Primary engine micro, full monitored edge coverage and fixed route policy. Start with cheap models and a single pilot cell. Freeze bounded validation search budgets, preprocessing, stopping rules and seed list before evaluating on test. Show variation across initialization seeds separately from scenario uncertainty.
- Later stress tests change one factor at a time. Try 25%, 50% and 100% sensor coverage, observation noise, higher demand, shifted routing and micro-to-meso transfer. Keep a separate exploratory sandbox for user-selected random cases. Repeated exploration of the locked test set turns it into validation.
- **Primary score** is mean absolute error in vehicles per feasible OD cell, averaged per scenario. Also report RMSE, total-demand bias, common part of commuters (2 × shared volume divided by summed volumes), error on active pairs and false mass on true zeros. For two all-zero matrices define overlap as 1. Avoid MAPE on zero cells. Report paired differences and 95% bootstrap intervals resampling independent scenarios, grouping related runs.
- **Forward check** replays the estimate and the truth under matched fresh simulator seeds and a shared departure/routing policy. Compare with observed counts on monitored and withheld edges. Include a truth replay noise floor. Report count MAE and speed MAE on jointly populated edges with coverage. Keep replay cost separate from fitting. Evaluate a predetermined subset first.
- **Uncertainty** report 50% and 90% interval coverage and widths, marginal CRPS and joint energy score. Inspect calibration by congestion and demand magnitude. Track inference latency, training time, peak memory and storage. Uncertainty reflects the simulation prior until validated on real data.
- **Figures** plot log training size against MAE with one line per model, cadence against MAE at fixed size, a size × cadence heatmap of paired improvement, replay error versus OD error, calibration curves and a cost/accuracy scatter. Every chart links to run IDs and raw CSV. Label synthetic data throughout. Report negative findings.

## 5 · Architecture and deployment

| Layer | Choice | Responsibility |
| --- | --- | --- |
| Web on Vercel | Next.js, TypeScript, Tailwind, accessible Radix controls, MapLibre, deck.gl, Apache ECharts | Authoring, playback, plots and a public read-only example |
| Python API | FastAPI, Pydantic, generated OpenAPI client | Validate projects, authorize jobs, resolve revisions, serve summaries and signed artifact URLs |
| Persistent state | Dedicated Supabase Postgres, Auth and private object storage | Ownership, job state, experiment metadata, chunked trajectories and checkpoints |
| Compute | Dockerized Python workers, SUMO binaries, NumPy, SciPy, PyTorch and PyTorch Geometric | CPU pool for network conversion, simulations and classical models. GPU jobs on demand for deep learning |
| Execution | Local Docker Compose first, then hosted API and CPU worker plus optional managed GPU worker | Postgres job queue with transactional claims, leases, heartbeats, cancellation and bounded retries |

Use a single repository with apps/web, services/api, workers, packages/simulation, packages/models, experiments, fixtures, tests and docs. Run the Python pipeline via CLI independently of the UI. Store metadata in Postgres, arrays in chunked Zarr, tables in Parquet and model weights in safe tensor files. Stream only the visible map time slice and downsampled series. Poll job status first. Keep the API contract stable if the compute provider changes.

### Core contracts

- Project → immutable network revision → zone revision → scenario → simulation → observation view. Dataset manifests reference scenario groups and observation versions. Experiments reference a split, model, settings and code revision. Predictions reference a checkpoint and observation view. Every artifact has a hash and owner.
- POST /networks, /simulations, /datasets, /experiments and /predictions return job IDs. GET /jobs/{id} returns progress, stage, resource use, logs and result IDs. POST /jobs/{id}/cancel requests safe cancellation. GET /artifacts/{id} checks ownership. Use content hashes plus idempotency keys to avoid duplicate jobs. Only publish complete artifacts.
- Key each checkpoint by network and zone hashes, feature order, cadence contract, engine compatibility, normalization and mask semantics. Reject mismatches with a readable explanation. Training and inference read separate label and input stores.
- Public visitors can replay a precomputed example. Restrict compute to signed-in authorized users with per-job and daily quotas, concurrency limits and a kill switch. Keep worker secrets server-side. Validate bounds, file size, schema and XML inputs. Use allowlisted simulator options, no free-form shell commands. No public arbitrary model uploads.
- GitHub CI runs unit tests, a small pinned simulation, deterministic replay checks, leakage tests and browser smoke tests. Preview deployments use fixtures. Production deploys the UI to Vercel and workers separately. The author confirmed no Transcality restrictions. Preserve attribution and keep the historical repositories unchanged.

## 6 · Delivery gates

1. **Reproducibility.** One CLI command builds the synthetic fixture, generates trips, runs SUMO and writes snapshots plus a manifest. Tests check feasible counts, timestamps, empty-edge semantics, repeatability and absence of label leakage.
2. **Interactive vertical slice.** One real OSM crop, editable zones, map playback, portable SUMO download, hidden demand, mean and linear estimates and forward replay. A new user can complete it without a notebook.
3. **Study infrastructure.** Queue, nested datasets, cost estimates, failure recovery, reproducible metrics and downloadable results. Verify cadence views share the exact same raw simulation.
4. **Neural comparison.** Add the MLP and graph model, then probabilistic ensemble and diffusion. Run ablations and locked holdout once the protocol is frozen.
5. **Release.** Public GitHub documentation, example data with attribution, Vercel demo, hosted compute with explicit budgets and a methods/results report. No public compute until limits and cancellation are tested.

## Reference material

- [SUMO OSM conversion](https://sumo.dlr.de/docs/Networks/Import/OpenStreetMap.html) and [OD demand and TAZs](https://eclipse.dev/sumo/docs/Demand/Importing_O/D_Matrices.html)
- [SUMO mesoscopic simulation](https://sumo.dlr.de/userdoc/Simulation/Meso.html) and [edge measurements](https://eclipse.dev/sumo/docs/Simulation/Output/Lane-_or_Edge-based_Traffic_Measures.html)
- [OD identifiability background](https://www.tandfonline.com/doi/abs/10.1179/1942787515Y.0000000018)
- [OpenStreetMap copyright](https://www.openstreetmap.org/copyright) and [tile policy](https://operations.osmfoundation.org/policies/tiles/)
- [Vercel function limits](https://vercel.com/docs/functions/limitations)
