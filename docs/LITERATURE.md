# Model candidates for TrafficHub

Targeted review, December 2026. Searches covered NeurIPS, ICML and PMLR proceedings, OpenReview, arXiv and transport research using OD calibration, inverse traffic assignment, link counts and cross-city generalization. This is a selection of direct and adjacent studies. The proposals below are experiments for TrafficHub. No paper's published results are claimed for this app.

## Direct inverse problems

| Research | Experiment and decision criterion |
|---|---|
| [Active Sequential Posterior Estimation, NeurIPS 2024](https://papers.neurips.cc/paper_files/paper/2024/file/e6da278cdd692077b7e4a99d55573d9c-Paper-Conference.pdf) includes Bayesian OD calibration. | Train a conditional flow on demand given route features. Allocate subsequent SUMO calls to uncertain candidates. Compare with uniform sampling at 64, 128 and 256 simulator calls. Evaluate interval coverage and posterior predictive traffic. Count additional calls for each observation separately. |
| [BO4Mob, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/file/1ed2ed8667fe667174117686d338519a-Paper-Datasets_and_Benchmarks_Track.pdf) benchmarks mobility optimization. | Start a local Bayesian optimizer at the neural estimate. Allow 8 or 32 extra simulator calls to fit observed links. Compare held-out streets and unseen departure seeds, including cost relative to amortized prediction. |
| [Linearly constrained GLMs, preprint 2026](https://arxiv.org/abs/2609.09021) treats latent counts and linear constraints. | Compare a regularized count likelihood with route NNLS. Adapt the operator to vehicle-seconds. Raw snapshot occupancy cannot be treated as the number of crossings. |
| [Demand calibration versus OD adjustment, preprint 2026](https://arxiv.org/abs/2611.09678) examines sensitivity to the assumed demand model. | Introduce gravity and clustered demand generators, train on one and test on another. Include direct OD fitting and low-dimensional calibration to quantify inductive bias. |
| [Local traffic calibration, preprint 2025](https://arxiv.org/abs/2502.11585) studies local simulation-based optimization. | Update OD pairs traversing the largest-residual roads. Compare against a global search at the same simulation budget and measure spillover onto other links. |
| [Microscopic OD credit assignment, preprint 2025](https://arxiv.org/abs/2511.06229) and [link-flow propagation guidance, preprint 2026](https://arxiv.org/abs/2608.30317) address dynamic OD adjustment. | Defer RL until demand has multiple time bins. Constrain actions to nonnegative departures. Compare against rolling least squares and count training simulations in the budget. |

## Transfer and architectures

| Research | Adaptation |
|---|---|
| [Cross City Traffic Flow Generation, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/654f8bf54c8ad618dcca6cd43dd0830f-Abstract-Conference.html) uses source-city retrieval for diffusion. | Retrieve training networks by route overlap, effective rank and nominal trip time. Condition the denoiser on target observations. Split by city before building the retrieval index. |
| [SEDAN, preprint 2026](https://arxiv.org/abs/2605.00938) uses region attributes for OD generation. | Compare a geometry-only prior with attributes such as land use when available. Generation without observations addresses a different question from posterior recovery. |
| [DSTAGNN, ICML 2022](https://proceedings.mlr.press/v162/lan22a) studies traffic forecasting. | Add time-dependent attention to the encoder. Pool directed link embeddings along each path with a shared decoder so changing the number of links does not change the head. |
| [GTR, ICML 2025](https://proceedings.mlr.press/v267/wang25z.html) learns trajectory representations. | Try trajectory pretraining on synthetic vehicle records only. The inference encoder must see link observations alone. Avoid leaking simulator OD labels through vehicle IDs. |
| [Traffic4cast, NeurIPS competition proceedings](https://proceedings.mlr.press/v176/eichenberger22a.html) evaluates spatial and temporal transfer. | Separate unseen geography, demand shift and simulator changes. Use leave-one-city-out splits when there are enough independent cities. |

## Current pilot and next test

The new baselines are original implementations of route NNLS, route-feature ridge and pooled ridge. The transfer panel compares a shared ridge model trained on either network with no target tuning for the source-only fit. The feature vector contains route time, overlap and occupancy summaries. The graph and diffusion encoders still flatten a network-specific number of edges. Their weights are not being transferred.

Use 64 training cases and 16 held-out cases per network. The paired demand draws are deliberately shared across networks, and no held-out demand seed appears in training. Westbank uses a fresh split for this experiment, separate from the older 256/64 benchmark. With two topologies and one seed, this is an exploratory comparison. For a stronger test freeze hyperparameters on source cities, then report zero-shot and 4, 16 and 64 target examples. Compare the same target cases across methods, report uncertainty over networks and seeds, and hold out streets as well as times.

The most useful next comparison is a route-pooled graph decoder against shared ridge and active posterior estimation. Track OD MAE, replay MAE and RMSE, coverage, total simulation calls and wall time. Keep one fresh true-OD rerun as a control and expand to multiple independent reruns before interpreting small differences.
