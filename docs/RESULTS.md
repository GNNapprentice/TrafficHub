# Pilot results

## Westbank

The table shows mean absolute error in vehicles per directed OD pair, averaged across seeds 42, 73 and 107. Lower is better. Each engine and seed used 256 training and 64 held-out scenarios. Reusing the first 128 training cases and subsampling the same snapshots makes comparisons paired. In total, 1,920 SUMO simulations produced 144 model evaluations. The two engines shared requested demand and schedules within a seed.

| Engine | Train | Interval | Mean | Ridge | ST-GNN | Diffusion |
|---|---:|---:|---:|---:|---:|---:|
| Micro | 128 | 5s | 10.00 | 2.57 | 1.75 | 4.80 |
| Micro | 128 | 15s | 10.00 | 2.57 | 1.87 | 4.91 |
| Micro | 128 | 60s | 10.00 | 2.85 | 2.83 | 5.32 |
| Micro | 256 | 5s | 9.96 | 1.54 | 1.38 | 4.40 |
| Micro | 256 | 15s | 9.96 | 1.61 | 1.52 | 4.46 |
| Micro | 256 | 60s | 9.96 | 2.17 | 2.28 | 4.86 |
| Meso | 128 | 5s | 10.00 | 2.64 | 1.64 | 4.72 |
| Meso | 128 | 15s | 10.00 | 2.63 | 1.74 | 4.85 |
| Meso | 128 | 60s | 10.00 | 3.00 | 2.88 | 5.41 |
| Meso | 256 | 5s | 9.96 | 1.49 | 1.30 | 4.41 |
| Meso | 256 | 15s | 9.96 | 1.48 | 1.38 | 4.50 |
| Meso | 256 | 60s | 9.96 | 2.17 | 2.31 | 4.82 |

The graph model performed best on average with 5 and 15 second samples. Ridge had the lowest average error at 60 seconds with 256 training scenarios. These are exploratory comparisons on a single synthetic network. The diffusion score uses the sample mean. Point error alone cannot establish calibration or posterior coverage.

[Microscopic scores](../results/Micro-256-64-scores.csv) · [Mesoscopic scores](../results/Meso-256-64-scores.csv)

## Arbon

The new OpenStreetMap extract contains 383 graph nodes and 755 directed links. The 12 routes between the chosen connectors use 110 links. With Micro, seed 42, 64 training cases and 16 held-out cases, the graph model scored 8.18, 7.82 and 8.34 at 5, 15 and 60 seconds respectively. The constant baseline scored 9.85. This smaller study cannot separate the effects of geometry, shared routes, traffic conditions and sample size. Use matched sizes and seeds before comparing networks.

[Arbon settings and predictions](../results/arbon.json) · [Map provenance](../README.md#map-provenance)

## Forward replay

Mean absolute error in vehicles per active link per five-second snapshot. The input interval varies. Each experiment uses the same 120 evaluation times on the same 68 directed links. The last column reruns the true OD with the same fresh seed as the predicted-demand runs. Each score averages 64 held-out cases per seed across three seeds.

| Engine | Train | Input | Mean | Ridge | ST-GNN | Diffusion | True OD rerun |
|---|---:|---:|---:|---:|---:|---:|---:|
| Micro | 128 | 5s | 0.6700 | 0.5790 | 0.5730 | 0.6115 | 0.5663 |
| Micro | 128 | 15s | 0.6700 | 0.5777 | 0.5724 | 0.6137 | 0.5663 |
| Micro | 128 | 60s | 0.6700 | 0.5758 | 0.5762 | 0.6141 | 0.5663 |
| Micro | 256 | 5s | 0.6701 | 0.5718 | 0.5689 | 0.6048 | 0.5663 |
| Micro | 256 | 15s | 0.6701 | 0.5711 | 0.5691 | 0.6036 | 0.5663 |
| Micro | 256 | 60s | 0.6701 | 0.5728 | 0.5730 | 0.6051 | 0.5663 |
| Meso | 128 | 5s | 0.6182 | 0.5398 | 0.5316 | 0.5677 | 0.5283 |
| Meso | 128 | 15s | 0.6182 | 0.5395 | 0.5345 | 0.5694 | 0.5283 |
| Meso | 128 | 60s | 0.6182 | 0.5384 | 0.5401 | 0.5721 | 0.5283 |
| Meso | 256 | 5s | 0.6189 | 0.5331 | 0.5312 | 0.5616 | 0.5283 |
| Meso | 256 | 15s | 0.6189 | 0.5337 | 0.5302 | 0.5650 | 0.5283 |
| Meso | 256 | 60s | 0.6189 | 0.5333 | 0.5337 | 0.5658 | 0.5283 |

### Arbon example

With 64 training cases and 15-second inputs, ST-GNN achieved OD MAE of 7.82 trips per pair compared with 8.58 for ridge. On replay, ridge scored 0.2672 versus 0.2722 for ST-GNN. The true-demand rerun scored 0.2659. These differences use 16 cases with a single fresh departure seed per case. Treat the ranking as exploratory. Arbon scores average over 110 links, so raw magnitudes are not directly comparable to Westbank.

See the [scoring method](../README.md#forward-validation) for the choice of denominator, how trips are rounded and how to rerun a saved study.

## Full-epoch Arbon refit

This is the default recorded viewer. The original study sampled one random minibatch per optimizer update. The refit visits every training case once per epoch, keeping the numbers of epochs at 100 and 220 for ST-GNN and diffusion. With 64 training cases and two batches per epoch, the refit doubles the optimizer updates. The same 16 held-out cases and the same replay seeds were reused. These results are exploratory and should be replicated on fresh scenarios.

| Input interval | Original ST-GNN OD MAE | Refit OD MAE | Original replay MAE | Refit replay MAE |
|---|---:|---:|---:|---:|
| 5 s | 8.18 | 7.84 | 0.2667 | 0.2632 |
| 15 s | 7.82 | 7.19 | 0.2722 | 0.2673 |
| 60 s | 8.34 | 8.44 | 0.2666 | 0.2743 |

[Full predictions and training logs](../results/arbon-refit.json) · [Cross-network measurements](../web/src/transfer.json)

## Two-city transfer pilot

[Raw results](../results/cities.json) · [Benchmark driver](../cities.py)

Each row averages three seeds (42, 73 and 107). Each seed used 16 training cases per network and three unseen target cases. SUMO Micro 1.29.0 ran 180 seconds per case with five-second observations and demand centered on 60 trips. Both networks use four zones. All traffic is simulated.

| Source → target | Transferred ridge | Transferred MLP | Target ridge | Target MLP | True OD replay |
|---|---:|---:|---:|---:|---:|
| Arbon → Ingolstadt | 0.8056 | 0.8301 | 0.5189 | 0.5777 | 0.5009 |
| Ingolstadt → Arbon | 0.2007 | 0.1959 | 0.2061 | 0.2045 | 0.1953 |

Values are traffic MAE in vehicles per monitored link per snapshot. Compare columns within each row. The number of monitored links and traffic density differ between networks. Transferring into Ingolstadt gave higher errors than fitting locally. On Arbon the MLP's replay error was close to the true-demand control. These small samples support a pipeline check only.

The MLP processes nine route features with shared 32- and 16-unit hidden layers and a scalar output for each OD pair. All normalization and 120 AdamW updates use only the selected training set. The source model receives target geometry and observations at inference. Both methods rescale predicted totals above 90 trips before scoring. The raw report includes the number of affected cases, OD MAE and replay RMSE.

Arbon uses the existing simplified OpenStreetMap crop (© OpenStreetMap contributors, ODbL). The second layout derives from the Ingolstadt example distributed with Eclipse SUMO under `tools/game/fkk_in`. The importer keeps the largest strongly connected component of passenger links, simplifies roads to straight segments and uses priority junctions. The 16-junction example represents a small area only. It does not preserve the original signal program. The report records zone identifiers and geometry hashes.

## Graph transfer and uncertainty

The route graph has one node for each ordered OD pair. Off-diagonal edge weights count shared directed links and are normalized by row. Each node receives nine route features and four time-window summaries. A shared encoder combines the local representation with a weighted average of neighbors. This makes it possible to apply the same parameters to a different number of zones. The graph and the observation mapping are rebuilt for the new layout.

The route GNN uses 120 AdamW updates. The diffusion variant uses 180 updates, 16 reverse steps and 64 joint draws per test case. Training labels are scaled relative to the training mean trip total divided by the number of OD pairs. Decoding uses the target pair count and the same training mean total. The target evaluation labels are reserved for scoring. No target training cases enter the source fit.

### Source-trained replay MAE

| Source → target (zones) | Ridge | MLP | GNN | Graph diffusion | True OD |
|---|---:|---:|---:|---:|---:|
| Arbon 4 → Ingolstadt 4 | 0.8056 | 0.8301 | 0.5893 | 0.6284 | 0.5009 |
| Ingolstadt 4 → Arbon 4 | 0.2007 | 0.1959 | 0.2508 | 0.2777 | 0.1953 |
| Arbon 4 → Ingolstadt 3 | 0.9012 | 0.7635 | 1.1358 | 1.2571 | 0.6662 |
| Ingolstadt 3 → Arbon 4 | 0.2795 | 0.2407 | 0.1946 | 0.1905 | 0.1953 |

The [matched](../results/cities.json) and [unequal](../results/unequal.json) runs use seeds 42, 73 and 107. Removing one Ingolstadt zone changes both the trip distribution and the monitored links. The two layouts share Arbon cases. They are not independent replications. The true OD control uses fresh departure times and is not a lower bound.

### Uncertainty check

The first denoiser estimated clean demand directly. Its transferred intervals covered only 10–30% of held-out OD cells in these [matched](../results/clean-target-matched.json) and [unequal](../results/clean-target-unequal.json) pilots. We then tested prediction of the velocity along the cosine noise schedule. We used fresh seeds 311, 419 and 523 with the unequal layouts for both objectives. Each direction includes nine target scenarios. OD cells in a scenario are dependent.

The middle 90% interval uses the empirical 5th and 95th percentiles after enforcing the demand ceiling on each draw. The interval score is width plus 20 times the distance from truth to the nearest boundary when outside the interval. Smaller scores are better.

| Transfer direction | Objective | Replay MAE | Coverage | Width | Interval score |
|---|---|---:|---:|---:|---:|
| Arbon → Ingolstadt | Clean | 0.8853 | 25.9% | 8.75 | 101.63 |
| Arbon → Ingolstadt | Velocity | 1.0064 | 51.9% | 13.23 | 56.58 |
| Ingolstadt → Arbon | Clean | 0.2148 | 16.7% | 1.70 | 63.82 |
| Ingolstadt → Arbon | Velocity | 0.2297 | 42.6% | 4.09 | 53.21 |

The [velocity model](../results/validation-velocity.json) improved interval scores and coverage over the [clean prediction model](../results/validation-clean.json) in both directions. It also widened intervals and increased replay error. Neither achieved reliable 90% coverage. The console uses velocity for its exploratory graph diffusion comparison. The validation results offer no evidence for a universal model ranking.

Reproduce on CPU from the repository root with the project environment activated.

```sh
python cities.py
python cities.py --unequal-zones
python cities.py --objective clean
python cities.py --unequal-zones --objective clean
python cities.py --unequal-zones --seeds 311 419 523 --objective velocity --output results/validation-velocity.json
python cities.py --unequal-zones --seeds 311 419 523 --objective clean --output results/validation-clean.json
```

## Arbon morning peak

The [paired pilot](../results/paired-arbon.json) uses SUMO Micro with seed 857. It shares 12 held-out simulations across all 63 model configurations. Training subsets of 8, 16 and 32 scenarios are nested. A Beta(2, 4) departure profile spans the first 135 seconds of the 180-second horizon. Predictions use 5, 13 or 30 second intervals. All replays use a five-second scoring clock.

The primary comparison was ST-GNN against ridge with 32 training cases and 13-second observations. Errors are mean absolute differences in vehicles per monitored link per snapshot.

| Training size | 5 s ridge | 5 s ST-GNN | 13 s ridge | 13 s ST-GNN | 30 s ridge | 30 s ST-GNN |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.25556 | 0.24146 | 0.25640 | 0.24095 | 0.25888 | 0.24712 |
| 16 | 0.23016 | 0.23154 | 0.22717 | 0.22875 | 0.22839 | 0.23721 |
| 32 | 0.21719 | 0.22521 | 0.22119 | 0.22079 | 0.22348 | 0.22879 |

For case i, define dᵢ = MAEᵢ(ST-GNN) − MAEᵢ(ridge). The primary mean difference was −0.00040. A 95% percentile interval from 5,000 resamples of the 12 paired cases was [−0.01134, 0.01168]. ST-GNN won seven cases and lost five. A two-sided exact sign test gave p = 0.7744 under equal win probabilities, excluding ties. The sign test concerns direction, while the bootstrap estimates uncertainty in the mean difference.

The primary comparison gives little evidence of a consistent advantage. The true-demand replay scored 0.21021. Other grid comparisons are exploratory and share cases. These intervals condition on a single training dataset and model initialization. They do not account for variation across cities or training seeds.

### Wasserstein distances for traffic replay

For each case, sum vehicle counts across monitored links at each snapshot to get observed counts x and replay counts y. Two choices of distribution answer different questions.

- **Timing** places mass xᵢ/Σx at time tᵢ, and similarly for y. For uniform spacing Δt the distance is Δt Σᵢ |Fₓ(tᵢ) − Fᵧ(tᵢ)| in seconds, where F is cumulative mass. Scaling a whole series by a positive constant leaves timing unchanged. If either total is zero, timing is undefined and that case is excluded from both sides of the timing comparison.
- **Counts** gives each snapshot equal weight and uses its vehicle count as the location. The distance is the mean absolute difference between the two sorted count sequences. It ignores snapshot order.

The averages below reuse the 12 held-out simulations with 32 training cases and 13-second inputs. Both distances ignore which roads carried the traffic, so retain link MAE. The true OD control uses a fresh seed.

| Fit | Link MAE | Timing W₁ (s) | Count W₁ (vehicles) |
|---|---:|---:|---:|
| Mean | 0.29548 | 4.804 | 11.822 |
| Ridge | 0.22119 | 5.020 | 2.757 |
| Route NNLS | 0.23752 | 6.078 | 4.771 |
| Route ridge | 0.23359 | 3.666 | 2.894 |
| Pooled ridge | 0.21970 | 4.545 | 2.764 |
| ST-GNN | 0.22079 | 3.969 | 3.093 |
| Diffusion | 0.23836 | 3.472 | 4.669 |
| True OD control | 0.21021 | 3.811 | 2.331 |

These are exploratory comparisons. The ST-GNN minus ridge mean timing difference was −1.05 s with a 95% paired bootstrap interval of [−2.35, 0.22] s. The data remain compatible with a small disadvantage for ST-GNN.

### Road-network Wasserstein distance

Sum the five-second occupancy snapshots on each directed link and divide by the sum over all monitored links and times. Let the observed and predicted shares be p and q. With d the shortest network distance between link midpoints, the score is

$$
W_1(p,q)=\min_{\pi\geq 0}\sum_{i,j}d(i,j)\pi_{ij},
\qquad \pi\mathbf{1}=p,\quad \pi^\top\mathbf{1}=q.
$$

Each direction has its own midpoint connected to both endpoint junctions. Half-link lengths use the local straight-line geometry rounded to millimetres. The scoring graph permits movement either way along the entire network, including unmonitored roads. SUMO still respects road directions. An overpass without a junction creates no shortcut. Opposite directions on a segment connect through an endpoint.

The score describes spatial redistribution of occupancy over a whole run. It ignores timing and total volume. A stopped vehicle contributes on every snapshot in which it appears. The map shows signed differences q − p in percentage points. Those differences do not specify a unique transport plan. Zero totals and infeasible transfers yield an undefined score, excluded pairwise from comparisons.

| Fit | Mean road W₁ (m) |
|---|---:|
| Route NNLS | 33.39 |
| ST-GNN | 36.37 |
| Route ridge | 36.60 |
| Pooled ridge | 38.89 |
| Ridge | 43.27 |
| Diffusion | 49.66 |
| Mean | 68.70 |
| True OD control | 15.31 |

At 32 training cases and 13-second inputs, Route NNLS minus ST-GNN averaged −2.98 m (95% paired bootstrap interval −19.69 to 12.89 m). Route NNLS won five of twelve cases. Its 66.37 m advantage on case 8 substantially affects the mean. This exploratory ranking depends on the sample.

Run `python verify_spatial.py` to compare the network simplex solution to a separate shortest-path and linear programming implementation for all 756 predictions and 12 controls.

### Joint road and time transport

Each nonempty replay supplies a probability distribution over pairs (directed link, timestamp). Divide each observed count by the sum of all observed counts, and normalize the replay separately. A coupling has these two distributions as marginals. The cost of matching (e,t) to (f,s) is the symmetric road distance plus λ times the absolute time difference. λ is 5 m/s for the recorded study. The slider changes only the illustrative two-road example. This finite coupling imposes no shift invariance, vehicle identity or causal ordering.

Projecting any feasible plan onto roads and onto times gives two feasible marginal plans. Therefore

$$
W_{1,λ}(P,Q) ≥ W_1(P_G,Q_G) + λ W_1(P_T,Q_T).
$$

Equality requires a shared plan attaining both marginal minima. The display labels the excess above that bound as the gap. For ST-GNN at n = 32 and 13-second inputs, the mean gap was 11.56 m. Uniform rescaling leaves the score unchanged. Link MAE remains sensitive to count errors.

[The solver](../odlab/joint.py) cancels equal mass at each road and timestamp. The triangle inequality allows that mass to stay in place. It starts from a feasible coupling plus nearby matches, then adds arcs with negative reduced cost until all omitted arcs satisfy the dual inequalities to 10⁻⁷ m. Disconnected graphs use finite arcs only. Zero mass, infeasible transfers and more than 500,000 residual source–destination pairs yield missing scores. Paired comparisons exclude incomplete pairs. The grid requires all cases.

The [tests](../tests/test_joint.py) cover swapped roads, scaling, disconnected roads, the resource limit, ten comparisons against full transport plans and the marginal bound on 756 model replays and 12 true-demand controls. All 768 Arbon cases were scored. The [benchmark table](../README.md#arbon-benchmark) reports one exploratory slice. Different λ values can change the model ranking.
