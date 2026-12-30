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
