# Arbon benchmark and inverse study

The original forward study and the new inverse study share a simulator and have separate targets, datasets and scoring. The workload calculator covers the new inverse study only.

## Historical reference

Sauditya Jaiswal, ETH Zurich, master's thesis, chapter “Flux to Flow”, sections Flux, Dataset and Deploying ML techniques. The presentation “Using ML Techniques to improve Traffic Simulation” outlines the inverse problem on slide 10 and shows a forward prediction on slide 18.

- Reduced Arbon network with 89 nodes and 212 directed edges. The dual graph has 212 nodes and 516 links. Match the original turn list, edge order and network checksum before calling this a replication. A fresh OSM crop is a new benchmark.
- 1,000 simulations with uniform trip count from 500 to 1,500 and uniform departure gaps from 1.5 to 2.5. Verify units, sampling and stop conditions in the original code. Keep these schedules separate from the fixed 900-second demand window. A variable end time can leak trip volume.
- Flux on edge e equals starts minus ends. Retain starts and ends separately since both can be positive. Flow counts vehicles crossing an edge over the run. Verify endpoint treatment and repeated traversals against the notebook. Keep counts distinct from vehicles per hour and snapshot vehicle numbers.
- The thesis lists a three-layer GCN and four-linear-layer ReLU MLP with AdamW, MSE and batches of 40. Check actual input channels, decoder dimensions, train split and learning rates against [Flux-to-Flow](https://github.com/GNNapprentice/Flux-to-Flow). Other context includes [routing](https://github.com/GNNapprentice/Shortest-Path-using-GNNs) and [parameter sensitivity](https://github.com/GNNapprentice/Perturbing-SuMO-Parameters).
- Reproduce per-edge residuals, including low flows of 0–4 and higher-volume edges separately. Compare MSE and Huber on validation, reporting identical test metrics. A single plotted case cannot establish generalization.

## Experiment that connects both studies

Use four zones with one fixed connector each. Origins A and B both supply 40 trips. Destinations C and D each receive 40. Let x vary from 0 to 40. The A and B rows over C and D are [x, 40−x] and [40−x, x]. Every choice has identical start and end counts, even before subtracting them.

1. Build a symmetric merge and split with identical timing and monitor the shared trunk. Compare exact synthetic counts, then measure what SUMO actually reveals under matched seeds. Check lane choice, queues and noise before declaring equivalence.
2. Give A→C a dedicated observable link used only by that pair. Under deterministic routing its complete traversal count is x. This changes what can be recovered while preserving endpoint flux. Test partial snapshots separately because vehicles can slip between observations.
3. In the app, slide x and pin two scenarios. Display unchanged flux, changing OD cells, monitored edge traces and the set of compatible x values. Make the information loss visible before displaying learned predictions.
4. Compare direct OD estimation with a two-head model predicting OD plus auxiliary endpoint totals from the same snapshots. Never supply ground-truth flux at inference. Compare endpoint error, OD error and matched SUMO replay. If a forward surrogate uses only flux it cannot distinguish any of these 41 cases. Use full OD for a pairing-sensitive surrogate.

The primary inverse study keeps routes hidden. The thesis proposal including route frequencies belongs in a separate experiment. Full paths with endpoints could directly reveal the target.
