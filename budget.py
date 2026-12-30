"""Plan one fixed-network sweep. No simulation or cloud requests."""

import argparse

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--sizes", nargs="+", type=int, default=[64, 256, 1024])
p.add_argument("--cadences", nargs="+", type=int, default=[5, 15, 30, 60])
p.add_argument("--base", type=int, default=5)
p.add_argument("--horizon", type=int, default=1200)
p.add_argument("--validation", type=int, default=128)
p.add_argument("--test", type=int, default=256)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--replay-cases", type=int, default=16)
p.add_argument("--replay-seeds", type=int, default=1)
p.add_argument("--seconds-per-sim", type=float)
a = p.parse_args()
if (
    min(
        a.sizes
        + a.cadences
        + [a.base, a.horizon, a.validation, a.test, a.seeds, a.replay_seeds]
    )
    < 1
):
    p.error("Sizes, intervals and seed counts must be positive")
if not 0 <= a.replay_cases <= a.test:
    p.error("Replay cases must be between zero and test size")
if any(c % a.base or a.horizon % c for c in a.cadences):
    p.error("Cadences must be multiples of base cadence and divide the horizon")
if a.seconds_per_sim is not None and not a.seconds_per_sim > 0:
    p.error("Use a positive measured runtime")
n = max(a.sizes) + a.validation + a.test
cells = len(set(a.sizes)) * len(set(a.cadences))
# Mean, NNLS, ridge, plus seeded MLP, STGNN and conditional diffusion.
fits = cells * (3 + 3 * a.seeds)
replays = (fits + 1) * a.replay_cases * a.replay_seeds
print("Independent simulations:", n)
print("Base frames per scenario:", a.horizon // a.base)
print("Frames per cadence:", {c: a.horizon // c for c in sorted(set(a.cadences))})
print("Size and cadence combinations:", cells)
print("Model evaluations including seeds:", fits)
print("Additional replays including shared truth:", replays)
print("Total SUMO runs:", n + replays)
if a.seconds_per_sim:
    print(
        "Serial simulator hours at pilot speed:",
        round((n + replays) * a.seconds_per_sim / 3600, 2),
    )
