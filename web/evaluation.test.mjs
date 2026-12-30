import { strict as assert } from "node:assert";
import test from "node:test";
import { paired, grid } from "./src/evaluation.ts";
test("paired differences, ties and exact two-sided probabilities", () => {
  const r = paired([1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7, 7]);
  assert.equal(r.wins, 6);
  assert.equal(r.ties, 1);
  assert.equal(r.p, 2 / 64);
  assert.equal(r.delta, -6 / 7);
  assert.equal(paired([1], [1]).p, 1);
  assert.equal(paired([1], [2]).interval, null);
  assert.throws(() => paired([1, 2], [3]));
  assert.throws(() => paired([NaN], [1]));
});
test("bootstrap resamples the paired case, preserving a constant difference", () => {
  const a = [10, 50, 20, 100, 33, 18],
    b = a.map((v) => v + 2);
  assert.deepEqual(paired(a, b).interval, [-2, -2]);
  assert.deepEqual(paired(a, b), paired(a, b));
});
test("grid keeps the full setting and sorts unique valid levels", () => {
  assert.deepEqual(grid("8, 3  8", 14, 2, 14, []), [3, 8, 14]);
  assert.deepEqual(grid("", 13, 1, 60, [5, 60]), [5, 13, 60]);
  assert.equal(grid("1.5", 5, 1, 60, []), null);
  assert.equal(grid("2,90", 5, 1, 60, []), null);
});
import { transport } from "./src/evaluation.ts";
import pilot from "../results/paired-arbon.json" with { type: "json" };
test("Wasserstein metrics distinguish time shifts, scaling and empty traffic", () => {
  assert.deepEqual(transport([2, 0, 0], [0, 0, 2], 5), {
    timing: 10,
    counts: 0,
  });
  assert.deepEqual(transport([2, 0], [4, 0], 5), { timing: 0, counts: 1 });
  assert.deepEqual(transport([0, 0], [4, 0], 5), { timing: null, counts: 2 });
});
test("browser transport matches every recorded Python replay", () => {
  for (const row of [...pilot.rows, pilot.reference]) {
    pilot.observed.forEach((x, i) =>
      assert.deepEqual(transport(x, row.volumes[i], pilot.step), {
        timing: row.timing[i],
        counts: row.counts[i],
      }),
    );
  }
});
