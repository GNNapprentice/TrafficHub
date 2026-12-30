import assert from "node:assert/strict";
import test from "node:test";
import { compare, edit } from "./src/impact.ts";
const base = {
  roads: [
    [0, 1, 10],
    [1, 0, 10],
    [1, 2, 10],
    [2, 1, 10],
    [2, 3, 10],
    [3, 2, 10],
  ],
};
test("closing one direction aligns subsequent links by endpoints", () => {
  const changed = edit(base, [0, 1], false, false, 0);
  const rows = compare(base, changed, [[3, 1, 2, 0, 1, 1]], [[1, 4, 0, 1, 1]]);
  assert.deepEqual(
    rows.map((r) => r.delta[0]),
    [-1, -3, 2, 0, 0, 0, 0],
  );
  assert.equal(rows[2].key, "1 → 2");
  assert.equal(edit(base, [0, 1], false, true, 0).roads.length, 4);
  assert.equal(base.roads.length, 6);
});
test("new bridge appears from zero and respects speed units", () => {
  const changed = edit(base, [0, 3], true, true, 36);
  assert.deepEqual(changed.roads.slice(-2), [
    [0, 3, 10],
    [3, 0, 10],
  ]);
  const zero = Array(6).fill(0);
  const rows = compare(
    base,
    changed,
    [zero, zero],
    [
      [...zero, 4, 0],
      [...zero, 2, 0],
    ],
  );
  assert.equal(rows[1].impact, 3);
  assert.deepEqual(rows[1].a, [0, 0]);
  assert.throws(() => edit(base, [0, 1], true, true, 50));
  assert.throws(() => edit(base, [0, 3], false, true, 50));
});
import { braess } from "./src/impact.ts";
test("shortcut can hurt or help depending on demand", () => {
  assert.deepEqual(braess(4000), {
    before: 65,
    after: 80,
    outer: 0,
    shortcut: 4000,
  });
  assert.equal(braess(2000).after, 40);
  assert.equal(braess(6000).shortcut, 3000);
  assert.equal(braess(10000).after, 95);
});

import { adjustRoad } from "./src/impact.ts";
test("speed and lane edits preserve the baseline and reverse direction", () => {
  const widened = adjustRoad(base, [0, 1], true, "Set lanes", 3);
  assert.deepEqual(widened.lanes, { "0:1": 3, "1:0": 3 });
  const slow = adjustRoad(widened, [0, 1], false, "Speed limit", 18);
  assert.equal(slow.roads[0][2], 5);
  assert.equal(slow.roads[1][2], 10);
  assert.equal(base.roads[0][2], 10);
  assert.equal(base.lanes, undefined);
  assert.throws(() => adjustRoad(base, [0, 1], true, "Set lanes", 1.2));
  assert.throws(() => adjustRoad(base, [0, 3], true, "Speed limit", 30));
});
