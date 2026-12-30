export type Net = {
  points: number[][];
  roads: number[][];
  zones: number[];
  source: string;
  lanes?: Record<string, number>;
  signals?: number[];
  bounds: number[] | null;
};
export const roadKey = ([a, b]: number[]) => a + " → " + b;
export function edit(
  net: Net,
  pair: number[],
  bridge: boolean,
  both: boolean,
  speed: number,
) {
  const [a, b] = pair;
  if (pair.length !== 2 || a === b)
    throw Error("Choose two distinct junctions.");
  const links = both
    ? [
        [a, b],
        [b, a],
      ]
    : [[a, b]];
  const matches = (road: number[]) =>
    links.some((link) => roadKey(link) === roadKey(road));
  const existing = net.roads.filter(matches);
  if (bridge && existing.length)
    throw Error("A selected direction already exists. Choose another span.");
  if (!bridge && !existing.length)
    throw Error(
      "No road in this direction. Select adjacent junctions or reverse the order.",
    );
  if (bridge && !(speed >= 4 && speed <= 216))
    throw Error("Choose a speed between 4 and 216 km/h.");
  const roads = bridge
    ? [...net.roads, ...links.map((link) => [...link, speed / 3.6])]
    : net.roads.filter((r) => !matches(r));
  if (roads.length < 2 || roads.length > 10000)
    throw Error("Keep between 2 and 10,000 directed links.");
  return { ...net, roads };
}
export function compare(base: Net, changed: Net, x: number[][], y: number[][]) {
  const indices = (n: Net) =>
    new Map(n.roads.map((road, i) => [roadKey(road), i]));
  const left = indices(base),
    right = indices(changed);
  const read = (frames: number[][], i?: number) =>
    frames.map((f) => (i === undefined ? 0 : f[i]));
  const total = (frames: number[][]) =>
    frames.map((f) => f.reduce((a, b) => a + b, 0));
  function series(key: string, a: number[], b: number[]) {
    const delta = b.map((v, i) => v - a[i]);
    return {
      key,
      a,
      b,
      delta,
      impact: delta.reduce((s, v) => s + Math.abs(v), 0) / a.length,
    };
  }
  const roads = Array.from(new Set([...left.keys(), ...right.keys()]), (key) =>
    series(key, read(x, left.get(key)), read(y, right.get(key))),
  );
  return [
    series("Whole network", total(x), total(y)),
    ...roads.sort((a, b) => b.impact - a.impact),
  ];
}

// Symmetric Wardrop equilibrium. Variable arcs cost flow / 100 minutes.
// The other two arcs each cost 45 minutes. The shortcut is free.
export function braess(demand: number) {
  const shortcut = Math.max(0, Math.min(demand, 9000 - demand));
  const outer = (demand - shortcut) / 2;
  const variable = (outer + shortcut) / 100;
  return {
    before: 45 + demand / 200,
    after: Math.min(2 * variable, 45 + variable),
    outer,
    shortcut,
  };
}

export function adjustRoad(
  net: Net,
  pair: number[],
  both: boolean,
  kind: string,
  value: number,
): Net {
  const [a, b] = pair;
  const match = ([u, v]: number[]) =>
    (u === a && v === b) || (both && u === b && v === a);
  const selected = net.roads.filter(match);
  if (a === b || !selected.length)
    throw Error("Pick an existing directed road.");
  if (kind === "Set lanes") {
    if (!Number.isInteger(value) || value < 1 || value > 12)
      throw Error("Use 1–12 lanes.");
    const lanes = { ...net.lanes };
    for (const [u, v] of selected) lanes[u + ":" + v] = value;
    return { ...net, lanes };
  }
  if (!(value >= 4 && value <= 216)) throw Error("Use 4–216 km/h.");
  return {
    ...net,
    roads: net.roads.map((r) => (match(r) ? [r[0], r[1], value / 3.6] : r)),
  };
}
