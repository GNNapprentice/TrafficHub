export const mean = (x: number[]) => x.reduce((a, b) => a + b, 0) / x.length;

export function paired(a: number[], b: number[]) {
  if (
    !a.length ||
    a.length !== b.length ||
    ![...a, ...b].every(Number.isFinite)
  )
    throw Error("Expected finite scores for matching cases.");
  const differences = a.map((v, i) => v - b[i]);
  const wins = differences.filter((d) => d < 0).length,
    losses = differences.filter((d) => d > 0).length;
  const n = wins + losses;
  let mass = 2 ** -n,
    tail = mass;
  for (let i = 1; i <= Math.min(wins, losses); i++) {
    mass *= (n - i + 1) / i;
    tail += mass;
  }
  const p = Math.min(1, 2 * tail);
  let state = 857;
  const draws: number[] = [];
  if (a.length >= 5) {
    for (let j = 0; j < 5000; j++) {
      let total = 0;
      for (let k = 0; k < a.length; k++) {
        state = (Math.imul(1664525, state) + 1013904223) >>> 0;
        total += differences[Math.floor((state / 4294967296) * a.length)];
      }
      draws.push(total / a.length);
    }
    draws.sort((a, b) => a - b);
  }
  return {
    meanA: mean(a),
    meanB: mean(b),
    delta: mean(differences),
    differences,
    wins,
    losses,
    ties: a.length - n,
    p,
    interval: draws.length ? [draws[124], draws[4874]] : null,
  };
}

export function grid(
  text: string,
  required: number,
  min: number,
  max: number,
  defaults: number[],
) {
  const parts = text.trim() ? text.trim().split(/[,\s]+/) : [];
  if (parts.some((v) => !/^\d+$/.test(v) || Number(v) < min || Number(v) > max))
    return null;
  return [
    ...new Set([...(!parts.length ? defaults : parts.map(Number)), required]),
  ].sort((a, b) => a - b);
}

export function transport(x: number[], y: number[], step: number) {
  if (
    !x.length ||
    x.length !== y.length ||
    !(step > 0) ||
    !Number.isFinite(step) ||
    [...x, ...y].some((v) => v < 0 || !Number.isFinite(v))
  )
    throw Error("Invalid traffic series");
  const total = (a: number[]) => a.reduce((s, v) => s + v, 0);
  const a = total(x),
    b = total(y);
  let gap = 0,
    area = 0;
  for (let i = 0; i < x.length - 1; i++) {
    gap += x[i] * b - y[i] * a;
    area += Math.abs(gap);
  }
  const sorted = (z: number[]) => z.slice().sort((u, v) => u - v);
  const target = sorted(y);
  return {
    timing: a && b ? (step * area) / (a * b) : null,
    counts: mean(sorted(x).map((v, i) => Math.abs(v - target[i]))),
  };
}
