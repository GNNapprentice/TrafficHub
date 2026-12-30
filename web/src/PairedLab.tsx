import { useState } from "react";
import { paired, mean, transport } from "./evaluation";
export function download(blob: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
type Metric = "joint" | "cases" | "spatial" | "timing" | "counts";
const names = {
  joint: "Joint W₁",
  spatial: "Road W₁",
  cases: "Replay MAE",
  timing: "Timing W₁",
  counts: "Count W₁",
};
const units = {
  joint: "metres",
  spatial: "metres",
  cases: "vehicles per link per five-second snapshot",
  timing: "seconds",
  counts: "vehicles on monitored links",
};
function TransportView({
  observed,
  volumes,
  step,
  mode,
}: {
  observed: number[][];
  volumes: number[][];
  step: number;
  mode: Metric;
}) {
  const [index, select] = useState(0);
  const x = observed[index],
    y = volumes[index];
  const distance = transport(x, y, step);
  const timing = mode !== "counts";
  function curve(values: number[]) {
    if (!timing) return values.slice().sort((a, b) => a - b);
    const total = values.reduce((a, b) => a + b, 0);
    let acc = 0;
    return values.map((v) => (acc += v) / (total || 1));
  }
  const a = curve(x),
    b = curve(y);
  const max = timing ? 1 : Math.max(1, ...a, ...b);
  const n = timing ? a.length - 1 : a.length;
  const dx = 540 / Math.max(n, 1);
  const vertical = (v: number) => 150 - (132 * v) / max;
  const path = (arr: number[]) =>
    "M40 150" +
    arr
      .slice(0, n)
      .map((v) => " V" + vertical(v) + " h" + dx)
      .join("") +
    (timing ? " V18" : "");
  const value = timing ? distance.timing : distance.counts;
  return (
    <section className="transportPlot">
      <div className="bar">
        <b>
          {timing ? "Cumulative occupancy" : "Sorted snapshot counts"} ·{" "}
          {value == null
            ? "undefined"
            : value.toFixed(3) + (timing ? " s" : " vehicles")}
        </b>
        <select
          aria-label="Transport example"
          value={index}
          onChange={(e) => select(+e.target.value)}
        >
          {observed.map((_, i) => (
            <option key={i} value={i}>
              Case {i + 1}
            </option>
          ))}
        </select>
      </div>
      {value != null && (
        <svg
          role="img"
          aria-label="Shaded area between observed and candidate curves"
          viewBox="0 0 608 183"
        >
          {[0, 0.5, 1].map((t) => (
            <g key={t}>
              <path stroke="#d8deda" d={"M40 " + vertical(t * max) + "h540"} />
              <text
                fill="#56635c"
                x="34"
                y={vertical(t * max) + 4}
                textAnchor="end"
                fontSize="11"
              >
                {Number((t * max).toFixed(1))}
              </text>
            </g>
          ))}
          {a.slice(0, n).map((v, i) => (
            <rect
              key={i}
              x={40 + i * dx}
              width={dx}
              y={vertical(Math.max(v, b[i]))}
              height={(Math.abs(v - b[i]) * 132) / max}
              fill="#edbc81"
            />
          ))}
          {[a, b].map((v, k) => (
            <path
              key={k}
              d={path(v)}
              stroke={k ? "#b14b25" : "#146e61"}
              strokeWidth="2"
              fill="none"
            />
          ))}
          {[0, 0.5, 1].map((t) => (
            <text
              key={t}
              x={40 + t * 540}
              y={172}
              fontSize="12"
              textAnchor="middle"
            >
              {timing ? (1 + t * n) * step + "s" : 100 * t + "%"}
            </text>
          ))}
        </svg>
      )}
      {value == null ? (
        <p>Timing requires positive occupancy in both runs.</p>
      ) : (
        <p>
          <b style={{ color: "#146e61" }}>Observed</b> ·{" "}
          <b style={{ color: "#b14b25" }}>Candidate</b> · The shaded area gives
          W₁ for this case.{" "}
          {timing
            ? "Each curve accumulates its own fraction of total observed vehicle counts. A pure time shift of 10 seconds costs 10 seconds. Scaling the entire series leaves this distance unchanged."
            : "Equal percentiles are paired after sorting counts. Moving the peak to another time leaves this distance unchanged."}
        </p>
      )}
      <p>
        Both metrics pool monitored links. Use replay MAE to detect traffic on
        the wrong road.
      </p>
    </section>
  );
}

type Layout = { points: number[][]; roads: number[][] };
type Spatial = {
  joint?: (number | null)[];
  occupancy?: number[][];
  spatial?: (number | null)[];
};
function RoadView({
  layout,
  edges,
  actual,
  trial,
}: {
  layout: Layout;
  edges: number[];
  actual: number[][];
  trial: TrialRow;
}) {
  const [i, choose] = useState(0);
  const [focus, highlight] = useState<number | null>(null);
  const x = actual[i],
    y = trial.occupancy![i],
    distance = trial.spatial![i];
  const total = (a: number[]) => a.reduce((s, v) => s + v, 0);
  const X = total(x),
    Y = total(y);
  const diff = x.map((v, k) => 100 * (y[k] / (Y || 1) - v / (X || 1)));
  const peak = Math.max(...diff.map(Math.abs));
  const selected = focus ?? diff.findIndex((v) => Math.abs(v) === peak);
  const { points, roads } = layout;
  const xs = points.map((p) => p[0]),
    ys = points.map((p) => p[1]);
  const left = Math.min(...xs),
    top = Math.max(...ys);
  const scale = Math.min(
    600 / (Math.max(...xs) - left),
    320 / (top - Math.min(...ys)),
  );
  const coords = points.map(([u, v]) => [
    20 + (u - left) * scale,
    20 + (top - v) * scale,
  ]);
  function line([a, b]: number[], offset: number) {
    const [u, v] = coords[a],
      [s, t] = coords[b];
    const f = offset / Math.hypot(s - u, t - v);
    return (
      "M" +
      (u + (t - v) * f) +
      " " +
      (v - (s - u) * f) +
      " l" +
      (s - u) +
      " " +
      (t - v)
    );
  }
  function description(k: number) {
    const [a, b] = roads[edges[k]];
    return (
      a +
      " → " +
      b +
      " · " +
      (diff[k] > 0 ? "+" : "") +
      diff[k].toFixed(3) +
      " percentage points"
    );
  }
  return (
    <section className="transportPlot">
      <div className="bar">
        <b>
          Road W₁ ·{" "}
          {distance == null ? "undefined" : distance.toFixed(2) + " m"}
        </b>
        <select
          aria-label="Road example"
          value={i}
          onChange={(e) => {
            choose(+e.target.value);
            highlight(null);
          }}
        >
          {actual.map((_, j) => (
            <option key={j} value={j}>
              Case {j + 1}
            </option>
          ))}
        </select>
      </div>
      {distance == null ? (
        <p>
          Requires positive occupancy and a feasible path for every transfer.
        </p>
      ) : (
        <>
          <svg
            viewBox="0 0 640 360"
            role="img"
            aria-label="Candidate minus observed occupancy share by road"
            style={{ background: "#f6f8f7", borderRadius: 10 }}
          >
            <path
              d={roads.map((r) => line(r, 0)).join(" ")}
              fill="none"
              stroke="#d7dedc"
              strokeWidth="1.4"
            />
            {edges.map((e, k) => (
              <path
                key={e}
                d={line(roads[e], 2)}
                stroke={
                  diff[k] === 0
                    ? "#a5b6b1"
                    : diff[k] > 0
                      ? "#b14b25"
                      : "#146e61"
                }
                strokeWidth={1 + (3 * Math.abs(diff[k])) / (peak || 1)}
                onMouseEnter={() => highlight(k)}
                onClick={() => highlight(k)}
              >
                <title>{description(k)}</title>
              </path>
            ))}
            <path
              d={line(roads[edges[selected]], 2)}
              stroke="#142032"
              strokeWidth="5"
              pointerEvents="none"
            />
          </svg>
          <p>
            <b style={{ color: "#146e61" }}>Below observed share</b> ·{" "}
            <b style={{ color: "#b14b25" }}>Above observed share</b> · Width
            shows the size of the gap.
          </p>
          <label>
            Inspect directed road
            <select
              value={selected}
              onChange={(e) => highlight(+e.target.value)}
            >
              {edges.map((e, k) => (
                <option key={e} value={k}>
                  {description(k)}
                </option>
              ))}
            </select>
          </label>
          <p>
            Observed {((100 * x[selected]) / X).toFixed(3)}% · Candidate{" "}
            {((100 * y[selected]) / Y).toFixed(3)}% of occupancy across all
            snapshots. The selected road is black.
          </p>
        </>
      )}
      <p>
        Road W₁ measures the minimum average distance needed to redistribute
        occupancy between link midpoints via junctions. Travel is symmetric for
        scoring. Timing and total volume are assessed separately.
      </p>
    </section>
  );
}

type TrialRow = Spatial & {
  volumes: number[][];
  model: string;
  size: number;
  step: number;
  cases: number[];
  od: number;
};
function JointView({
  trial,
  observed,
  step,
  price,
}: {
  trial: TrialRow;
  observed: number[][];
  step: number;
  price: number;
}) {
  const [i, select] = useState(0);
  const [rate, change] = useState(price);
  const score = trial.joint?.[i];
  const road = trial.spatial?.[i];
  const timing = transport(observed[i], trial.volumes[i], step).timing;
  const parts =
    score == null || road == null || timing == null
      ? null
      : [road, price * timing, Math.max(0, score - road - price * timing)];
  const colors = ["#106e64", "#3973ad", "#b4532a"];
  return (
    <section className="transportPlot">
      <div className="bar">
        <b>
          Joint W₁ · {score == null ? "unavailable" : score.toFixed(2) + " m"}
        </b>
        <select
          aria-label="Joint example"
          value={i}
          onChange={(e) => select(+e.target.value)}
        >
          {observed.map((_, j) => (
            <option key={j} value={j}>
              Case {j + 1}
            </option>
          ))}
        </select>
      </div>
      {parts && score != null ? (
        <>
          <div
            style={{
              display: "flex",
              height: 16,
              borderRadius: 4,
              overflow: "hidden",
              margin: "16px 0 10px",
              background: "#edf0ef",
            }}
          >
            {parts.map((v, k) => (
              <span
                key={k}
                style={{
                  width: (100 * v) / (score || 1) + "%",
                  background: colors[k],
                }}
              />
            ))}
          </div>
          <div
            style={{ display: "flex", flexWrap: "wrap", gap: 14, fontSize: 13 }}
          >
            {parts.map((v, k) => (
              <b key={k} style={{ color: colors[k] }}>
                {["Road minimum", "Time minimum", "Gap"][k]} · {v.toFixed(2)} m
              </b>
            ))}
          </div>
          <p>
            Each second of mismatch costs {price} m. The first two terms
            minimize distance and timing separately. The gap is the extra cost
            of matching both with one transport plan.
          </p>
        </>
      ) : (
        <p>
          Scoring requires traffic in both runs, feasible paths and at most
          500,000 residual pairs.
        </p>
      )}
      <details>
        <summary>Try a two-road swap</summary>
        <p>
          Two roads are 80 m apart. At 0 s the observation is on A and the
          replay on B. At 10 s they swap. Both marginal distances are zero.
        </p>
        <label>
          Example only · {rate} m/s
          <input
            type="range"
            min="1"
            max="15"
            step="0.5"
            value={rate}
            onChange={(e) => change(+e.target.value)}
          />
        </label>
        <svg
          viewBox="0 0 460 122"
          role="img"
          aria-label="Optimal matching of two swapped road observations"
        >
          {["A · 0 s", "B · 10 s", "B · 0 s", "A · 10 s"].map((s, k) => (
            <text
              key={s}
              x={k < 2 ? 10 : 380}
              y={k % 2 ? 97 : 34}
              fill="#223b39"
              fontSize={14}
            >
              {s}
            </text>
          ))}
          {[0, 1].map((k) => (
            <line
              key={k}
              x1="84"
              y1={29 + 63 * k}
              x2="366"
              y2={29 + 63 * (rate < 8 ? 1 - k : k)}
              stroke={rate < 8 ? colors[1] : colors[0]}
              strokeWidth="3"
            />
          ))}
        </svg>
        <b>
          min(80, 10 × {rate}) = {Math.min(80, 10 * rate)} m
        </b>{" "}
        ·{" "}
        {rate === 8
          ? "Both plans tie."
          : rate < 8
            ? "Match on the same road across time."
            : "Match at the same time across roads."}
      </details>
    </section>
  );
}

export function PairedLab({
  timePrice,
  rows: input,
  layout,
  edges,
  occupancy,
  control: baseline,
  observed,
  reference,
  step,
  seeds,
  recorded = false,
  initialMetric = "cases",
}: {
  timePrice?: number;
  rows: TrialRow[];
  layout?: Layout;
  edges?: number[];
  occupancy?: number[][];
  observed: number[][];
  reference: Spatial & { volumes: number[][] };
  step: number;
  control: number[];
  seeds: number[];
  recorded?: boolean;
  initialMetric?: Metric;
}) {
  const [metric, setMetric] = useState<Metric>(initialMetric);
  const available =
    layout &&
    edges &&
    occupancy &&
    reference.spatial &&
    input.every((r) => r.spatial && r.occupancy);
  function measure(
    { volumes: series, spatial, joint }: Spatial & { volumes: number[][] },
    cases: number[],
  ) {
    if (metric === "joint") return cases.map((_, i) => joint?.[i] ?? NaN);
    if (metric === "spatial") return cases.map((_, i) => spatial?.[i] ?? NaN);
    if (metric === "cases") return cases;
    return series.map((v, i) => transport(observed[i], v, step)[metric] ?? NaN);
  }
  const rows = input.map((r) => ({ ...r, cases: measure(r, r.cases) }));
  const control = measure(reference, baseline);
  const main = rows.findIndex(
    (r) => r.model === "ST-GNN" && r.size === 32 && r.step === 13,
  );
  const initial =
    recorded && main >= 0
      ? main
      : rows.map((r) => r.model).lastIndexOf("ST-GNN");
  const start = initial < 0 ? rows.length - 1 : initial;
  const [a, A] = useState(start),
    [b, B] = useState(
      rows.findIndex(
        (r) =>
          r.model === "Ridge" &&
          r.size === rows[start].size &&
          r.step === rows[start].step,
      ),
    );
  const row = rows[a],
    ref = rows[b];
  const label = (v?: TrialRow) =>
    v ? v.model + " · n=" + v.size + " · " + v.step + "s" : "True OD rerun";
  const rival = ref?.cases ?? control;
  const valid = row.cases
    .map((_, i) => i)
    .filter((i) => Number.isFinite(row.cases[i]) && Number.isFinite(rival[i]));
  const selected = (xs: number[]) => valid.map((i) => xs[i]);
  const stats = valid.length
    ? paired(selected(row.cases), selected(rival))
    : null;
  const signed = (n: number) => (n > 0 ? "+" : "") + n.toFixed(5);
  const extent = Math.max(...(stats?.differences ?? []).map(Math.abs), 0.00001);
  const fitted = rows.filter((v) => v.model === row.model);
  const steps = [...new Set(fitted.map((v) => v.step))];
  const sizes = [...new Set(fitted.map((v) => v.size))];
  const scores = fitted.map((v) => mean(v.cases)).filter(Number.isFinite);
  const maximum = Math.max(...scores),
    minimum = Math.min(...scores);
  function chooseCell(i: number) {
    if (ref && ref.size === row.size && ref.step === row.step) {
      const j = rows.findIndex(
        (r) =>
          r.model === ref.model &&
          r.step === rows[i].step &&
          r.size === rows[i].size,
      );
      if (j >= 0) B(j);
    }
    A(i);
  }
  return (
    <article className="pairLab">
      <div className="bar">
        <div>
          <small className="eyebrow">
            {recorded
              ? "ARBON / MORNING PEAK · SEED 857"
              : "CURRENT STUDY / PAIRED EVALUATION"}
          </small>
          <h3>Does the replay improve?</h3>
        </div>
        <button
          disabled={!stats}
          onClick={() =>
            download(
              new Blob([
                JSON.stringify(
                  {
                    candidate: label(row),
                    reference: label(ref),
                    metric: names[metric],
                    unit: units[metric],
                    timePrice: metric === "joint" ? timePrice : undefined,
                    seeds: selected(seeds),
                    candidateScores: selected(row.cases),
                    referenceScores: selected(rival),
                    stats,
                  },
                  null,
                  2,
                ),
              ]),
              "paired-replay.json",
            )
          }
        >
          Export comparison
        </button>
      </div>
      <label>
        Evaluation metric
        <select
          value={metric}
          onChange={(e) => setMetric(e.target.value as Metric)}
        >
          <option value="cases">Replay MAE</option>
          <option value="joint" disabled={!timePrice}>
            Wasserstein · road × time (m){!timePrice && " · rerun required"}
          </option>
          <option value="spatial" disabled={!available}>
            Wasserstein · roads (m){!available && " · rerun required"}
          </option>
          <option value="timing">Wasserstein · timing (s)</option>
          <option value="counts">Wasserstein · counts (vehicles)</option>
        </select>
      </label>
      <div className="pairSelect">
        {["Candidate", "Reference"].map((title, k) => (
          <label key={title}>
            {title}
            <select
              value={k ? b : a}
              onChange={(e) => (k ? B(+e.target.value) : A(+e.target.value))}
            >
              {k === 1 && <option value={-1}>True OD rerun</option>}
              {rows.map((v, i) => (
                <option key={i} value={i}>
                  {label(v)}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      {metric !== "cases" && (
        <>
          {" "}
          {metric === "joint" && timePrice ? (
            <JointView
              trial={row}
              observed={observed}
              step={step}
              price={timePrice}
            />
          ) : metric === "spatial" ? (
            available && (
              <RoadView
                key={a}
                layout={layout!}
                edges={edges!}
                actual={occupancy!}
                trial={row}
              />
            )
          ) : (
            <TransportView
              observed={observed}
              volumes={row.volumes}
              step={step}
              mode={metric}
            />
          )}
          <div className="transportScores">
            <table className="scores">
              <caption>
                Mean errors · n={row.size} · {row.step}s inputs · lower is
                better
              </caption>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Link MAE</th>
                  <th>Timing W₁ (s)</th>
                  <th>Count W₁ (veh)</th>
                  {available && <th>Road W₁ (m)</th>}
                  {timePrice && <th>Joint W₁ (m)</th>}
                </tr>
              </thead>
              <tbody>
                {input
                  .filter((r) => r.size === row.size && r.step === row.step)
                  .map((r) => {
                    const scores = r.volumes.map((v, i) =>
                      transport(observed[i], v, step),
                    );
                    const times = scores.flatMap((s) =>
                      s.timing == null ? [] : [s.timing],
                    );
                    return (
                      <tr key={r.model} aria-current={r.model === row.model}>
                        <th>{r.model}</th>
                        <td>{mean(r.cases).toFixed(5)}</td>
                        <td>
                          {times.length ? mean(times).toFixed(5) : "—"}
                          {times.length !== scores.length &&
                            " (" + times.length + "/" + scores.length + ")"}
                        </td>
                        <td>{mean(scores.map((s) => s.counts)).toFixed(5)}</td>
                        {available && (
                          <td>
                            {r.spatial!.every((v) => v != null)
                              ? mean(r.spatial as number[]).toFixed(2)
                              : "—"}
                          </td>
                        )}
                        {timePrice && (
                          <td>
                            {r.joint?.every((v) => v != null)
                              ? mean(r.joint as number[]).toFixed(2)
                              : "—"}
                          </td>
                        )}{" "}
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </>
      )}
      {valid.length < row.cases.length && (
        <p>
          {row.cases.length - valid.length} cases excluded from the paired
          comparison because the distance is unavailable. Grid cells with
          missing scores show a dash.
        </p>
      )}
      {stats && (
        <>
          <div className="pairStats">
            <div>
              {names[metric]} · A / B
              <b>
                {stats.meanA.toFixed(5)} / {stats.meanB.toFixed(5)}
              </b>
            </div>
            <div>
              Mean difference · A − B<b>{signed(stats.delta)}</b>
            </div>
            <div>
              95% paired bootstrap
              <b>
                {stats.interval
                  ? stats.interval.map(signed).join(" to ")
                  : "Fewer than 5 cases"}
              </b>
            </div>
          </div>
          <p>
            Each bar is one held-out simulation. Negative differences favor the
            candidate. Units are {units[metric]}.
          </p>
          <div
            className="caseBars"
            style={{
              gridTemplateColumns:
                "repeat(" + stats.differences.length + ", minmax(18px,1fr))",
            }}
          >
            {stats.differences.map((d, i) => (
              <div
                key={i}
                title={
                  "Case " +
                  (valid[i] + 1) +
                  " · seed " +
                  seeds[valid[i]] +
                  " · " +
                  signed(d)
                }
              >
                <i
                  style={{
                    height: Math.max(1, (Math.abs(d) / extent) * 52),
                    top: d < 0 ? 56 : 56 - Math.max(1, (d / extent) * 52),
                    background:
                      d === 0 ? "#888" : d < 0 ? "#157467" : "#bb421f",
                  }}
                />
                <span>{valid[i] + 1}</span>
              </div>
            ))}
          </div>
          <p>
            <b>
              {stats.wins} wins · {stats.losses} losses · {stats.ties} ties
            </b>{" "}
            · two-sided exact sign test{" "}
            {stats.wins + stats.losses
              ? "p = " + stats.p.toPrecision(3)
              : "has no non-tied cases"}
          </p>
          <details>
            <summary>How to read the evidence</summary>
            <p>
              Each case uses identical observed traffic and the same replay seed
              for both estimates. The 95% percentile interval resamples whole
              pairs 5,000 times. It describes case uncertainty for these fixed
              fits. The sign test excludes ties and asks whether either fit wins
              more often than chance. It does not test the mean difference.
              Small samples and exploring many comparisons limit inference.
            </p>
            <table className="scores">
              <thead>
                <tr>
                  <th>Seed</th>
                  <th>A</th>
                  <th>B</th>
                  <th>Δ</th>
                </tr>
              </thead>
              <tbody>
                {stats.differences.map((d, i) => (
                  <tr key={i}>
                    <th>{seeds[valid[i]]}</th>
                    <td>{row.cases[valid[i]].toFixed(5)}</td>
                    <td>{rival[valid[i]].toFixed(5)}</td>
                    <td>{signed(d)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </>
      )}
      <h3>
        {row.model} · {names[metric]}
      </h3>
      <p>
        Choose a cell to change the candidate. A matched reference follows the
        selection. Darker cells indicate lower error.
      </p>
      <div className="gridScroll">
        <table>
          <thead>
            <tr>
              <th>Train ↓</th>
              {steps.map((t) => (
                <th key={t}>{t}s</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sizes.map((n) => (
              <tr key={n}>
                <th>n = {n}</th>
                {steps.map((t) => {
                  const idx = rows.findIndex(
                    (r) =>
                      r.model === row.model && r.size === n && r.step === t,
                  );
                  if (idx < 0) return <td key={t}>—</td>;
                  const value = mean(rows[idx].cases);
                  if (!Number.isFinite(value)) return <td key={t}>—</td>;
                  const ratio =
                    (maximum - value) / Math.max(maximum - minimum, 1e-10);
                  return (
                    <td key={t}>
                      <button
                        aria-pressed={idx === a}
                        onClick={() => chooseCell(idx)}
                        style={{
                          background:
                            "rgba(12,102,87," + (0.06 + ratio * 0.92) + ")",
                          color: ratio > 0.55 ? "white" : "#122b25",
                        }}
                      >
                        {value.toFixed(4)}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        OD MAE for this selection · {row.od.toFixed(3)}{" "}
        {ref ? "vs " + ref.od.toFixed(3) : "vs 0"} trips per pair.
      </p>
    </article>
  );
}
