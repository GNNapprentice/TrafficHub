import { PairedLab, download } from "./PairedLab";
import { grid } from "./evaluation";
import arbonPair from "../../results/paired-arbon.json";
import cleanValidation from "../../results/validation-clean.json";
import velocityValidation from "../../results/validation-velocity.json";
import unequal from "../../results/unequal.json";
import matched from "../../results/cities.json";
import { ConnectionLoss, waitForReply, type Signal } from "./queue";
import transfers from "./transfer.json";
import recordedEpochs from "./epochs.json";
import benchmark from "./benchmark.json";
import arbon from "./arbon.json";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Map,
  Play,
  Pause,
  Download,
  ChartNoAxesCombined,
  ArrowRight,
  Scan,
  RotateCcw,
  Shuffle,
} from "lucide-react";
import maplibre from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import "./style.css";
import { adjustRoad, braess, edit, compare, roadKey, type Net } from "./impact";
type Config = {
  departure_alpha?: number;
  departure_beta?: number;
  segment_length?: number;
  free_headway?: number;
  gap?: number;
  headway?: number;
  concentration?: number;
  departure_percent?: number;
  trucks?: number;
  reroute?: number;
  network: Net;
  seed: number;
  horizon: number;
  cadence: number;
  demand: number;
  engine: string;
};
type ErrorScore = { mae: number; rmse: number };
type TrafficCase = ErrorScore & {
  occupancy?: number[];
  joint_w1_m?: number | null;
  spatial_w1_m?: number | null;
  volume: number[];
  timeline: number[];
  linkError?: number[];
};
type Row = {
  replay?: ErrorScore & { cases: (TrafficCase & { od: number[] })[] };
  size: number;
  model: string;
  mae: number;
  rmse: number;
  step: number;
  estimates: number[][];
  draws: number[][][] | null;
};
type Result = {
  checkpoints?: boolean;
  training?: Epoch[];
  edges: number[];
  replay?: {
    step: number;
    time_price?: number;
    links: number;
    control: ErrorScore;
    cases: {
      occupancy?: number[];
      observed: number[];
      control: TrafficCase;
      seed: number;
    }[];
  };
  rows: Row[];
  truth: number[][];
  settings: Config;
  seeds: number[];
};
let pilot = (
  window as Window & {
    pilot?: { movies?: Pack; result: Result; frames: number[][] };
  }
).pilot;
const colors = [
  "#747472",
  "#42688a",
  "#157467",
  "#cc4628",
  "#91559b",
  "#927310",
  "#264954",
];
const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const connection = (
  window as Window & { odCloud?: { url: string; key: string } }
).odCloud;
let access = "";
async function cloudFetch(path: string, options: RequestInit = {}) {
  const r = await fetch(connection!.url + path, {
    signal: AbortSignal.timeout(15000),
    ...options,
    headers: {
      "Content-Type": "application/json",
      apikey: connection!.key,
      ...(access ? { Authorization: "Bearer " + access } : {}),
      ...options.headers,
    },
  }).catch(() => {
    throw new ConnectionLoss("Cannot reach Supabase.");
  });
  if ([408, 429].includes(r.status) || r.status >= 500)
    throw new ConnectionLoss("Supabase temporarily unavailable.");
  if (!r.ok)
    throw Error(
      "Supabase denied the request. Check owner access or sign in again.",
    );
  return r.json().catch(() => {
    throw new ConnectionLoss("Incomplete Supabase response.");
  });
}
function signal(state: Signal) {
  window.dispatchEvent(new CustomEvent("worker-state", { detail: state }));
}

function WorkerStatus() {
  const [state, set] = useState<Signal | "Idle">("Idle");
  useEffect(() => {
    const receive = (e: Event) => set((e as CustomEvent<Signal>).detail);
    window.addEventListener("worker-state", receive);
    return () => window.removeEventListener("worker-state", receive);
  }, []);
  return (
    <small className="status" data-worker={state} role="status">
      Worker · {state}
    </small>
  );
}

async function remote(path: string, body?: unknown) {
  let request;
  try {
    [request] = await cloudFetch("/rest/v1/od_lab_requests?select=id", {
      method: "POST",
      headers: { Prefer: "return=representation" },
      body: JSON.stringify({ route: path, payload: body ?? null }),
    });
  } catch (e) {
    if (e instanceof ConnectionLoss) {
      signal("No reply");
      throw new ConnectionLoss(
        "Submission unconfirmed. Check the worker and library before retrying.",
      );
    }
    signal("Access error");
    throw e;
  }
  const response = await waitForReply(async () => {
    const [row] = await cloudFetch(
      "/rest/v1/od_lab_requests?id=eq." + request.id + "&select=state,response",
    );
    return row;
  }, signal);
  return path === "export"
    ? new Blob(
        [
          Uint8Array.from(atob((response as { zip: string }).zip), (c) =>
            c.charCodeAt(0),
          ),
        ],
        { type: "application/zip" },
      )
    : response;
}
function Root() {
  const [form, open] = useState(false),
    [online, connect] = useState(false),
    [error, note] = useState("");
  if (!connection) return <App />;
  return (
    <>
      <div className="account">
        <button onClick={() => (online ? location.reload() : open(!form))}>
          {online ? "Exit session" : "Owner sign in"}
        </button>
        {form && (
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              const f = new FormData(e.currentTarget);
              try {
                const session = await cloudFetch(
                  "/auth/v1/token?grant_type=password",
                  {
                    method: "POST",
                    body: JSON.stringify(Object.fromEntries(f)),
                  },
                );
                access = session.access_token;
                if (
                  !(await cloudFetch("/rest/v1/od_lab_owner?select=uid")).length
                )
                  throw Error("Owner access required.");
                pilot = undefined;
                connect(true);
                open(false);
              } catch (e) {
                access = "";
                note(String(e));
              }
            }}
          >
            <input
              type="email"
              required
              name="email"
              placeholder="Email"
              aria-label="Email"
            />
            <input
              type="password"
              required
              name="password"
              placeholder="Password"
              aria-label="Password"
            />
            <button>Connect worker</button>
            <p>{error}</p>
          </form>
        )}
      </div>
      <App key={String(online)} />
    </>
  );
}

async function api(path: string, body?: unknown) {
  if (access) return remote(path, body);
  const r = await fetch(
    "/api/" + path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-OD-Lab": "1" },
          body: JSON.stringify(body),
        },
  );
  if (!r.ok) {
    const info = await r.json().catch(() => ({}));
    throw Error(
      typeof info.detail === "string"
        ? info.detail
        : info.detail?.[0]?.msg || "Request failed. Check the local worker.",
    );
  }
  return path === "export" ? r.blob() : r.json();
}
function Crop({ apply }: { apply: (net: Net) => void }) {
  const div = useRef<HTMLDivElement>(null),
    map = useRef<maplibre.Map | null>(null);
  const [coords, set] = useState("47.513, 9.431"),
    [msg, note] = useState("Pan and zoom to frame a connected road network."),
    [busy, lock] = useState(false);
  useEffect(() => {
    try {
      const m = new maplibre.Map({
        container: div.current!,
        center: [9.431, 47.513],
        zoom: 15,
        dragRotate: false,
        pitchWithRotate: false,
        style: {
          version: 8,
          sources: {
            osm: {
              type: "raster",
              tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
              tileSize: 256,
              maxzoom: 19,
              attribution:
                '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>',
            },
          },
          layers: [{ id: "roads", type: "raster", source: "osm" }],
        },
      });
      map.current = m;
      m.touchZoomRotate.disableRotation();
      m.addControl(new maplibre.NavigationControl({ showCompass: false }));
      m.on("error", () =>
        note(
          "Map unavailable. Check network access or use the synthetic example.",
        ),
      );
      return () => m.remove();
    } catch {
      note("WebGL unavailable. Enable hardware acceleration to use the map.");
    }
  }, []);
  async function extract() {
    const m = map.current;
    if (!m) return;
    const { clientWidth: w, clientHeight: h } = div.current!;
    const a = m.unproject([0.15 * w, 0.85 * h]),
      b = m.unproject([0.85 * w, 0.15 * h]);
    if (b.lng - a.lng > 0.06 || b.lat - a.lat > 0.06)
      return note("Zoom in to less than 0.06° per side.");
    lock(true);
    note("Fetching OSM road geometry…");
    try {
      const query =
        "[out:json][timeout:20];way[highway](" +
        [a.lat, a.lng, b.lat, b.lng].join(",") +
        ");out geom;";
      const r = await fetch(
        "https://overpass-api.de/api/interpreter?data=" +
          encodeURIComponent(query),
        { signal: AbortSignal.timeout(30000) },
      );
      if (!r.ok)
        throw Error(
          "OSM extract unavailable. Try a smaller area or retry later.",
        );
      const data = await r.json();
      if (data.remark) throw Error(data.remark);
      apply(await api("crop", { bounds: [a.lng, a.lat, b.lng, b.lat], data }));
    } catch (e) {
      note(String(e));
    } finally {
      lock(false);
    }
  }
  return (
    <>
      <div className="geo" ref={div} />
      <div className="crop" />
      <div className="mapTools">
        <input
          aria-label="Latitude, longitude"
          value={coords}
          onChange={(e) => set(e.target.value)}
        />
        <button
          onClick={() => {
            const [y, x] = coords.split(",").map(Number);
            if (Math.abs(y) <= 85 && Math.abs(x) <= 180)
              map.current?.jumpTo({ center: [x, y], zoom: 15 });
            else note("Enter latitude, longitude");
          }}
        >
          Go
        </button>
        <button className="primary" disabled={busy} onClick={extract}>
          <Scan /> Extract roads
        </button>
        <small>{msg}</small>
      </div>
    </>
  );
}
function Diagram({
  onRoad,
  span,
  overlays,
  bridge,
  probe,
  net,
  frame,
  pick,
}: {
  net: Net;
  frame?: number[];
  pick?: (i: number) => void;
  onRoad?: (i: number) => void;
  span?: number[];
  overlays?: Intervention[];
  bridge?: boolean;
  probe?: string;
}) {
  const urban = net.source === "Arbon";
  const [zoom, setZoom] = useState(1),
    [center, setCenter] = useState([450, 280]),
    [focus, inspect] = useState("");
  const drag = useRef<number[] | null>(null),
    moved = useRef(false);
  const xs = net.points.map((p) => p[0]),
    ys = net.points.map((p) => p[1]);
  const scale = Math.min(
    806 / (Math.max(...xs) - Math.min(...xs) || 1),
    450 / (Math.max(...ys) - Math.min(...ys) || 1),
  );
  const pts = net.points.map(([x, y]) => [
    450 + (x - (Math.max(...xs) + Math.min(...xs)) / 2) * scale,
    280 - (y - (Math.max(...ys) + Math.min(...ys)) / 2) * scale,
  ]);
  const w = 900 / zoom,
    h = 560 / zoom;
  const tx = 450 - ((Math.max(...xs) + Math.min(...xs)) * scale) / 2,
    ty = 280 + ((Math.max(...ys) + Math.min(...ys)) * scale) / 2;
  const unit = scale * zoom > 1.5 ? 50 : 100;
  return (
    <>
      <div className="mapNav">
        <button
          aria-label="Zoom in"
          onClick={() => setZoom(Math.min(6, zoom * 1.5))}
        >
          +
        </button>
        <button
          aria-label="Zoom out"
          onClick={() => setZoom(Math.max(1, zoom / 1.5))}
        >
          −
        </button>
        <button
          aria-label="Fit network"
          onClick={() => {
            setZoom(1);
            setCenter([450, 280]);
          }}
        >
          <Scan />
        </button>
      </div>
      <div className="readout">{focus}</div>
      <svg
        className="diagram"
        onLostPointerCapture={() => (drag.current = null)}
        onPointerDown={(e) => {
          moved.current = false;
          drag.current = [e.clientX, e.clientY, ...center];
        }}
        onPointerMove={(e) => {
          if (!drag.current) return;
          const [x, y, cx, cy] = drag.current;
          const dx = x - e.clientX,
            dy = y - e.clientY;
          if (Math.hypot(dx, dy) > 4) {
            moved.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            const k = Math.min(
              e.currentTarget.clientWidth / w,
              e.currentTarget.clientHeight / h,
            );
            setCenter([
              Math.min(900, Math.max(0, cx + dx / k)),
              Math.min(560, Math.max(0, cy + dy / k)),
            ]);
          }
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        onPointerLeave={() => {
          drag.current = null;
          inspect("");
        }}
        viewBox={[center[0] - w / 2, center[1] - h / 2, w, h].join(" ")}
        aria-label="Directed network"
      >
        {urban && (
          <g
            pointerEvents="none"
            transform={`translate(${tx} ${ty}) scale(${scale} ${-scale})`}
          >
            <path d={arbon.coast} fill="#c7dee4" />
            <path
              d={arbon.buildings}
              fill="#d9d7ce"
              stroke="#c9c6bc"
              strokeWidth=".65"
            />
            <path d={arbon.streets} fill="none" stroke="#fff" strokeWidth="6" />
            <path
              d={arbon.rails}
              fill="none"
              stroke="#a0988d"
              strokeDasharray="7 3"
              strokeWidth="2"
            />
          </g>
        )}
        {net.roads.map(([a, b], i) => {
          const [x, y] = pts[a],
            [u, v] = pts[b],
            n = frame?.[i] || 0,
            dist = Math.hypot(u - x, v - y) || 1;
          const offset = urban ? 1.05 : 2;
          const dx = ((y - v) / dist) * offset,
            dy = ((u - x) / dist) * offset;
          return (
            <g
              key={i}
              onPointerEnter={() =>
                inspect(
                  `Link ${i}   ·   ${a} → ${b}   ·   ${Math.round(net.roads[i][2] * 3.6)} km/h` +
                    (frame ? `   ·   ${n} vehicles` : ""),
                )
              }
              onClick={() => !moved.current && onRoad?.(i)}
              style={{ cursor: onRoad ? "pointer" : undefined }}
              transform={"translate(" + dx + " " + dy + ")"}
            >
              <title>
                {"Link " +
                  i +
                  " · " +
                  a +
                  " → " +
                  b +
                  (frame ? " · " + n + " vehicles" : "")}
              </title>
              <path
                d={"M" + x + " " + y + "L" + u + " " + v}
                stroke={
                  n
                    ? n >= 4
                      ? "#d63715"
                      : "#008b78"
                    : frame
                      ? "#9a9f99"
                      : "#424743"
                }
                strokeLinecap="round"
                strokeWidth={n ? 3.6 : urban ? 1 : 1.65}
              />
              {onRoad && (
                <path
                  d={`M${x} ${y}L${u} ${v}`}
                  stroke="transparent"
                  strokeWidth={offset * 2}
                />
              )}
              {dist * zoom > 34 && (
                <path
                  d="M-2 -1.5 L1 0 L-2 1.5"
                  fill="none"
                  stroke={n ? "white" : "#555955"}
                  transform={
                    "translate(" +
                    (x + u) / 2 +
                    " " +
                    (y + v) / 2 +
                    ") rotate(" +
                    (Math.atan2(v - y, u - x) * 180) / Math.PI +
                    ")"
                  }
                />
              )}
            </g>
          );
        })}
        {overlays?.map(({ pair: [a, b], kind }, i) => (
          <line
            key={i}
            pointerEvents="none"
            x1={pts[a][0]}
            y1={pts[a][1]}
            x2={pts[b][0]}
            y2={pts[b][1]}
            stroke={
              kind === "Incident"
                ? "#bc7500"
                : kind === "Build bridge"
                  ? "#008b78"
                  : "#d33d20"
            }
            strokeWidth={5 / Math.sqrt(zoom)}
            strokeDasharray="8 3"
          />
        ))}
        {[probe, span?.length === 2 ? roadKey(span) : undefined].map(
          (key, i) => {
            if (!key) return null;
            const [a, b] = key.split(" → ").map(Number);
            return (
              <line
                pointerEvents="none"
                key={i}
                x1={pts[a][0]}
                y1={pts[a][1]}
                x2={pts[b][0]}
                y2={pts[b][1]}
                stroke={i ? (bridge ? "#008b78" : "#d33d20") : "#3753be"}
                strokeWidth={(i ? 5 : 9) / Math.sqrt(zoom)}
                strokeDasharray={i ? "8 3" : undefined}
              />
            );
          },
        )}
        {pts
          .map((_, i) => i)
          .sort(
            (a, b) =>
              Number(net.zones.includes(a)) - Number(net.zones.includes(b)),
          )
          .map((i) => {
            const [x, y] = pts[i];
            const z = net.zones.indexOf(i);
            return (
              <g
                key={i}
                onPointerEnter={() => inspect("Junction " + i)}
                onClick={() => !moved.current && pick?.(i)}
                style={{ cursor: pick ? "pointer" : "default" }}
              >
                <title>{"Junction " + i}</title>
                {span?.includes(i) && (
                  <circle
                    cx={x}
                    cy={y}
                    r={19 / Math.sqrt(zoom)}
                    fill="none"
                    stroke="#3753be"
                    strokeWidth={3 / Math.sqrt(zoom)}
                  />
                )}
                <circle
                  cx={x}
                  cy={y}
                  r={
                    z < 0
                      ? net.points.length > 100
                        ? 1.6
                        : 5
                      : 15 / Math.sqrt(zoom)
                  }
                  fill={z < 0 ? "#fff" : "#d33d20"}
                  strokeWidth={z < 0 ? 1 : 2 / Math.sqrt(zoom)}
                  stroke={z < 0 ? "#464844" : "#fff"}
                />
                {z >= 0 && (
                  <text
                    x={x}
                    y={y + 4 / Math.sqrt(zoom)}
                    fontSize={13 / Math.sqrt(zoom)}
                    textAnchor="middle"
                    fontWeight="700"
                    fill="#fff"
                  >
                    {letters[z]}
                  </text>
                )}
              </g>
            );
          })}
      </svg>
      <svg className="scale" viewBox="0 0 900 560" aria-hidden="true">
        <path
          d={`M24 522v5h${unit * scale * zoom}v-5`}
          stroke="currentColor"
          fill="none"
          strokeWidth="2"
        />
        <text x="24" y="516" fontSize="12">
          {unit} m
        </text>
      </svg>
      {net.bounds && (
        <a className="credit" href="https://www.openstreetmap.org/copyright">
          © OpenStreetMap contributors
        </a>
      )}
    </>
  );
}
function Matrix({
  data,
  title,
  diff = false,
  max,
}: {
  data: number[];
  title: string;
  diff?: boolean;
  max: number;
}) {
  let k = 0;
  const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".slice(
    0,
    Math.ceil(Math.sqrt(data.length)),
  );
  return (
    <div className="matrix" style={{ overflowX: "auto", minWidth: 0 }}>
      <h3>{title}</h3>
      <div
        className="cells"
        style={{
          gridTemplateColumns: `repeat(${letters.length + 1},minmax(29px,1fr))`,
        }}
      >
        <small>O/D</small>
        {[...letters].map((c) => (
          <small key={c}>{c}</small>
        ))}
        {[...letters].map((c, i) => (
          <div style={{ display: "contents" }} key={i}>
            <small>{c}</small>
            {[...letters].map((d, j) => {
              if (i === j) return <span key={j}>–</span>;
              const v = data[k++];
              return (
                <span
                  key={j}
                  style={{
                    background:
                      "rgba(" +
                      (diff && v < 0
                        ? "74,139,206"
                        : diff
                          ? "255,114,54"
                          : "64,154,145") +
                      "," +
                      (0.06 + Math.min(1, Math.abs(v) / max) * 0.58) +
                      ")",
                  }}
                >
                  {+v.toFixed(1)}
                </span>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
function ReplayChart({
  r,
  row,
  sample,
}: {
  r: Result;
  row: Row;
  sample: number;
}) {
  const [mode, select] = useState("error");
  const trial = r.replay!.cases[sample],
    pred = row.replay!.cases[sample],
    base = trial.control;
  const links = r.replay!.links,
    interval = r.replay!.step;
  const lines =
    mode === "error"
      ? [
          pred.timeline.map((v) => v / links),
          base.timeline.map((v) => v / links),
        ]
      : [pred.volume, base.volume, trial.observed];
  const palette = ["#cf4829", "#397699", "#252725"],
    names = ["Predicted OD", "True OD rerun", "Original"];
  const max = Math.max(0.001, ...lines.flat()),
    n = trial.observed.length;
  const [cursor, seek] = useState(Math.floor(n / 2));
  const t = Math.min(n - 1, cursor);
  const x = (i: number) => 50 + (600 * i) / (n - 1),
    y = (v: number) => 160 - (v / max) * 142;
  const top = pred.linkError
    ?.map((v, i) => ({ edge: r.edges[i], error: v / n }))
    .sort((a, b) => b.error - a.error)
    .slice(0, 5);
  return (
    <div className="replay">
      <div className="bar">
        <h3>
          {r.settings.engine} replay · case {sample + 1}
        </h3>
        <select
          value={mode}
          aria-label="Replay time series"
          onChange={(e) => select(e.target.value)}
        >
          <option value="error">Absolute error per link</option>
          <option value="volume">Vehicles on active links</option>
        </select>
      </div>
      <div className="replayStats">
        {[
          ["Replay MAE", pred.mae],
          ["True OD rerun", base.mae],
          ["Replay RMSE", pred.rmse],
        ].map(([label, v]) => (
          <div key={label}>
            <small>{label}</small>
            <strong>{Number(v).toFixed(4)}</strong>
          </div>
        ))}
      </div>
      <p>
        Vehicles per link across {links} active links, scored every {interval}s.
        Both reruns use seed {trial.seed}.
      </p>
      <div className="legend">
        <b>{(t + 1) * interval}s</b>
        {lines.map((l, k) => (
          <small key={k} style={{ color: palette[k] }}>
            ● {names[k]} {l[t].toFixed(mode === "error" ? 3 : 0)}
          </small>
        ))}
      </div>
      <svg
        viewBox="0 0 680 192"
        role="img"
        aria-label="Simulation replay comparison"
        onPointerMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect();
          seek(
            Math.max(
              0,
              Math.min(
                n - 1,
                Math.round(
                  ((((e.clientX - b.left) / b.width) * 680 - 50) * (n - 1)) /
                    600,
                ),
              ),
            ),
          );
        }}
      >
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <path stroke="#d7dbd6" d={`M50 ${y(f * max)}h600`} />
            <text x="0" y={y(f * max) + 4}>
              {(max * f).toFixed(mode === "error" ? 2 : 1)}
            </text>
            <text textAnchor="middle" x={50 + 600 * f} y="182">
              {(1 + Math.round((n - 1) * f)) * interval}s
            </text>
          </g>
        ))}
        {lines.map((l, k) => (
          <polyline
            key={k}
            points={l.map((v, i) => x(i) + "," + y(v)).join(" ")}
            fill="none"
            stroke={palette[k]}
            strokeWidth="1.6"
            strokeDasharray={k === 1 ? "4 3" : undefined}
          />
        ))}
        <path d={`M${x(t)} 12V160`} stroke="#888" />
        {lines.map((l, k) => (
          <circle key={k} r="3.5" fill={palette[k]} cx={x(t)} cy={y(l[t])} />
        ))}
      </svg>
      <input
        aria-label="Replay time"
        type="range"
        min="0"
        max={n - 1}
        value={t}
        onChange={(e) => seek(+e.target.value)}
      />
      {top && (
        <details>
          <summary>Five links with the largest average errors</summary>
          <dl>
            {top.map((v) => (
              <div key={v.edge}>
                <dt>
                  Link {v.edge} ·{" "}
                  {r.settings.network.roads[v.edge].slice(0, 2).join(" → ")}
                </dt>
                <dd>{v.error.toFixed(3)} vehicles</dd>
              </div>
            ))}
          </dl>
        </details>
      )}
      <p>
        Replay uses {pred.od.reduce((a, b) => a + b, 0)} whole trips. The
        reference reruns the original demand with fresh departures. Similar
        totals can hide differences between streets.
      </p>
    </div>
  );
}
type Scene = {
  bounds: number[];
  lanes: string[];
  junctions: string[];
  step: number;
  frames: number[][];
};
type Epoch = {
  batch?: number;
  rate?: number;
  compute?: string;
  model: string;
  step: number;
  size: number;
  epoch: number;
  epochs: number;
  loss: number;
};
type Pack = Record<string, string>;
async function unpack<T>(key: string): Promise<T> {
  const encoded = pilot?.movies?.[key];
  if (!encoded) throw Error("Recording unavailable for this case.");
  const bytes = encoded.startsWith("/traces/")
    ? new Uint8Array(await (await fetch(encoded)).arrayBuffer())
    : Uint8Array.from(atob(encoded), (x) => x.charCodeAt(0));
  const stream = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  return await new Response(stream).json();
}
let baseScene: Promise<Scene> | undefined;
function Streets({
  data,
  second,
  caption,
  marker = 16,
  slow = false,
  focus,
  zoom,
  center,
  move,
}: {
  data: Scene;
  second: number;
  caption: string;
  marker?: number;
  slow?: boolean;
  focus?: (p: number[]) => void;
  zoom: number;
  center: number[];
  move: (p: number[]) => void;
}) {
  const [x, y, x2, y2] = data.bounds;
  const w = (x2 - x + 30) / zoom,
    h = (y2 - y + 30) / zoom;
  const drag = useRef<number[] | null>(null);
  const viewport = useRef<SVGSVGElement>(null);
  const [size, resize] = useState([600, 400]);
  useEffect(() => {
    const svg = viewport.current;
    if (!svg) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width && height) resize([width, height]);
    });
    observer.observe(svg);
    return () => observer.disconnect();
  }, []);
  const pixels = Math.min(size[0] / w, size[1] / h);
  const magnify = Math.max(1, marker / (5.1 * pixels));
  const frame =
    data.frames[
      Math.min(
        data.frames.length - 1,
        Math.max(0, Math.floor(second / data.step) - 1),
      )
    ];
  return (
    <div className="street">
      <div>
        <b>{caption}</b>
        <small>
          {slow
            ? frame.filter((v, i) => i % 5 === 4 && v < 25).length + " slow / "
            : ""}
          {frame.length / 5} vehicles
        </small>
      </div>
      <svg
        ref={viewport}
        aria-label={caption + " vehicle positions"}
        onDoubleClick={(e) => {
          const svg = e.currentTarget,
            m = svg.getScreenCTM();
          if (!m) return;
          const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(
            m.inverse(),
          );
          focus?.([
            Math.max(x, Math.min(x2, p.x)),
            Math.max(y, Math.min(y2, -p.y)),
          ]);
        }}
        role="img"
        viewBox={[center[0] - w / 2, -center[1] - h / 2, w, h].join(" ")}
        onPointerDown={(e) => {
          drag.current = [e.clientX, e.clientY, ...center];
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        onPointerMove={(e) => {
          if (drag.current) {
            const [dx, dy, cx, cy] = drag.current,
              k = Math.min(
                e.currentTarget.clientWidth / w,
                e.currentTarget.clientHeight / h,
              );
            move([
              Math.max(x, Math.min(x2, cx + (dx - e.clientX) / k)),
              Math.max(y, Math.min(y2, cy + (e.clientY - dy) / k)),
            ]);
          }
        }}
      >
        <g
          transform="scale(1,-1)"
          fill="none"
          strokeLinejoin="round"
          strokeLinecap="round"
        >
          {data.lanes.map((p, i) => (
            <polyline key={i} points={p} stroke="#444a47" strokeWidth="5.8" />
          ))}
          {data.lanes.map((p, i) => (
            <polyline
              key={i}
              points={p}
              stroke="#f0efdb"
              strokeWidth=".46"
              strokeDasharray="3 6"
            />
          ))}
          {data.junctions.map((p, i) => (
            <polygon key={i} points={p} fill="#444a47" />
          ))}
        </g>
        {Array.from({ length: frame.length / 5 }, (_, i) => {
          const [id, a, b, angle, v] = frame.slice(i * 5, i * 5 + 5);
          if (slow && v >= 25) return null;
          const shape =
            "M-1.3 4.6V1L-.72 0H.72L1.3 1V4.6Q1.3 5.1 .8 5.1H-.8Q-1.3 5.1 -1.3 4.6Z";
          return (
            <g
              key={id}
              className="vehicle"
              transform={`translate(${a} ${-b}) rotate(${angle}) translate(0 2.55) scale(${magnify}) translate(0 -2.55)`}
              strokeLinejoin="round"
            >
              <title>{`Vehicle ${id} · ${v} km/h`}</title>
              <path d={shape} fill="white" stroke="white" strokeWidth=".97" />
              <path
                d={shape}
                stroke="#0d2028"
                strokeWidth=".38"
                fill={v < 5 ? "#ff4f40" : v < 25 ? "#ffca29" : "#20e5cc"}
              />
              <path d="M-.9 1.75L-.68 .95H.68L.9 1.75Z" fill="#0d2028" />
              {v < 5 && (
                <path d="M-.88 3.9H.88" stroke="#41131b" strokeWidth=".45" />
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
function Player({
  scene,
  jobId,
  idx = 0,
  sample = 0,
  engine,
}: {
  scene?: Scene;
  jobId?: string;
  idx?: number;
  sample?: number;
  engine: string;
}) {
  const [views, show] = useState<Scene[]>([]),
    [msg, note] = useState("Loading SUMO positions…"),
    [second, seek] = useState(5),
    [speed, rate] = useState(5),
    [playing, play] = useState(false),
    [marker, setMarker] = useState(16),
    [slow, filterSlow] = useState(false),
    [zoom, scale] = useState(1),
    [center, move] = useState([0, 0]);
  useEffect(() => {
    let current = true;
    show([]);
    play(false);
    note("Loading SUMO positions…");
    async function load() {
      if (scene) return [scene];
      if (pilot?.movies) {
        const base = await (baseScene ??= unpack<Scene>("scene"));
        if (!jobId) return [base];
        return Promise.all(
          [-1, idx].map(async (n) => ({
            ...base,
            step: 5,
            frames: await unpack<number[][]>(sample + "/" + n),
          })),
        );
      }
      if (!jobId) throw Error("Run a scenario to see SUMO vehicles.");
      return Promise.all(
        [-1, idx].map((n) => api("movie/" + jobId + "/" + sample + "/" + n)),
      ) as Promise<Scene[]>;
    }
    load()
      .then((v) => {
        if (current) {
          show(v);
          const [x, y, u, w] = v[0].bounds;
          move([(u + x) / 2, (w + y) / 2]);
          scale(1);
          seek(v[0].step * Math.ceil(v[0].frames.length / 3));
        }
      })
      .catch((e) => current && note(String(e)));
    return () => {
      current = false;
    };
  }, [scene, jobId, idx, sample]);
  const step = views[0]?.step || 1,
    end = (views[0]?.frames.length || 1) * step;
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(
      () => seek((t) => (t >= end ? step : t + step)),
      (1000 * step) / speed,
    );
    return () => clearInterval(id);
  }, [playing, speed, end, step]);
  if (!views.length) return <p role="status">{msg}</p>;
  return (
    <div className={"player " + (views.length === 1 ? "single" : "")}>
      <div className="bar">
        <small>
          SUMO / {engine} · {step}s frames
        </small>
        <div className="bar">
          <label className="markerControl">
            Vehicles
            <select value={marker} onChange={(e) => setMarker(+e.target.value)}>
              <option value={0}>True scale</option>
              <option value={10}>Compact</option>
              <option value={16}>Clear</option>
              <option value={24}>Large</option>
            </select>
          </label>
          <label className="markerControl">
            <input
              type="checkbox"
              checked={slow}
              onChange={(e) => filterSlow(e.target.checked)}
            />
            Under 25 km/h
          </label>
          <button
            aria-label="Zoom out streets"
            onClick={() => scale(Math.max(1, zoom / 1.5))}
          >
            −
          </button>
          <button
            onClick={() => {
              scale(1);
              const [x, y, u, w] = views[0].bounds;
              move([(u + x) / 2, (w + y) / 2]);
            }}
          >
            Fit
          </button>
          <button
            aria-label="Zoom in streets"
            onClick={() => scale(Math.min(32, zoom * 1.5))}
          >
            +
          </button>
        </div>
      </div>
      <div className="dual">
        {views.map((v, i) => (
          <Streets
            key={i}
            data={v}
            marker={marker}
            slow={slow}
            focus={(p) => {
              move(p);
              scale(Math.min(32, zoom * 2));
            }}
            second={second}
            zoom={zoom}
            move={move}
            center={center}
            caption={
              views.length === 1
                ? "Scenario"
                : i
                  ? "Predicted OD"
                  : "Original OD"
            }
          />
        ))}
      </div>
      <div className="transport">
        <button
          onClick={() => play(!playing)}
          aria-label={playing ? "Pause vehicles" : "Play vehicles"}
        >
          {playing ? <Pause /> : <Play />}
        </button>
        <input
          aria-label="Simulation time"
          type="range"
          min={step}
          max={end}
          step={step}
          value={second}
          onChange={(e) => seek(+e.target.value)}
        />
        <b>{second}s</b>
        <select
          aria-label="Replay speed"
          value={speed}
          onChange={(e) => rate(+e.target.value)}
        >
          {[1, 5, 10, 25, 50].map((v) => (
            <option key={v} value={v}>
              {v}×
            </option>
          ))}
        </select>
      </div>
      <div className="speedKey">
        <span>
          <i style={{ background: "#ff4f40" }} />
          Under 5
        </span>
        <span>
          <i style={{ background: "#ffca29" }} />
          5–24
        </span>
        <span>
          <i style={{ background: "#20e5cc" }} />
          25+ km/h
        </span>
        <span>Drag to pan · Double-click to zoom</span>
      </div>
      <p>
        SUMO positions on external links.{" "}
        {marker > 0 && "Markers enlarge at low zoom and may overlap. "}
        {engine === "Meso" && "Mesoscopic positions are approximate."}
        {views.length === 2 && " The rerun uses fresh departures."}
      </p>
    </div>
  );
}
function EpochPanel({
  records,
  live = false,
}: {
  records: Epoch[];
  live?: boolean;
}) {
  const keys = [
    ...new Set(
      records.map((r) => r.model + " · " + r.size + " runs · " + r.step + "s"),
    ),
  ];
  const [key, set] = useState("");
  if (!records.length) return null;
  const title = live || !keys.includes(key) ? keys[keys.length - 1] : key;
  const fit = records.filter(
    (r) => r.model + " · " + r.size + " runs · " + r.step + "s" === title,
  );
  const last = fit[fit.length - 1],
    m = Math.max(0.00001, ...fit.map((v) => v.loss));
  return (
    <div className="epochs">
      <div className="bar">
        <h3>{live ? "Live training" : "Epoch history"}</h3>
        <select
          aria-label="Training fit"
          disabled={live}
          value={title}
          onChange={(e) => set(e.target.value)}
        >
          {keys.map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </div>
      <p>
        {last.model === "Diffusion"
          ? "Noise prediction MSE"
          : "Standardized OD training MSE"}{" "}
        · AdamW · {(last.compute ?? "cpu").toUpperCase()} · batch ≤
        {last.batch ?? Math.min(32, last.size)}
      </p>
      <svg viewBox="0 0 600 105" role="img" aria-label="Training loss">
        <path d="M0 99H600" stroke="#b8bcb4" />
        <polyline
          points={fit
            .map((v) =>
              [(v.epoch * 598) / v.epochs, 99 - (94 * v.loss) / m].join(","),
            )
            .join(" ")}
          fill="none"
          stroke="#bb421f"
          strokeWidth="1.8"
        />
      </svg>
      <pre tabIndex={0}>
        {[...fit]
          .reverse()
          .map(
            (r) =>
              "Epoch " +
              String(r.epoch).padStart(3) +
              "/" +
              r.epochs +
              "   loss " +
              r.loss.toFixed(7) +
              "   lr " +
              (r.rate ?? 0.003),
          )
          .join("\n")}
      </pre>
    </div>
  );
}
type Saved = {
  id: string;
  kind: "draft" | "study" | "paused";
  time: number;
  name: string;
  network: string;
  engine: string;
  size: number;
  zones: number;
};
const defaults = {
  graph_epochs: 100,
  diffusion_epochs: 220,
  batch: 32,
  rate: 0.003,
};
type SavedConfig = Config & {
  training_sizes?: number[] | null;
  input_intervals?: number[] | null;
  training_config?: typeof defaults;
  size: number;
  test?: number;
  neural: boolean;
  project?: string;
};
type ScoreKey = "traffic" | "rmse" | "od";
type StudyReport = {
  id: string;
  name: string;
  network: string;
  control: number;
  settings: {
    seed: number;
    engine: string;
    test: number;
    horizon: number;
    demand: number;
  };
  scores: ({ model: string; size: number; step: number } & Record<
    ScoreKey,
    number
  >)[];
};

function CompareRuns({ items }: { items: Saved[] }) {
  const [ids, choose] = useState<string[]>([]),
    [views, store] = useState<string[][]>([]),
    [runs, set] = useState<StudyReport[]>([]),
    [metric, select] = useState<ScoreKey>("traffic"),
    [model, filter] = useState("All models"),
    [busy, lock] = useState(false),
    [error, warn] = useState("");
  const studies = items.filter((item) => item.kind === "study");
  useEffect(() => {
    api("comparisons", {})
      .then(store)
      .catch((e) => warn(String(e)));
  }, []);
  async function compare(keys: string[]) {
    lock(true);
    warn("");
    choose(keys);
    set([]);
    filter("All models");
    try {
      set(await api("compare", { ids: keys }));
      store((old) => [keys, ...old.filter((v) => v.join() !== keys.join())]);
    } catch (e) {
      warn(String(e));
    } finally {
      lock(false);
    }
  }
  const rows = runs.flatMap((run, index) =>
    run.scores.map((s) => ({ ...s, index })),
  );
  const visible = rows
    .filter((r) => model === "All models" || r.model === model)
    .sort((a, b) => a[metric] - b[metric]);
  const maximum = Math.max(0.000001, ...visible.map((r) => r[metric]));
  return (
    <div className="results compareRuns">
      <small className="eyebrow">EXPERIMENTS / WORKER LIBRARY</small>
      <h2>Compare saved studies</h2>
      <p>
        Choose two to eight studies. Each comparison is saved on the worker. No
        retraining is required.
      </p>
      <fieldset disabled={busy}>
        {views.length > 0 && (
          <label>
            Saved comparisons
            <select
              value=""
              onChange={(e) => void compare(views[+e.target.value])}
            >
              <option value="" disabled>
                Reopen a comparison
              </option>
              {views.map((v, i) => (
                <option key={v.join()} value={i}>
                  {v
                    .map(
                      (id) =>
                        studies.find((s) => s.id === id)?.name +
                        " " +
                        id.slice(0, 5),
                    )
                    .join(" / ")}
                </option>
              ))}
            </select>
          </label>
        )}
        <div className="studyList">
          {studies.map((s) => (
            <label key={s.id}>
              <input
                type="checkbox"
                checked={ids.includes(s.id)}
                disabled={ids.length >= 8 && !ids.includes(s.id)}
                onChange={() => {
                  set([]);
                  choose(
                    ids.includes(s.id)
                      ? ids.filter((k) => k !== s.id)
                      : [...ids, s.id],
                  );
                }}
              />
              <span>
                {s.name} · {s.id.slice(0, 6)}
                <br />
                <small>
                  {s.network} · {s.engine} · n={s.size}
                </small>
              </span>
            </label>
          ))}
        </div>
        {studies.length < 2 && (
          <p>Complete at least two studies to compare their results.</p>
        )}
        <button
          className="primary"
          disabled={ids.length < 2}
          onClick={() => compare(ids)}
        >
          {busy ? "Opening…" : "Compare & save · " + ids.length}
        </button>
      </fieldset>
      {error && <p role="alert">{error}</p>}
      {runs.length > 0 && (
        <>
          <h3>Evaluation conditions</h3>
          {runs.map((r, i) => (
            <p key={r.id}>
              <b>
                {i + 1} · {r.name} / {r.id.slice(0, 6)}
              </b>{" "}
              · {r.network} · {r.settings.engine} · {r.settings.horizon}s · seed{" "}
              {r.settings.seed} · {r.settings.test} held out · true OD replay
              MAE {r.control.toFixed(3)}
            </p>
          ))}
          <p>
            Compare like-for-like networks, demand and test splits. Traffic
            metrics count vehicles per monitored link. OD MAE counts trips per
            pair.
          </p>
          <div className="bar">
            <select
              aria-label="Error metric"
              value={metric}
              onChange={(e) => select(e.target.value as ScoreKey)}
            >
              <option value="traffic">Traffic MAE</option>
              <option value="rmse">Traffic RMSE</option>
              <option value="od">OD MAE</option>
            </select>
            <select
              aria-label="Model"
              value={model}
              onChange={(e) => filter(e.target.value)}
            >
              {["All models", ...new Set(rows.map((r) => r.model))].map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
            <button
              onClick={() =>
                download(
                  new Blob([JSON.stringify(runs, null, 2)], {
                    type: "application/json",
                  }),
                  "TrafficHub-comparison.json",
                )
              }
            >
              Export JSON
            </button>
          </div>
          {visible.map((r) => (
            <div
              className="studyBar"
              key={[r.index, r.model, r.step, r.size].join()}
            >
              <span>
                {r.index + 1} · {r.model} · n={r.size} / {r.step}s
              </span>
              <i
                style={{
                  width: (100 * r[metric]) / maximum + "%",
                  background: colors[r.index % colors.length],
                }}
              />
              <b>{r[metric].toFixed(4)}</b>
            </div>
          ))}
        </>
      )}
    </div>
  );
}

type TransferScore = {
  name: string;
  od: number;
  traffic: number;
  rmse: number;
  capped: number;
  case_mae: number[];
  uncertainty: null | {
    draws: number;
    coverage: number;
    width: number;
    interval_score: number;
    capped_draws: number;
  };
};
type TransferTrial = {
  control: number;
  size: number;
  test: number;
  scores: TransferScore[];
};
function TransferScores({ runs }: { runs: TransferTrial[] }) {
  const [metric, select] = useState<ScoreKey>("traffic");
  const avg = (f: (trial: TransferTrial) => number) =>
    runs.reduce((s, r) => s + f(r), 0) / runs.length;
  const rows = runs[0].scores.map((s, i) => ({
    name: s.name,
    value: avg((r) => r.scores[i][metric]),
    cov: s.uncertainty ? avg((r) => r.scores[i].uncertainty!.coverage) : null,
    width: s.uncertainty ? avg((r) => r.scores[i].uncertainty!.width) : null,
    penalty: s.uncertainty
      ? avg((r) => r.scores[i].uncertainty!.interval_score)
      : null,
    caps: runs.reduce(
      (sum, r) => sum + (r.scores[i].uncertainty?.capped_draws ?? 0),
      0,
    ),
  }));
  const maximum = Math.max(1e-9, ...rows.map((v) => v.value));
  const control = avg((r) => r.control);
  const pairs = rows.slice(0, rows.length / 2).map((v, i) => ({
    name: v.name.split(" · ")[0],
    source: v.value,
    local: rows[i + rows.length / 2].value,
  }));
  return (
    <div className="transferReport">
      <div className="bar">
        <div className="fitKey">
          <span>Source fit</span>
          <span>Target fit</span>
        </div>
        <select
          aria-label="Transfer metric"
          value={metric}
          onChange={(e) => select(e.target.value as ScoreKey)}
        >
          <option value="traffic">Traffic MAE</option>
          <option value="rmse">Traffic RMSE</option>
          <option value="od">OD MAE</option>
        </select>
      </div>
      {pairs.map(({ name, source, local }) => (
        <div key={name} className="pairedFit">
          <div>
            <b>{name}</b>
            <small>
              Gap {source > local ? "+" : ""}
              {(source - local).toFixed(4)}
            </small>
          </div>
          <div>
            {[source, local].map((value, i) => (
              <div
                key={i}
                aria-label={
                  (i ? "Target" : "Source") + " fit " + value.toFixed(4)
                }
              >
                <div>
                  <i style={{ width: (value / maximum) * 100 + "%" }} />
                </div>
                <span>{value.toFixed(4)}</span>
              </div>
            ))}
          </div>
        </div>
      ))}
      <p>
        Lower is better. A positive gap means higher error after transfer. True
        OD replay MAE <b>{control.toFixed(4)}</b> vehicles per link per
        snapshot.
      </p>
      <h3>Graph diffusion · 90% OD intervals</h3>
      <table className="scores">
        <thead>
          <tr>
            <th>Fit</th>
            <th>Coverage</th>
            <th>Width</th>
            <th>Interval score</th>
          </tr>
        </thead>
        <tbody>
          {rows
            .filter((s) => s.cov !== null)
            .map((s) => (
              <tr key={s.name}>
                <th>{s.name.split(" · ")[1]}</th>
                <td>{(100 * s.cov!).toFixed(1)}%</td>
                <td>{s.width!.toFixed(2)}</td>
                <td>{s.penalty!.toFixed(2)}</td>
              </tr>
            ))}
        </tbody>
      </table>
      <p>
        Coverage counts true OD values inside the middle 90% of 64 draws. Width
        is in trips per pair. Lower interval scores reward narrower ranges and
        penalize missed values. {rows.reduce((n, r) => n + r.caps, 0)} draws
        were scaled to the demand ceiling. These intervals are experimental and
        may be too narrow.
      </p>
    </div>
  );
}

function SavedTransfer({ items }: { items: Saved[] }) {
  const [source, setSource] = useState(""),
    [target, setTarget] = useState(""),
    [waiting, wait] = useState(false),
    [error, warn] = useState(""),
    [result, update] = useState<TransferTrial>();
  const studies = items.filter((v) => v.kind === "study");
  async function compare() {
    wait(true);
    warn("");
    update(undefined);
    try {
      const response = await api("transfer", { source, target });
      if (response.scores.length !== 8)
        throw Error(
          "Restart the updated CPU worker to enable neural transfer.",
        );
      update(response);
    } catch (e) {
      warn(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <div className="savedTransfer">
      <small>YOUR DATASETS / RIDGE + NEURAL TRANSFER</small>
      <h2>Network transfer</h2>
      <p>
        Choose two completed studies with different networks or zone layouts.
        Match engine, vehicle mix, routing, duration and demand. All four models
        use the smaller training budget and the same held-out target trips.
      </p>
      <fieldset disabled={waiting}>
        {["Source", "Target"].map((key, i) => (
          <label key={key}>
            {key}
            <select
              value={i ? target : source}
              onChange={(e) => {
                (i ? setTarget : setSource)(e.target.value);
                warn("");
                update(undefined);
              }}
            >
              <option value="">Choose study</option>
              {studies.map((r) => (
                <option
                  key={r.id}
                  value={r.id}
                  disabled={r.id === (i ? source : target)}
                >
                  {r.name} · {r.network} · {r.zones} zones · {r.engine} · n=
                  {r.size} · {r.id.slice(0, 6)}
                </option>
              ))}
            </select>
          </label>
        ))}
        <button
          className="primary wide"
          disabled={!source || !target}
          onClick={compare}
        >
          {waiting ? "Replaying target cases…" : "Compare networks"}
        </button>
      </fieldset>
      {error && <p role="alert">{error}</p>}
      {result && (
        <>
          <p>
            {result.size} training runs per fit · {result.test} target cases ·
            5s snapshots
          </p>
          <TransferScores runs={[result]} />
          <button
            onClick={() =>
              download(
                new Blob(
                  [JSON.stringify({ source, target, ...result }, null, 2)],
                  { type: "application/json" },
                ),
                "TrafficHub-transfer.json",
              )
            }
          >
            Export transfer scores
          </button>
        </>
      )}
      <hr />
    </div>
  );
}
function ValidationPanel({ target }: { target: string }) {
  const trials = [cleanValidation, velocityValidation].map((report) => {
    const scores = report.runs
      .filter((r) => r.target === target)
      .map((r) =>
        r.scores.find((s) => s.name === "Graph diffusion · Transferred")!,
      );
    const mean = (f: (score: TransferScore) => number) =>
      scores.reduce((n, s) => n + f(s), 0) / scores.length;
    return {
      name: report.objective === "velocity" ? "Velocity" : "Clean demand",
      coverage: mean((s) => s.uncertainty!.coverage),
      width: mean((s) => s.uncertainty!.width),
      score: mean((s) => s.uncertainty!.interval_score),
      mae: mean((s) => s.traffic),
    };
  });
  return (
    <details className="validationCheck">
      <summary>Diffusion check · three new seeds</summary>
      <p>
        Same unequal zone layouts and transfer direction, with independent
        scenarios from seeds 311, 419 and 523. Each row uses the same nine
        held-out cases on {target}.
      </p>
      <table className="scores">
        <thead>
          <tr>
            <th>Training objective</th>
            <th>Traffic MAE</th>
            <th>Coverage</th>
            <th>Width</th>
            <th>Interval score</th>
          </tr>
        </thead>
        <tbody>
          {trials.map((t) => (
            <tr key={t.name}>
              <th>{t.name}</th>
              <td>{t.mae.toFixed(4)}</td>
              <td>{(100 * t.coverage).toFixed(1)}%</td>
              <td>{t.width.toFixed(2)}</td>
              <td>{t.score.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        The first model predicts clean demand directly. The second predicts the
        direction of change between demand and noise. Both use 16 denoising
        steps. Compare coverage with the nominal 90% level and check how much
        the intervals widened.
      </p>
      <button
        onClick={() =>
          download(
            new Blob(
              [JSON.stringify([cleanValidation, velocityValidation], null, 2)],
              { type: "application/json" },
            ),
            "TrafficHub-validation.json",
          )
        }
      >
        Download validation runs
      </button>
    </details>
  );
}

function CityPilot() {
  const [target, choose] = useState("Arbon");
  const [vary, setVary] = useState(true);
  const cities = vary ? unequal : matched;
  const trials = cities.runs.filter((t) => t.target === target);
  return (
    <section className="cityPilot">
      <small className="eyebrow">CITY TRANSFER / SUMO MICRO</small>
      <div className="bar">
        <h2>Cross-city replay</h2>
        <select
          value={target}
          aria-label="City pilot direction"
          onChange={(e) => choose(e.target.value)}
        >
          {cities.networks.map((n) => (
            <option key={n.city} value={n.city}>
              {cities.networks.find((v) => v.city !== n.city)?.city} → {n.city}
            </option>
          ))}
        </select>
      </div>
      <label>
        Zone layout
        <select
          value={vary ? "mixed" : "same"}
          onChange={(e) => setVary(e.target.value === "mixed")}
        >
          <option value="mixed">Arbon 4 · Ingolstadt 3</option>
          <option value="same">Arbon 4 · Ingolstadt 4</option>
        </select>
      </label>
      <p>
        Mean across {trials.length} seeds · {trials[0].size} training
        simulations and {trials[0].test} held-out target cases per seed ·{" "}
        {cities.cadence}s snapshots. Smaller errors are better.
      </p>
      <TransferScores runs={trials} />
      {vary && <ValidationPanel target={target} />}
      <p>
        These small layouts use simulated trips. Changing zones also changes
        demand per pair. Compare fits within the same direction and layout.
      </p>
      <details>
        <summary>Protocol and individual runs</summary>
        <p>
          Arbon uses OpenStreetMap geometry. Ingolstadt uses the connected
          passenger-car core of SUMO’s bundled example. The graph models
          exchange messages between routes that share directed links. The route
          MLP learns one mapping for all OD pairs. Predictions above{" "}
          {cities.demand * 1.5} trips are scaled to that total.
        </p>
        {trials.map((t) => (
          <p key={t.seed}>
            Seed {t.seed} ·{" "}
            {t.scores
              .map((s) => s.name + " " + s.traffic.toFixed(4))
              .join(" / ")}
          </p>
        ))}
        <button
          onClick={() =>
            download(
              new Blob([JSON.stringify(cities, null, 2)], {
                type: "application/json",
              }),
              "TrafficHub-cities.json",
            )
          }
        >
          Download benchmark
        </button>
      </details>
      <hr />
    </section>
  );
}

function Transfer({ items }: { items?: Saved[] } = {}) {
  const [dest, change] = useState("Arbon"),
    [step, setStep] = useState(5);
  const rows = transfers.filter((v) => v.target === dest && v.step === step),
    a = rows.find((v) => v.model === "Transferred")!,
    b = rows.find((v) => v.model === "Target fit")!;
  return (
    <div className="results">
      {items && <SavedTransfer items={items} />}
      <CityPilot />
      <small>RECORDED / MICRO / CROSS-NETWORK STUDY</small>
      <h2>Can a model travel?</h2>
      <div className="bar">
        <select
          aria-label="Transfer direction"
          value={dest}
          onChange={(e) => change(e.target.value)}
        >
          <option value="Arbon">Westbank → Arbon</option>
          <option value="Westbank">Arbon → Westbank</option>
        </select>
        <select
          aria-label="Transfer cadence"
          value={step}
          onChange={(e) => setStep(+e.target.value)}
        >
          {[5, 15, 60].map((n) => (
            <option key={n} value={n}>
              {n}s inputs
            </option>
          ))}
        </select>
      </div>
      <p>
        Train on 64 simulations. Test on 16 unseen {dest} simulations. Each fit
        uses the same demand distribution and four connectors.
      </p>
      <h3>Transfer gap relative to target training</h3>
      <div className="replayStats">
        {[
          ["OD MAE", a.od / b.od],
          ["Replay MAE", a.traffic / b.traffic],
        ].map(([label, ratio]) => (
          <div key={label}>
            <small>{label}</small>
            <strong>
              {Number(ratio) >= 1 ? "+" : ""}
              {((Number(ratio) - 1) * 100).toFixed(1)}%
            </strong>
          </div>
        ))}
      </div>
      <p>
        Positive means the source-trained model made larger errors. Only the
        training network changes between Transferred and Target fit.
      </p>
      <table className="scores">
        <thead>
          <tr>
            <th>Method</th>
            <th>OD MAE</th>
            <th>Replay MAE</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((v) => (
            <tr key={v.model}>
              <th>{v.model}</th>
              <td>{v.od.toFixed(3)}</td>
              <td>{v.traffic.toFixed(4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        True OD replay · {a.control.toFixed(4)} vehicles per link per 5s
        snapshot. OD errors are trips per pair.
      </p>
      <h3>How transfer works</h3>
      <p>
        Each route becomes a fixed set of features using nominal travel time,
        shared and unique segments, and vehicle-seconds. A single ridge
        regression predicts all OD pairs. Transferred uses no target labels.
        Target fit and pooled ridge use target labels. Route NNLS uses only
        geometry and observations.
      </p>
      <p>
        One seed and two networks. Treat this as a pilot. The original graph and
        diffusion encoders have network-sized outputs inside the encoder and
        cannot transfer directly.
      </p>
    </div>
  );
}

function FreshSimulation({ id, row }: { id: string; row: number }) {
  const [seed, change] = useState(1701),
    [loading, wait] = useState(false),
    [error, warn] = useState(""),
    [v, save] = useState<{
      seed: number;
      observed: number[];
      predicted: number[];
      traffic: number;
      control: number;
      od: number;
    }>();
  const max = v ? Math.max(...v.observed, ...v.predicted, 1) : 1;
  async function run() {
    wait(true);
    warn("");
    save(undefined);
    try {
      save(await api("fresh", { id, row, seed }));
    } catch (e) {
      warn(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <details className="fresh">
      <summary>New simulation · saved weights</summary>
      <p>
        Simulate fresh demand on this study’s road network, predict the OD
        matrix and replay the estimate. Diffusion uses the mean of 32 draws.
      </p>
      <fieldset className="bar" disabled={loading}>
        <label>
          New seed
          <input
            type="number"
            value={seed}
            min={0}
            max={10000000}
            onChange={(e) => {
              change(+e.target.value);
              save(undefined);
            }}
          />
        </label>
        <button
          onClick={() => {
            change(Math.floor(Math.random() * 10000000));
            save(undefined);
          }}
        >
          Randomize
        </button>
        <button className="primary" onClick={run}>
          {loading ? "Simulating…" : "Run inference"}
        </button>
      </fieldset>
      {error && <p role="alert">{error}</p>}
      {v && (
        <>
          <h3>New case · seed {v.seed}</h3>
          <p>
            Traffic MAE <b>{v.traffic.toFixed(4)}</b> vehicles per link · True
            OD rerun {v.control.toFixed(4)} · OD MAE {v.od.toFixed(2)} trips per
            pair
          </p>
          <div className="matrices">
            <Matrix title="Requested" data={v.observed} max={max} />
            <Matrix title="Estimated" data={v.predicted} max={max} />
          </div>
          <button
            onClick={() =>
              download(
                new Blob([JSON.stringify({ study: id, row, ...v })]),
                "inference.json",
              )
            }
          >
            Download case
          </button>
        </>
      )}
    </details>
  );
}
function Profile({ alpha, beta }: { alpha: number; beta: number }) {
  const densities = Array.from({ length: 36 }, (_, i) => {
    const x = (i + 0.5) / 36;
    return x ** (alpha - 1) * (1 - x) ** (beta - 1);
  });
  const peak = Math.max(...densities);
  return (
    <>
      <svg
        viewBox="0 0 216 48"
        role="img"
        aria-label="Relative departure density over the departure window"
      >
        {densities.map((v, i) => (
          <rect
            key={i}
            x={6 * i}
            y={48 - (46 * v) / peak}
            width="5"
            height={(46 * v) / peak}
            fill="#157467"
          />
        ))}
      </svg>
      <p>
        Relative departure density · α = β = 1 is uniform. Raise β for an early
        peak or α for a later one.
      </p>
    </>
  );
}
function Results({
  r,
  infer,
  jobId,
}: {
  r: Result;
  infer: boolean;
  jobId?: string;
}) {
  const [idx, choose] = useState(r.rows.length - 1),
    [sample, setSample] = useState(0),
    [draw, setDraw] = useState(-1);
  const [choice, setChoice] = useState(r.replay ? "traffic" : "od");
  const traffic = choice === "traffic" && !!r.replay;
  const score = (v: Row) => (traffic ? v.replay! : v);
  const precision = traffic ? 4 : 2;
  const row = r.rows[idx],
    truth = r.truth[sample],
    pred =
      draw >= 0 && row.draws ? row.draws[draw][sample] : row.estimates[sample];
  const max = Math.max(...truth, ...pred, 1);
  const models = [...new Set(r.rows.map((v) => v.model))],
    steps = [...new Set(r.rows.map((v) => v.step))];
  return (
    <div className="results">
      <div className="bar">
        <h2>{infer ? "Reconstruct demand" : "Model comparison"}</h2>
        <button
          onClick={() => download(new Blob([JSON.stringify(r)]), "study.json")}
        >
          <Download /> JSON
        </button>
      </div>
      <p>
        {r.settings.network.source} · {r.settings.engine} · {r.truth.length}{" "}
        held-out cases · seed {r.settings.seed}
      </p>
      {infer ? (
        <>
          <div className="bar">
            <select
              aria-label="Model"
              value={idx}
              onChange={(e) => {
                choose(+e.target.value);
                setDraw(-1);
              }}
            >
              {r.rows.map((v, i) => (
                <option key={i} value={i}>
                  {v.model} · n={v.size} · {v.step}s
                </option>
              ))}
            </select>
            <select
              aria-label="Held-out case"
              value={sample}
              onChange={(e) => setSample(+e.target.value)}
            >
              {r.truth.map((_, i) => (
                <option value={i} key={i}>
                  Case {i + 1} / {r.truth.length}
                </option>
              ))}
            </select>
            <button
              onClick={() =>
                setSample(
                  (sample +
                    1 +
                    Math.floor(Math.random() * (r.truth.length - 1))) %
                    r.truth.length,
                )
              }
            >
              <Shuffle /> Redraw
            </button>
            {row.draws && (
              <select
                aria-label="Draw"
                value={draw}
                onChange={(e) => setDraw(+e.target.value)}
              >
                <option value={-1}>32-draw mean</option>
                {row.draws.map((_, i) => (
                  <option key={i} value={i}>
                    Draw {i + 1}
                  </option>
                ))}
              </select>
            )}
          </div>
          {r.checkpoints &&
            jobId &&
            ["ST-GNN", "Diffusion"].includes(row.model) && (
              <FreshSimulation key={jobId + "-" + idx} id={jobId} row={idx} />
            )}
          {r.replay &&
            row.replay &&
            (draw === -1 ? (
              <>
                {r.settings.engine !== "Free flow" && jobId && (
                  <Player
                    jobId={jobId}
                    idx={idx}
                    sample={sample}
                    engine={r.settings.engine}
                  />
                )}
                <ReplayChart r={r} row={row} sample={sample} />
              </>
            ) : (
              <p>
                Choose the 32-draw mean to see its simulation replay. Individual
                draws have no recorded replay.
              </p>
            ))}
          <div className="matrices">
            <Matrix title="Requested" data={truth} max={max} />
            <Matrix title="Estimated" data={pred} max={max} />
            <Matrix
              title="Estimate − truth"
              data={pred.map((v, i) => v - truth[i])}
              max={max}
              diff
            />
          </div>
          <p>
            Rows are origins, columns are destinations. Error in vehicles · blue
            underestimates, orange overestimates.
          </p>
          <h3>
            Case MAE ·{" "}
            {(
              pred.reduce((a, v, i) => a + Math.abs(v - truth[i]), 0) /
              truth.length
            ).toFixed(2)}{" "}
            vehicles per pair
          </h3>
        </>
      ) : (
        <>
          <div className="bar">
            <h3>
              Mean absolute error ·{" "}
              {traffic
                ? "vehicles per link per snapshot"
                : "vehicles per OD pair"}{" "}
              ↓
            </h3>
            {r.replay && (
              <select
                aria-label="Error target"
                value={choice}
                onChange={(e) => setChoice(e.target.value)}
              >
                <option value="traffic">Traffic replay</option>
                <option value="od">OD recovery</option>
              </select>
            )}
          </div>
          {traffic && (
            <p>
              True OD rerun MAE <b>{r.replay!.control.mae.toFixed(4)}</b> ·{" "}
              {r.replay!.links} active links · scored every 5s for every model.
              The reference uses fresh departures and can be beaten by chance.
            </p>
          )}
          {r.replay &&
            r.rows.every((v) => v.replay?.cases.length === r.truth.length) && (
              <PairedLab
                rows={r.rows.map((v) => ({
                  ...v,
                  od: v.mae,
                  cases: v.replay!.cases.map((c) => c.mae),
                  joint: v.replay!.cases.map((c) => c.joint_w1_m ?? null),
                  spatial: v.replay!.cases.map((c) => c.spatial_w1_m ?? null),
                  occupancy: v.replay!.cases.map((c) => c.occupancy ?? []),
                  volumes: v.replay!.cases.map((c) => c.volume),
                }))}
                layout={r.settings.network}
                edges={r.edges}
                occupancy={
                  r.replay.cases.every((c) => c.occupancy)
                    ? r.replay.cases.map((c) => c.occupancy!)
                    : undefined
                }
                timePrice={r.replay.time_price}
                step={r.replay.step}
                observed={r.replay.cases.map((c) => c.observed)}
                reference={{
                  joint: r.replay.cases.map(
                    (c) => c.control.joint_w1_m ?? null,
                  ),
                  spatial: r.replay.cases.map(
                    (c) => c.control.spatial_w1_m ?? null,
                  ),
                  volumes: r.replay.cases.map((c) => c.control.volume),
                }}
                control={r.replay.cases.map((c) => c.control.mae)}
                seeds={r.seeds}
              />
            )}
          <details className="pairedPilot">
            <summary>
              Recorded experiment · Arbon morning peak · 63 scores
            </summary>
            <p>
              SUMO Micro · 180 seconds · 12 test cases · departure times follow
              Beta(2, 4) over the first 135 seconds. The prespecified comparison
              is ST-GNN versus ridge at n = 32 and 13 seconds.
            </p>
            <PairedLab
              recorded
              initialMetric="joint"
              timePrice={arbonPair.timePrice}
              layout={arbonPair.layout}
              edges={arbonPair.edges}
              occupancy={arbonPair.occupancy}
              observed={arbonPair.observed}
              reference={arbonPair.reference}
              step={arbonPair.step}
              rows={arbonPair.rows}
              control={arbonPair.control}
              seeds={arbonPair.seeds}
            />
          </details>
          <div className="legend">
            {models.map((m, i) => (
              <small style={{ color: colors[i] }} key={m}>
                ● {m}
              </small>
            ))}
          </div>
          <div className="charts">
            {steps.map((step) => (
              <div key={step}>
                <h3>{step}s inputs</h3>
                {r.rows
                  .filter((v) => v.step === step)
                  .map((v, i) => (
                    <div key={i}>
                      {i % models.length === 0 && <small>n = {v.size}</small>}
                      <div
                        className="meter"
                        title={
                          v.model +
                          " · RMSE " +
                          score(v).rmse.toFixed(precision)
                        }
                      >
                        <b
                          style={{
                            width:
                              (score(v).mae /
                                Math.max(
                                  ...r.rows.map((o) => score(o).mae),
                                  0.001,
                                )) *
                                74 +
                              "%",
                            background: colors[i % models.length],
                          }}
                        />
                        {score(v).mae.toFixed(precision)}
                      </div>
                    </div>
                  ))}
              </div>
            ))}
          </div>
          <p>
            Same scenarios at each cadence. Smaller training sets are subsets of
            larger ones. One initialization per model. Exploratory results.
          </p>
          {r.training?.length ? (
            <EpochPanel records={r.training} />
          ) : (
            <details>
              <summary>
                Training log · separate Arbon refit, 64 runs at 5s
              </summary>
              <EpochPanel records={recordedEpochs} />
            </details>
          )}
          <Benchmark />
        </>
      )}
    </div>
  );
}
function Benchmark() {
  const [target, changeTarget] = useState("traffic"),
    [engine, switchTo] = useState("Micro"),
    [metric, measure] = useState<"mae" | "rmse">("mae");
  const rows = benchmark.filter((r) => r.engine === engine);
  const models = [...new Set(rows.map((r) => r.model))];
  const traffic = target === "traffic";
  const error = (v: (typeof rows)[number]) =>
    traffic ? (metric === "mae" ? v.replay_mae : v.replay_rmse) : v[metric];
  const control =
    rows.reduce(
      (a, v) => a + (metric === "mae" ? v.control_mae : v.control_rmse),
      0,
    ) / rows.length;
  const extent = Math.max(...rows.map(error), traffic ? control : 0);
  const max = traffic ? Math.ceil(extent * 20) / 20 : Math.ceil(extent);
  return (
    <article>
      <div className="bar">
        <h2>Westbank benchmark</h2>
        <div className="bar">
          <select
            aria-label="Benchmark target"
            value={target}
            onChange={(e) => changeTarget(e.target.value)}
          >
            <option value="traffic">Traffic replay</option>
            <option value="od">OD recovery</option>
          </select>
          <select
            aria-label="Benchmark engine"
            value={engine}
            onChange={(e) => switchTo(e.target.value)}
          >
            <option>Micro</option>
            <option>Meso</option>
          </select>
          <select
            aria-label="Benchmark metric"
            value={metric}
            onChange={(e) => measure(e.target.value as "mae" | "rmse")}
          >
            <option value="mae">MAE</option>
            <option value="rmse">RMSE</option>
          </select>
        </div>
      </div>
      <p>
        Reference study · synthetic grid · 64 held-out scenarios per seed · 3
        seeds
        {traffic && (
          <>
            <br />
            True OD rerun · {control.toFixed(4)} {metric.toUpperCase()} across{" "}
            {rows[0].active_links} active links, scored every 5s
          </>
        )}
      </p>
      <div className="legend">
        {models.map((v, i) => (
          <small key={v} style={{ color: colors[i] }}>
            ● {v}
          </small>
        ))}
      </div>
      <div className="curves">
        {[128, 256].map((n) => (
          <div key={n}>
            <h3>{n} training scenarios</h3>
            <svg
              viewBox="0 0 330 232"
              role="img"
              aria-label={metric + " by snapshot interval"}
            >
              {[0, 0.25, 0.5, 0.75, 1].map((f) => (
                <g key={f}>
                  <path stroke="#ddddda" d={`M38 ${194 - 170 * f}h268`} />
                  <text x="0" y={198 - 170 * f}>
                    {(max * f).toFixed(traffic ? 2 : 1)}
                  </text>
                </g>
              ))}
              {traffic && (
                <path
                  stroke="currentColor"
                  strokeDasharray="4 3"
                  d={`M38 ${194 - (170 * control) / max}h268`}
                />
              )}
              {[5, 15, 60].map((v, i) => (
                <text key={v} x={46 + i * 125} y="218" textAnchor="middle">
                  {v}s
                </text>
              ))}
              {models.map((m, i) => {
                const pts = [5, 15, 60].map((step, j) => {
                  const a = rows
                    .filter(
                      (r) => r.size === n && r.step === step && r.model === m,
                    )
                    .map(error);
                  const mean = a.reduce((a, b) => a + b, 0) / a.length;
                  const y = (v: number) => 194 - (170 * v) / max;
                  return {
                    x: 46 + j * 125,
                    y: y(mean),
                    lo: y(Math.min(...a)),
                    hi: y(Math.max(...a)),
                    mean,
                    step,
                  };
                });
                return (
                  <g key={m} stroke={colors[i]} strokeWidth="2" fill="white">
                    <polyline
                      fill="none"
                      points={pts.map((v) => v.x + "," + v.y).join(" ")}
                    />
                    {pts.map((v) => (
                      <g key={v.x}>
                        <title>
                          {m +
                            " · " +
                            v.step +
                            "s · " +
                            v.mean.toFixed(traffic ? 4 : 2)}
                        </title>
                        <path
                          d={`M${v.x} ${v.lo}V${v.hi}`}
                          strokeWidth="5"
                          opacity=".35"
                        />
                        <circle cx={v.x} cy={v.y} r="3.5" />
                      </g>
                    ))}
                  </g>
                );
              })}
            </svg>
            <table className="scores">
              <thead>
                <tr>
                  <th>{metric.toUpperCase()}</th>
                  {[5, 15, 60].map((v) => (
                    <th key={v}>{v}s</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {models.map((m, i) => (
                  <tr key={m}>
                    <th style={{ color: colors[i] }}>{m}</th>
                    {[5, 15, 60].map((step) => {
                      const group = rows.filter(
                        (v) => v.model === m && v.size === n && v.step === step,
                      );
                      const avg =
                        group.reduce((a, b) => a + error(b), 0) / group.length;
                      return <td key={step}>{avg.toFixed(traffic ? 4 : 2)}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </div>
      <p>
        Lower is better. Points show mean error in vehicles per{" "}
        {traffic ? "link per snapshot" : "OD pair"}.{" "}
        {traffic && "The dashed line shows the true OD rerun. "}
        Vertical ranges span the three seeds. The horizontal axis uses equally
        spaced sampling categories.
      </p>
    </article>
  );
}
type Intervention = {
  lanes: number;
  kind: string;
  pair: number[];
  both: boolean;
  speed: number;
};
type Summary = {
  p90: number | null;
  requested: number;
  completed: number;
  travel: number | null;
  delay: number | null;
};
type Evidence = {
  before: Summary;
  after: Summary;
  mae: number[] | null;
  critical: {
    a: number;
    b: number;
    lost: number;
    trips: number;
    minutes: number;
  }[];
};
function Braess() {
  const [volume, set] = useState(4000);
  const { before, after, outer, shortcut } = braess(volume);
  return (
    <details className="braess">
      <summary>Braess’s paradox · equilibrium experiment</summary>
      <p>
        Two routes connect S to T. Each combines a fixed 45 minutes with a
        congestible road costing one minute per 100 vehicles. Open a free
        one-way shortcut from A to B.
      </p>
      <label>
        Demand <b>{volume} vehicles</b>
      </label>
      <input
        aria-label="Braess demand"
        type="range"
        min="1000"
        max="10000"
        step="100"
        value={volume}
        onChange={(e) => set(+e.target.value)}
      />
      <svg
        viewBox="0 0 280 158"
        role="img"
        aria-label="Diamond network with shortcut A to B"
      >
        <path
          d="M20 79L140 18L260 79L140 140Z"
          stroke="#117868"
          strokeWidth="3"
          fill="none"
        />
        <path
          d="M140 18V140m-6 -21l6 8 6 -8"
          fill="none"
          stroke="#cb452a"
          strokeWidth="3"
        />
        {["S", "A", "T", "B"].map((name, i) => (
          <g
            key={name}
            transform={`translate(${[20, 140, 260, 140][i]} ${[79, 18, 79, 140][i]})`}
          >
            <circle r="13" fill="#242c29" />
            <text textAnchor="middle" y="4" fill="white">
              {name}
            </text>
          </g>
        ))}
        <text x="38" y="33">
          flow/100
        </text>
        <text x="210" y="35">
          45
        </text>
        <text x="50" y="135">
          45
        </text>
        <text x="193" y="137">
          flow/100
        </text>
        <text x="149" y="83">
          0 min
        </text>
      </svg>
      <h3>
        {before} → {after} min per trip
      </h3>
      <p>
        {shortcut} use the shortcut. Each original route carries {outer}.{" "}
        {after > before
          ? "The shortcut makes everyone slower."
          : after < before
            ? "The shortcut saves time."
            : "Travel time is unchanged."}{" "}
        At equilibrium, no driver can save time by switching alone. This
        analytical example is independent of the selected SUMO network.
      </p>
    </details>
  );
}

function Counterfactual({
  cfg,
  visible,
  configure,
}: {
  cfg: Config;
  visible: boolean;
  configure: () => void;
}) {
  const net = cfg.network;
  const [pair, setPair] = useState<number[]>([]),
    [kind, mode] = useState("Close road"),
    [stack, changes] = useState<Intervention[]>([]),
    [start, from] = useState(Math.floor(cfg.horizon / 4)),
    [end, until] = useState(Math.floor(cfg.horizon / 2)),
    [extra, shock] = useState(0),
    [transfer, assess] = useState(false),
    [report, showReport] = useState<Evidence>(),
    bridge = kind === "Build bridge",
    [both, directions] = useState(true),
    [lanes, setLanes] = useState(2),
    [speed, limit] = useState(50);
  const [data, save] = useState<ReturnType<typeof compare>>([]),
    [index, select] = useState(0),
    [time, seek] = useState(0),
    [pending, wait] = useState(false),
    [error, warn] = useState("");
  const row = data[index],
    peak = row ? Math.max(1, ...row.a, ...row.b) : 1;
  function reset() {
    showReport(undefined);
    save([]);
    select(0);
    seek(0);
    warn("");
  }
  function pick(i: number) {
    if (pending) return;
    reset();
    setPair(pair.length === 1 && pair[0] !== i ? [pair[0], i] : [i]);
  }
  const draft = { pair, kind, both, speed, lanes };
  const plan = pair.length === 2 ? [...stack, draft] : stack;
  const timed = extra > 0 || plan.some((v) => v.kind === "Incident");
  async function run() {
    reset();
    wait(true);
    try {
      let network = net;
      for (const v of plan)
        if (v.kind === "Set lanes" || v.kind === "Speed limit")
          network = adjustRoad(
            network,
            v.pair,
            v.both,
            v.kind,
            v.kind === "Set lanes" ? v.lanes : v.speed,
          );
        else if (v.kind !== "Incident")
          network = edit(
            network,
            v.pair,
            v.kind === "Build bridge",
            v.both,
            v.speed,
          );
      const blocked: number[][] = [];
      for (const v of plan.filter((t) => t.kind === "Incident")) {
        const edges = network.roads.filter(
          ([a, b]) =>
            (a === v.pair[0] && b === v.pair[1]) ||
            (v.both && b === v.pair[0] && a === v.pair[1]),
        );
        if (!edges.length)
          throw Error("Select an existing road for the incident.");
        blocked.push(...edges.map((e) => e.slice(0, 2)));
      }
      const { x, z, ...evidence } = await api("counterfactual", {
        base: cfg,
        network,
        blocked,
        start: timed ? start : 0,
        end: timed ? end : cfg.horizon,
        extra,
        transfer,
      });
      showReport(evidence);
      save(compare(net, network, x, z));
    } catch (e) {
      warn(String(e));
    } finally {
      wait(false);
    }
  }
  const x = (i: number) =>
    44 + (i * 655) / Math.max(1, (row?.a.length || 0) - 1);
  const y = (v: number) => 159 - (139 * v) / peak;
  const signed = (v: number) => (v > 0 ? "+" : "") + Number(v.toFixed(2));
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  return (
    <main style={visible ? undefined : { display: "none" }}>
      <section className="impact">
        <div className="impactMap">
          <Diagram
            net={net}
            pick={pick}
            span={pair}
            overlays={stack}
            bridge={bridge}
            probe={index ? row?.key : undefined}
          />
        </div>
        <div className="trace">
          {report && (
            <div className="tripstats">
              {(["completed", "travel", "delay", "p90"] as const).map(
                (k, i) => (
                  <div key={k}>
                    <small>
                      {
                        [
                          "Trips completed",
                          "Trip time · s",
                          "Time loss · s",
                          "P90 trip · s",
                        ][i]
                      }
                    </small>
                    <strong>
                      {[report.before, report.after]
                        .map((m) =>
                          k === "completed"
                            ? m.completed + "/" + m.requested
                            : (m[k] ?? "—"),
                        )
                        .join(" → ")}
                    </strong>
                  </div>
                ),
              )}
            </div>
          )}
          {report && (
            <p>
              Completed trips only. Trip times include insertion delay.
              Unfinished trips can bias averages.
            </p>
          )}
          {!row ? (
            <>
              <small>TIME SERIES / VEHICLES ON ROADS</small>
              <h2>Compare two traffic patterns</h2>
              <p>
                Select two junctions for a closure, incident or bridge. Use Keep
                &amp; add another to combine changes, or enter extra trips alone
                to simulate rush hour. The original network stays intact.
              </p>
            </>
          ) : (
            <>
              <div className="bar">
                <h3>Vehicles on roads</h3>
                <select
                  aria-label="Inspect directed road"
                  value={index}
                  onChange={(e) => select(+e.target.value)}
                >
                  {data.map((r, i) => (
                    <option key={r.key} value={i}>
                      {r.key}
                    </option>
                  ))}
                </select>
              </div>
              <div className="legend">
                <b>Baseline {row.a[time]}</b>
                <b>Scenario {row.b[time]}</b>
                <span>
                  Δ {signed(row.delta[time])} at {(time + 1) * cfg.cadence}s
                </span>
              </div>
              <svg
                viewBox="0 0 720 192"
                role="img"
                aria-label="Baseline and scenario vehicle counts over time"
                onPointerMove={(e) => {
                  const box = e.currentTarget.getBoundingClientRect();
                  seek(
                    Math.max(
                      0,
                      Math.min(
                        row.a.length - 1,
                        Math.round(
                          ((((e.clientX - box.left) * 720) / box.width - 44) *
                            (row.a.length - 1)) /
                            655,
                        ),
                      ),
                    ),
                  );
                }}
              >
                {timed && (
                  <rect
                    x={x(Math.max(0, start / cfg.cadence - 1))}
                    y="12"
                    width={Math.max(
                      0,
                      x(end / cfg.cadence - 1) -
                        x(Math.max(0, start / cfg.cadence - 1)),
                    )}
                    height="147"
                    fill="#f8ecd5"
                  />
                )}
                {[0, peak / 2, peak].map((v, i) => (
                  <g key={i}>
                    <path d={`M44 ${y(v)}H699`} stroke="#deded8" />
                    <text x="4" y={y(v) + 4}>
                      {v}
                    </text>
                  </g>
                ))}
                {[row.a, row.b].map((s, j) => (
                  <polyline
                    key={j}
                    fill="none"
                    stroke={j ? "#c83f22" : "#00685e"}
                    strokeDasharray={j ? "6 3" : undefined}
                    strokeWidth="2.4"
                    points={s.map((v, i) => x(i) + "," + y(v)).join(" ")}
                  />
                ))}
                <path d={`M${x(time)} 12V159`} stroke="#373833" />
                <text x="44" y="184">
                  {cfg.cadence}s
                </text>
                <text x="699" y="184" textAnchor="end">
                  {row.a.length * cfg.cadence}s
                </text>
              </svg>
              <input
                type="range"
                aria-label="Snapshot"
                value={time}
                min={0}
                max={row.a.length - 1}
                onChange={(e) => seek(+e.target.value)}
              />
              <div className="legend">
                Mean change {signed(mean(row.delta))} · Peak count{" "}
                {Math.max(...row.a)} → {Math.max(...row.b)} · Mean absolute
                change {row.impact.toFixed(2)}
              </div>
            </>
          )}
        </div>
      </section>
      <aside>
        <small className="eyebrow">06 / {net.source}</small>
        <h2>Counterfactual Lab</h2>
        <p>
          {cfg.engine} · {cfg.demand} trips · {cfg.horizon}s · every{" "}
          {cfg.cadence}s · seed {cfg.seed}
        </p>
        <button disabled={pending} onClick={configure}>
          Simulation settings
        </button>
        <Braess />
        <hr />
        <fieldset disabled={pending}>
          {stack.map((v, i) => (
            <button
              className="wide"
              key={i}
              onClick={() => {
                reset();
                changes(stack.filter((_, j) => i !== j));
              }}
            >
              {v.kind} · {v.pair.join(v.both ? " ↔ " : " → ")}
              {v.kind === "Build bridge" || v.kind === "Speed limit"
                ? " · " + v.speed + " km/h"
                : v.kind === "Set lanes"
                  ? " · " + v.lanes + " lanes"
                  : ""}{" "}
              ×
            </button>
          ))}
          {net.source === "Arbon" && (
            <button
              className="wide"
              onClick={() => {
                reset();
                setPair(bridge ? [33, 168] : [33, 368]);
                directions(true);
                limit(50);
              }}
            >
              Try Arbon {bridge ? "bridge · 33 ↔ 168" : "closure · 33 ↔ 368"}
            </button>
          )}
          <label>
            Change
            <select
              value={kind}
              onChange={(e) => {
                reset();
                mode(e.target.value);
              }}
            >
              <option>Close road</option>
              <option>Incident</option>
              <option>Build bridge</option>
              <option>Speed limit</option>
              <option disabled={cfg.engine === "Free flow"}>Set lanes</option>
            </select>
          </label>
          {["From", "To"].map((name, k) => (
            <label key={name}>
              {name}
              <select
                disabled={k === 1 && !pair.length}
                value={pair[k] ?? ""}
                onChange={(e) => {
                  reset();
                  setPair(k ? [pair[0], +e.target.value] : [+e.target.value]);
                }}
              >
                <option disabled value="">
                  Pick junction
                </option>
                {net.points.map((_, i) => (
                  <option disabled={k === 1 && i === pair[0]} key={i} value={i}>
                    Junction {i}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <label>
            Both directions
            <input
              type="checkbox"
              checked={both}
              onChange={(e) => {
                reset();
                directions(e.target.checked);
              }}
            />
          </label>
          {kind === "Set lanes" && (
            <label>
              Lanes per direction
              <input
                type="number"
                min="1"
                max="12"
                value={lanes}
                onChange={(e) => {
                  reset();
                  setLanes(+e.target.value);
                }}
              />
            </label>
          )}
          {(bridge || kind === "Speed limit") && (
            <label>
              Speed (km/h)
              <input
                type="number"
                min="4"
                max="216"
                value={speed}
                onChange={(e) => {
                  reset();
                  limit(+e.target.value);
                }}
              />
            </label>
          )}
          <p>
            {bridge
              ? "A straight, one-lane link per direction. Crossings have no junctions."
              : "Choose adjacent junctions. All zones must remain mutually reachable."}{" "}
            The current pair is included when you run.
          </p>
          <div className="bar">
            <button
              disabled={pair.length !== 2 || stack.length >= 11}
              onClick={() => {
                reset();
                changes([...stack, draft]);
                setPair([]);
              }}
            >
              + Keep & add another
            </button>
            <button
              onClick={() => {
                reset();
                setPair([]);
              }}
            >
              Clear pair
            </button>
          </div>
          <hr />
          <h3>Rush hour & incidents</h3>
          <label>
            Extra trips
            <input
              type="number"
              min={0}
              max={300}
              value={extra}
              onChange={(e) => {
                reset();
                shock(+e.target.value);
              }}
            />
          </label>
          {timed && (
            <>
              <label>
                Start (s)
                <input
                  type="number"
                  min={0}
                  max={cfg.horizon - 1}
                  value={start}
                  onChange={(e) => {
                    reset();
                    from(+e.target.value);
                  }}
                />
              </label>
              <label>
                End (s)
                <input
                  type="number"
                  min={1}
                  max={cfg.horizon}
                  value={end}
                  onChange={(e) => {
                    reset();
                    until(+e.target.value);
                  }}
                />
              </label>
              <p>
                During the shaded interval, new trips avoid incident roads.
                Vehicles already underway keep their routes. Extra trips depart
                uniformly within this window.
              </p>
            </>
          )}
          <label>
            Test OD transfer
            <input
              type="checkbox"
              checked={transfer}
              onChange={(e) => {
                reset();
                assess(e.target.checked);
              }}
            />
          </label>
          <button
            className="wide primary"
            disabled={pair.length === 1 || (!plan.length && !extra)}
            onClick={run}
          >
            {pending ? "Running paired simulations…" : "Run comparison"}
          </button>
        </fieldset>
        {error && <p role="alert">{error}</p>}
        {row && (
          <>
            {report?.mae && (
              <>
                <h3>OD estimation · MAE</h3>
                <b>{report.mae.join(" → ")} trips per OD pair</b>
                <p>
                  Route ridge trained on 16 independent baseline free-flow
                  simulations. One paired evaluation using static route
                  features. Incident detours and demand shocks also affect this
                  error.
                </p>
              </>
            )}
            <button
              className="wide"
              onClick={() =>
                download(
                  new Blob(
                    [
                      JSON.stringify(
                        {
                          version: 1,
                          baseline: cfg,
                          interventions: plan,
                          window: timed ? [start, end] : null,
                          extraTrips: extra,
                          report,
                          series: data.map(({ key, a, b }) => ({
                            link: key,
                            baseline: a,
                            scenario: b,
                          })),
                          attribution: net.bounds
                            ? "© OpenStreetMap contributors https://www.openstreetmap.org/copyright"
                            : null,
                        },
                        null,
                        2,
                      ),
                    ],
                    { type: "application/json" },
                  ),
                  "TrafficHub-experiment.json",
                )
              }
            >
              Download experiment <Download />
            </button>
            <details>
              <summary>Critical roads · baseline</summary>
              <p>
                Single-direction closures on the 12 most used baseline links.
                Estimated total detour minutes at nominal speed. Select a link
                to test it in isolation.
              </p>
              {report?.critical.map((r) => (
                <button
                  key={r.a + "-" + r.b}
                  className="wide"
                  onClick={() => {
                    reset();
                    changes([]);
                    mode("Close road");
                    directions(false);
                    shock(0);
                    setPair([r.a, r.b]);
                  }}
                >
                  {r.a} → {r.b} · {r.trips} trips ·{" "}
                  {r.lost ? r.lost + " stranded" : r.minutes + " min"}
                </button>
              ))}
            </details>
            <h3>Largest shifts</h3>
            <small>Mean absolute change · vehicles</small>
            {data.slice(1, 6).map((r, i) => (
              <button
                key={r.key}
                className={"wide " + (index === i + 1 ? "selected" : "")}
                onClick={() => select(i + 1)}
              >
                {r.key} · {r.impact.toFixed(2)}
              </button>
            ))}
            <button
              className="wide"
              onClick={() =>
                download(
                  new Blob(
                    [
                      [
                        "seconds,baseline,scenario,change",
                        ...row.a.map((v, i) =>
                          [
                            (i + 1) * cfg.cadence,
                            v,
                            row.b[i],
                            row.delta[i],
                          ].join(","),
                        ),
                      ].join("\n"),
                    ],
                    { type: "text/csv" },
                  ),
                  "traffic-" + row.key + ".csv",
                )
              }
            >
              Export selected series
            </button>
          </>
        )}
        <p>
          Counts exclude internal junctions. Missing roads count as zero. Lower
          counts alone do not establish faster journeys.
        </p>
      </aside>
    </main>
  );
}

const tabs = [
  "Network",
  "Simulation",
  "Experiments",
  "Inference",
  "Transfer",
  "Counterfactual",
];
function App() {
  const [comparing, setComparing] = useState(false);
  const [items, list] = useState<Saved[]>([]),
    [project, nameProject] = useState(""),
    [edge, setEdge] = useState(0),
    [editing, setEditing] = useState(false);
  async function refresh() {
    try {
      list(await api("library", {}));
    } catch (e) {
      note(String(e));
    }
  }
  useEffect(() => {
    if (!pilot) void refresh();
  }, []);
  const [scene, setScene] = useState<Scene>(),
    [logs, log] = useState<Epoch[]>([]);
  const [cfg, update] = useState<Config>(),
    [initial, init] = useState<Net>(),
    [sumo, enable] = useState(false),
    [tab, go] = useState(0),
    [crop, show] = useState(false),
    [zone, target] = useState(0);
  const [msg, note] = useState(""),
    [busy, lock] = useState(false),
    [frames, setFrames] = useState<number[][]>([]),
    [t, seek] = useState(0),
    [playing, play] = useState(false);
  const [sizeGrid, setSizeGrid] = useState(""),
    [timeGrid, setTimeGrid] = useState("");
  const [training_config, setTraining] = useState(defaults);
  const paused = items.filter((v) => v.kind === "paused");
  const [neural, deep] = useState(true),
    [size, count] = useState(64),
    [test, setTest] = useState(16),
    [result, save] = useState<Result>(),
    [job, track] = useState(""),
    [history, hist] = useState<string[]>([]);
  const load = (id: string) =>
    api("study/" + id)
      .then((v) => {
        if (v.result) {
          save(v.result);
          void refresh();
          track("");
          note("");
          hist((h) => [id, ...h.filter((x) => x !== id)]);
        } else if (v.error) {
          note(v.error);
          void refresh();
          track("");
        } else {
          log(v.tail || []);
          note(v.message + " · " + Math.round(v.progress * 100) + "%");
        }
      })
      .catch((e) => {
        note(String(e));
        if (!(e instanceof ConnectionLoss)) {
          track("");
          void refresh();
        }
      });
  useEffect(() => {
    if (pilot) {
      const { network, seed, demand, horizon, cadence, engine } =
        pilot.result.settings;
      init(network);
      update({ network, seed, demand, horizon, cadence, engine });
      save(pilot.result);
      setFrames(pilot.frames);
      seek(15);
      hist(["pilot"]);
      return;
    }
    api("start")
      .then((v) => {
        init(v.network);
        enable(v.sumo);
        update({
          network: arbon.network,
          engine: v.sumo ? "Micro" : "Free flow",
          demand: 180,
          cadence: 15,
          seed: 42,
          horizon: 600,
        });
        hist(v.history);
        const id = v.active || v.history[0];
        if (v.active) track(v.active);
        if (id) load(id);
      })
      .catch((e) => note(String(e)));
  }, []);
  useEffect(() => {
    if (job) {
      let disposed = false;
      let timer: number;
      const poll = async () => {
        await load(job);
        if (!disposed) timer = window.setTimeout(poll, access ? 2000 : 750);
      };
      timer = window.setTimeout(poll, 500);
      return () => {
        disposed = true;
        clearTimeout(timer);
      };
    }
  }, [job]);
  useEffect(() => {
    if (playing) {
      const timer = setInterval(
        () => seek((x) => (x + 1) % frames.length),
        350,
      );
      return () => clearInterval(timer);
    }
  }, [playing, frames]);
  if (!cfg || !initial) return <p>{msg || "Connecting to TrafficHub…"}</p>;
  const net = cfg.network;
  const road = net.roads[edge] ?? net.roads[0],
    link = road.slice(0, 2).join(":"),
    signals = net.signals ?? [];
  const sizes = grid(sizeGrid, size, 2, size, [Math.floor(size / 2)]);
  const intervals = grid(timeGrid, cfg.cadence, 1, cfg.horizon, [5, 60]);
  const cells = (sizes?.length ?? 0) * (intervals?.length ?? 0);
  const gridError = !sizes
    ? "Enter whole training sizes between 2 and " + size + "."
    : !intervals
      ? "Use whole seconds from 1 to " + cfg.horizon + "."
      : cells > 24
        ? "Choose at most 24 combinations."
        : "";
  const sweep = {
    training_sizes: sizeGrid.trim() ? sizes : null,
    input_intervals: timeGrid.trim() ? intervals : null,
  };
  async function saveDraft() {
    if (gridError) {
      note(gridError + " Check Experiments.");
      return;
    }
    lock(true);
    try {
      await api("draft", {
        name: project.trim() || net.source,
        settings: { ...cfg, size, test, neural, training_config, ...sweep },
      });
      note("Saved a new revision.");
      await refresh();
    } catch (e) {
      note(String(e));
    } finally {
      lock(false);
    }
  }
  function restore(settings: SavedConfig, name: string) {
    const {
      network,
      engine,
      cadence,
      seed,
      horizon,
      demand,
      trucks = 0,
      reroute = 0,
    } = settings;
    change({
      network,
      engine,
      cadence,
      seed,
      horizon,
      demand,
      trucks,
      reroute,
      gap: settings.gap ?? 2.5,
      headway: settings.headway ?? 1,
      departure_percent: settings.departure_percent ?? 75,
      concentration: settings.concentration ?? 1.5,
      departure_alpha: settings.departure_alpha ?? 1,
      departure_beta: settings.departure_beta ?? 1,
      segment_length: settings.segment_length ?? 98,
      free_headway: settings.free_headway ?? 1.13,
    });
    count(settings.size);
    setTest(settings.test ?? 16);
    deep(settings.neural);
    setTraining(settings.training_config ?? defaults);
    setSizeGrid(settings.training_sizes?.join(", ") ?? "");
    setTimeGrid(settings.input_intervals?.join(", ") ?? "");
    nameProject(name);
    setEdge(0);
    target(0);
    go(0);
  }
  async function openItem(v: Saved) {
    lock(true);
    try {
      if (v.kind === "paused") {
        const resumed = await api("study/" + v.id + "/resume", {});
        restore(resumed.settings, v.name);
        list((old) => old.filter((item) => item.id !== v.id));
        save(undefined);
        log([]);
        setComparing(false);
        track(v.id);
        go(2);
      } else if (v.kind === "draft") {
        const entry = await api("open", { id: v.id });
        restore(entry.settings, entry.name);
        save(undefined);
      } else {
        const { result } = await api("study/" + v.id);
        restore(result.settings, v.name);
        save(result);
        hist((h) => [v.id, ...h.filter((i) => i !== v.id)]);
        go(3);
      }
    } catch (e) {
      note(String(e));
    } finally {
      lock(false);
    }
  }
  function change(a: Partial<Config>) {
    if (a.network && a.network.points !== net.points) {
      target(0);
      setEdge(0);
      setEditing(false);
    }
    update({ ...cfg!, ...a });
    setFrames([]);
    setScene(undefined);
    seek(0);
    play(false);
    show(false);
    note("");
  }
  async function action(path: string) {
    if (path === "study" && gridError) {
      note(gridError);
      return;
    }
    for (const input of document.querySelectorAll<HTMLInputElement>(
      "input[type=number]",
    )) {
      if (input.getClientRects().length && !input.reportValidity()) return;
    }
    lock(true);
    note("");
    try {
      if (path === "run" && cfg!.engine !== "Free flow") {
        setScene(await api("scene", cfg));
        return;
      }
      const v = await api(
        path,
        path === "study"
          ? {
              ...cfg,
              size,
              test,
              neural,
              training_config,
              ...sweep,
              project: project.trim(),
            }
          : cfg,
      );
      if (path === "export") download(v, "TrafficHub.zip");
      if (path === "run") {
        setFrames(v.frames);
        seek(Math.floor(v.frames.length / 2));
        play(false);
      }
      if (path === "study") {
        log([]);
        setComparing(false);
        track(v.id);
        save(undefined);
      }
    } catch (e) {
      note(String(e));
    } finally {
      lock(false);
    }
  }
  return (
    <>
      <header>
        <strong>
          <svg viewBox="0 0 36 36" fill="none" aria-hidden="true">
            <path
              d="M3 30L14 6H32L21 30Z M9 18H27"
              stroke="currentColor"
              strokeWidth="3"
            />
            <circle cx="14" cy="6" r="4" fill="#d33d20" />
            <circle cx="21" cy="30" r="4" fill="#d33d20" />
          </svg>{" "}
          TrafficHub
        </strong>
        <nav>
          {tabs.map((v, i) => {
            if (pilot && i === 5) return null;
            return (
              <button
                key={v}
                className={i === tab ? "active" : ""}
                onClick={() => {
                  go(i);
                  show(false);
                  play(false);
                  if (!job) note("");
                }}
              >
                <em>0{i + 1}</em>
                {v}
              </button>
            );
          })}
        </nav>
        {access ? (
          <WorkerStatus />
        ) : (
          <small className="status">
            {pilot ? "Recorded study" : "Local worker"}
          </small>
        )}
      </header>
      {!pilot && (
        <Counterfactual
          key={JSON.stringify(cfg)}
          cfg={cfg}
          visible={tab === 5}
          configure={() => go(1)}
        />
      )}
      <main style={tab === 5 ? { display: "none" } : undefined}>
        <section>
          {tab === 5 ? null : tab === 4 ? (
            <Transfer items={pilot ? undefined : items} />
          ) : tab === 1 &&
            cfg.engine !== "Free flow" &&
            (scene || pilot?.movies) ? (
            <Player scene={scene} engine={cfg.engine} />
          ) : tab < 2 ? (
            <>
              {crop ? (
                <Crop apply={(network) => change({ network })} />
              ) : (
                <>
                  <div className="heading">
                    <small>
                      {net.source === "Arbon"
                        ? "Thurgau   /   CH"
                        : net.bounds
                          ? "OpenStreetMap"
                          : "Synthetic network"}
                    </small>
                    <h2>{net.source.split(" ·")[0]}</h2>
                    {net.bounds && (
                      <small>
                        {((net.bounds[1] + net.bounds[3]) / 2).toFixed(4)}° ·{" "}
                        {((net.bounds[0] + net.bounds[2]) / 2).toFixed(4)}°
                      </small>
                    )}
                  </div>
                  <Diagram
                    key={net.source + String(net.bounds)}
                    net={net}
                    probe={editing && tab === 0 ? roadKey(road) : undefined}
                    onRoad={
                      editing && tab === 0 && !busy && !job
                        ? setEdge
                        : undefined
                    }
                    frame={tab === 1 ? frames[t] : undefined}
                    pick={
                      tab === 0 && !editing && !pilot && !busy && !job
                        ? (i) => {
                            if (net.zones.includes(i))
                              return target(net.zones.indexOf(i));
                            const zones = [...net.zones];
                            zones[zone] = i;
                            change({ network: { ...net, zones } });
                          }
                        : undefined
                    }
                  />
                  {tab === 0 ? (
                    <footer>
                      <span>
                        <b>{net.points.length}</b> nodes
                      </span>
                      <span>
                        <b>{net.roads.length}</b> directed links
                      </span>
                      <span>
                        <b>{net.zones.length * (net.zones.length - 1)}</b> OD
                        pairs
                      </span>
                      <small>Drag to pan</small>
                    </footer>
                  ) : frames.length ? (
                    <footer>
                      <button
                        aria-label="Play snapshots"
                        onClick={() => play(!playing)}
                      >
                        {playing ? <Pause /> : <Play />}
                      </button>
                      <div className="track">
                        <svg
                          viewBox={`0 0 ${frames.length} 40`}
                          preserveAspectRatio="none"
                        >
                          {frames.map((f, i) => {
                            const h =
                              (f.reduce((a, b) => a + b, 0) /
                                Math.max(
                                  ...frames.map((v) =>
                                    v.reduce((a, b) => a + b, 0),
                                  ),
                                  1,
                                )) *
                              38;
                            return (
                              <rect
                                key={i}
                                x={i}
                                y={40 - h}
                                width=".86"
                                height={h}
                                fill={i <= t ? "#d33d20" : "#d6d8d3"}
                              />
                            );
                          })}
                        </svg>
                        <input
                          aria-label="Time"
                          type="range"
                          min={0}
                          max={frames.length - 1}
                          value={t}
                          onChange={(e) => seek(+e.target.value)}
                        />
                      </div>
                      {(t + 1) * cfg.cadence}s ·{" "}
                      {frames[t].reduce((a, b) => a + b, 0)} on links
                    </footer>
                  ) : (
                    <footer>
                      Run a scenario to inspect traffic over time.
                    </footer>
                  )}
                </>
              )}
            </>
          ) : tab === 2 && comparing && !job ? (
            <CompareRuns items={items} />
          ) : result ? (
            <Results
              key={history[0]}
              jobId={history[0]}
              r={result}
              infer={tab === 3}
            />
          ) : (
            <div className="empty">
              <ChartNoAxesCombined />
              <h2>{job ? "Fitting models" : "No results selected"}</h2>
              <p>{job ? msg : "Run an experiment or select a saved study."}</p>
              {job && <EpochPanel records={logs} live />}
            </div>
          )}
        </section>
        <aside>
          <small className="eyebrow">Inspector / 0{tab + 1}</small>
          <h2>
            {
              [
                "Road network",
                "Scenario",
                "Study design",
                "Saved studies",
                "Transfer protocol",
              ][tab]
            }
          </h2>
          {tab === 4 ? (
            <>
              <p>
                Preset benchmark · fixed routes · 5s scoring clock · Micro ·
                seed 42.
              </p>
              <p>
                Westbank is synthetic. Arbon uses OpenStreetMap geometry. Both
                use simulated trips.
              </p>
              <button className="wide primary" onClick={() => go(2)}>
                Compare models <ArrowRight />
              </button>
            </>
          ) : pilot ? (
            <>
              <p>
                {cfg.engine === "Free flow"
                  ? "Free-flow preview"
                  : "Eclipse SUMO · " + cfg.engine}{" "}
                {net.bounds
                  ? "on a simplified OpenStreetMap network."
                  : "on a synthetic road network."}
              </p>
              <hr />
              <dl>
                {Object.entries({
                  Train:
                    Math.max(...pilot.result.rows.map((r) => r.size)) +
                    " scenarios",
                  Test: pilot.result.truth.length + " cases",
                  Sampling: "5 / 15 / 60 s",
                  Horizon: "10 min",
                  Seed: cfg.seed,
                }).map(([name, v]) => (
                  <div key={name}>
                    <dt>{name}</dt>
                    <dd>{v}</dd>
                  </div>
                ))}
              </dl>
              {tab === 0 && (
                <div className="zones">
                  {net.zones.map((v, i) => (
                    <span key={v}>
                      <b>{letters[i]}</b> Node {v}
                    </span>
                  ))}
                </div>
              )}
              <p>
                {
                  [
                    "Four junctions serve as origins and destinations. Arrows show road directions.",
                    "Play a separate 180-trip simulation. SUMO uses vehicle speed colors. Free flow shows aggregate link counts.",
                    "Switch between traffic replay and OD recovery. Hover over a bar for RMSE.",
                    "Explore how the predicted trips reproduce traffic. Switch models or inspect individual diffusion draws.",
                  ][tab]
                }
              </p>
              <button
                className="primary wide"
                onClick={() => {
                  go((tab + 1) % tabs.length);
                  play(false);
                }}
              >
                {tabs[(tab + 1) % tabs.length]}
                <ArrowRight />
              </button>
            </>
          ) : (
            <fieldset disabled={busy || !!job}>
              {tab === 2 && (
                <button
                  className="wide"
                  aria-pressed={comparing}
                  onClick={() => {
                    setComparing(!comparing);
                    void refresh();
                  }}
                >
                  {comparing ? "Back to study" : "Compare saved studies"}
                </button>
              )}
              {tab === 2 && !job && paused.length > 0 && (
                <section className="recovery">
                  <small>INTERRUPTED STUDIES · {paused.length}</small>
                  <p>
                    Resume with the saved network and training settings. Your
                    current edits will be replaced.
                  </p>
                  <div className="revisionList">
                    {paused.map((v) => (
                      <button
                        className="wide"
                        key={v.id}
                        onClick={() => openItem(v)}
                      >
                        <span>
                          <b>Resume · {v.name}</b>
                          <br />
                          <small>
                            {v.engine} · {v.size} cases · {v.id.slice(0, 8)}
                          </small>
                        </span>
                        <ArrowRight />
                      </button>
                    ))}
                  </div>
                </section>
              )}
              {tab === 0 ? (
                <>
                  <div className="projectTools">
                    <small>PROJECT / LOCAL WORKER STORAGE</small>
                    <label>
                      Name
                      <input
                        maxLength={80}
                        placeholder={net.source}
                        value={project}
                        onChange={(e) => nameProject(e.target.value)}
                      />
                    </label>
                    <button
                      disabled={crop}
                      className="wide"
                      onClick={saveDraft}
                    >
                      Save draft revision
                    </button>
                    <details>
                      <summary>Library · {items.length} saved</summary>
                      <div className="revisionList">
                        {items.map((v) => (
                          <button
                            className="wide"
                            key={v.id}
                            onClick={() => openItem(v)}
                          >
                            <span>
                              <b>{v.name}</b> ·{" "}
                              {v.kind === "paused"
                                ? "Resume CPU study"
                                : v.kind}
                              <br />
                              <small>
                                {v.network} · {v.zones} zones · {v.engine}
                                <br />
                                {new Date(v.time * 1000).toLocaleString()}
                              </small>
                            </span>
                          </button>
                        ))}
                      </div>
                    </details>
                  </div>
                  <hr />
                  <button className="wide" onClick={() => show(!crop)}>
                    <Map />
                    {crop ? "Return to network" : "Crop OpenStreetMap"}
                  </button>
                  <button
                    className="wide"
                    onClick={() => change({ network: initial })}
                  >
                    <RotateCcw /> Westbank grid
                  </button>
                  <button
                    className="wide"
                    onClick={() => change({ network: arbon.network })}
                  >
                    Arbon · Switzerland
                  </button>
                  <p>
                    OSM imports retain the largest mutually reachable component.
                    Speeds are approximate. Roads start with one lane per
                    direction and priority junctions.
                  </p>
                  <hr />
                  <details
                    className="roadTools"
                    open={editing}
                    onToggle={(e) => setEditing(e.currentTarget.open)}
                  >
                    <summary>Road inspector</summary>
                    <p>
                      Select a directed road on the map or from the list. The
                      signal applies to its downstream junction.
                    </p>
                    <label>
                      Road
                      <select
                        value={edge}
                        onChange={(e) => setEdge(+e.target.value)}
                      >
                        {net.roads.map((r, i) => (
                          <option value={i} key={i}>
                            #{i} · {roadKey(r)}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label>
                      Speed · {Math.round(road[2] * 3.6)} km/h
                      <input
                        type="range"
                        min={4}
                        max={216}
                        value={Math.round(road[2] * 3.6)}
                        onChange={(e) =>
                          change({
                            network: {
                              ...net,
                              roads: net.roads.map((r, i) =>
                                i === edge
                                  ? [r[0], r[1], +e.target.value / 3.6]
                                  : r,
                              ),
                            },
                          })
                        }
                      />
                    </label>
                    <label>
                      Lanes
                      <input
                        type="number"
                        min="1"
                        max="12"
                        value={net.lanes?.[link] ?? 1}
                        onChange={(e) =>
                          change({
                            network: {
                              ...net,
                              lanes: { ...net.lanes, [link]: +e.target.value },
                            },
                          })
                        }
                      />
                    </label>
                    <label>
                      Signal · junction {road[1]}
                      <input
                        type="checkbox"
                        checked={signals.includes(road[1])}
                        onChange={(e) =>
                          change({
                            network: {
                              ...net,
                              signals: e.target.checked
                                ? [...signals, road[1]]
                                : signals.filter((n) => n !== road[1]),
                            },
                          })
                        }
                      />
                    </label>
                    <p>
                      Lane counts and automatic signal timing apply to SUMO
                      only. Free flow uses nominal speeds.
                    </p>
                  </details>
                  <hr />
                  <h3>Zone connectors</h3>
                  <div className="bar">
                    <button
                      disabled={crop || net.zones.length <= 2}
                      onClick={() => {
                        target(0);
                        change({
                          network: { ...net, zones: net.zones.slice(0, -1) },
                        });
                      }}
                    >
                      − Remove last
                    </button>
                    <button
                      disabled={
                        crop ||
                        net.zones.length >=
                          Math.min(net.points.length, letters.length)
                      }
                      onClick={() => {
                        setEditing(false);
                        target(net.zones.length);
                        change({
                          network: {
                            ...net,
                            zones: [
                              ...net.zones,
                              net.points.findIndex(
                                (_, i) => !net.zones.includes(i),
                              ),
                            ],
                          },
                        });
                      }}
                    >
                      + Add zone
                    </button>
                  </div>
                  <p>
                    Select a zone, then click a junction in the diagram to move
                    it.
                  </p>
                  {net.zones.map((v, i) => (
                    <button
                      disabled={crop}
                      className={"wide " + (zone === i ? "selected" : "")}
                      key={i}
                      onClick={() => {
                        setEditing(false);
                        target(i);
                      }}
                    >
                      <b>{letters[i]}</b> Junction {v}
                    </button>
                  ))}
                  <button
                    className="wide primary"
                    disabled={crop}
                    onClick={() => go(1)}
                  >
                    Configure simulation <ArrowRight />
                  </button>
                </>
              ) : tab < 3 ? (
                <>
                  <label>
                    Traffic engine
                    <select
                      value={cfg.engine}
                      onChange={(e) =>
                        change({
                          engine: e.target.value,
                          ...(e.target.value !== "Meso"
                            ? { segment_length: 98, free_headway: 1.13 }
                            : {}),
                          ...(e.target.value === "Free flow"
                            ? { trucks: 0, reroute: 0, gap: 2.5, headway: 1 }
                            : e.target.value === "Meso"
                              ? { gap: 2.5, headway: 1 }
                              : {}),
                        })
                      }
                    >
                      <option>Free flow</option>
                      <option disabled={!sumo}>Micro</option>
                      <option disabled={!sumo}>Meso</option>
                    </select>
                  </label>
                  <p>
                    {cfg.engine === "Free flow"
                      ? "Fixed speeds and routes. No congestion. " +
                        (sumo ? "" : "SUMO is unavailable.")
                      : "SUMO · 1s steps"}
                  </p>
                  {cfg.engine !== "Free flow" && (
                    <>
                      <label>
                        Truck share (%)
                        <input
                          type="number"
                          min={0}
                          max={100}
                          value={cfg.trucks ?? 0}
                          onChange={(e) => change({ trucks: +e.target.value })}
                        />
                      </label>
                      <label>
                        Reroute interval (s)
                        <input
                          type="number"
                          min={0}
                          max={3600}
                          value={cfg.reroute ?? 0}
                          onChange={(e) => change({ reroute: +e.target.value })}
                        />
                      </label>
                      <p>Enter 0 for fixed routes.</p>
                      {!!cfg.reroute && (
                        <p>
                          Adaptive route studies measure all links (512
                          maximum). Route features remain nominal. Temporary
                          incidents require fixed routing.
                        </p>
                      )}
                    </>
                  )}
                  <details className="trainingOptions">
                    <summary>Demand &amp; driver settings</summary>
                    <label>
                      Departure window (%)
                      <input
                        type="number"
                        min={1}
                        max={100}
                        value={cfg.departure_percent ?? 75}
                        onChange={(e) =>
                          change({ departure_percent: +e.target.value })
                        }
                      />
                    </label>
                    <p>
                      Trips depart during the first{" "}
                      {Math.max(
                        1,
                        Math.floor(
                          (cfg.horizon * (cfg.departure_percent ?? 75)) / 100,
                        ),
                      )}{" "}
                      seconds.
                    </p>
                    {(["departure_alpha", "departure_beta"] as const).map(
                      (key, i) => (
                        <label key={key}>
                          Departure {i ? "β" : "α"}
                          <input
                            type="number"
                            min={0.1}
                            max={50}
                            step="any"
                            value={cfg[key] ?? 1}
                            onChange={(e) => change({ [key]: +e.target.value })}
                          />
                        </label>
                      ),
                    )}
                    <Profile
                      alpha={cfg.departure_alpha ?? 1}
                      beta={cfg.departure_beta ?? 1}
                    />
                    <label>
                      OD concentration
                      <input
                        type="number"
                        step="any"
                        min={0.05}
                        max={100}
                        value={cfg.concentration ?? 1.5}
                        onChange={(e) =>
                          change({ concentration: +e.target.value })
                        }
                      />
                    </label>
                    <p>
                      Lower values concentrate trips on fewer origin–destination
                      pairs.
                    </p>
                    {cfg.engine === "Micro" ? (
                      <>
                        <label>
                          Car headway (s)
                          <input
                            type="number"
                            step="any"
                            min={1}
                            max={5}
                            value={cfg.headway ?? 1}
                            onChange={(e) =>
                              change({ headway: +e.target.value })
                            }
                          />
                        </label>
                        <label>
                          Minimum gap (m)
                          <input
                            type="number"
                            step="any"
                            min={0.5}
                            max={15}
                            value={cfg.gap ?? 2.5}
                            onChange={(e) => change({ gap: +e.target.value })}
                          />
                        </label>
                      </>
                    ) : cfg.engine === "Meso" ? (
                      <>
                        <label>
                          Segment length (m)
                          <input
                            type="number"
                            min={10}
                            max={1000}
                            step="any"
                            value={cfg.segment_length ?? 98}
                            onChange={(e) =>
                              change({ segment_length: +e.target.value })
                            }
                          />
                        </label>
                        <label>
                          Free-flow headway (s)
                          <input
                            type="number"
                            min={0.2}
                            max={10}
                            step="any"
                            value={cfg.free_headway ?? 1.13}
                            onChange={(e) =>
                              change({ free_headway: +e.target.value })
                            }
                          />
                        </label>
                      </>
                    ) : (
                      <p>Select Micro to adjust car headway and gap.</p>
                    )}
                  </details>
                  <label>
                    Duration (s)
                    <input
                      type="number"
                      min={60}
                      max={3600}
                      value={cfg.horizon}
                      onChange={(e) => change({ horizon: +e.target.value })}
                    />
                  </label>
                  <label>
                    Snapshot interval (s)
                    <input
                      type="number"
                      min={1}
                      max={cfg.horizon}
                      value={cfg.cadence}
                      onChange={(e) => change({ cadence: +e.target.value })}
                    />
                  </label>
                  <p>
                    {cfg.cadence > 0 && cfg.cadence <= cfg.horizon
                      ? Math.floor(cfg.horizon / cfg.cadence) +
                        " snapshots · last at " +
                        Math.floor(cfg.horizon / cfg.cadence) * cfg.cadence +
                        "s"
                      : "Choose an interval within the simulation."}
                  </p>
                  <label>
                    Seed
                    <input
                      type="number"
                      min="0"
                      max="10000000"
                      value={cfg.seed}
                      onChange={(e) => change({ seed: +e.target.value })}
                    />
                  </label>
                  <label>
                    {tab === 2 ? "Center demand" : "Requested trips"}
                    <input
                      aria-label="Demand"
                      type="number"
                      min={1}
                      max={2000}
                      value={cfg.demand}
                      onChange={(e) => change({ demand: +e.target.value })}
                    />
                  </label>
                  {tab === 1 ? (
                    <>
                      <button
                        className="primary wide"
                        onClick={() => action("run")}
                      >
                        <Play /> Run scenario
                      </button>
                      <button className="wide" onClick={() => action("export")}>
                        <Download /> {sumo ? "SUMO project" : "SUMO source ZIP"}
                      </button>
                      <p>
                        {!sumo && "Run netconvert after extraction. "}
                        {cfg.engine === "Free flow"
                          ? "Green links carry 1–3 vehicles, red links carry 4 or more."
                          : "Vehicle playback uses one-second positions. Snapshot interval sets model inputs."}
                      </p>
                    </>
                  ) : (
                    <>
                      <label>
                        Training cases
                        <input
                          type="number"
                          min={4}
                          max={512}
                          value={size}
                          onChange={(e) => count(+e.target.value)}
                        />
                      </label>
                      <label>
                        Held-out cases
                        <input
                          type="number"
                          min={1}
                          max={64}
                          value={test}
                          onChange={(e) => setTest(+e.target.value)}
                        />
                      </label>
                      <div className="sweep">
                        <small>EXPERIMENT GRID</small>
                        <label>
                          Training sizes
                          <input
                            value={sizeGrid}
                            placeholder={Math.floor(size / 2) + ", " + size}
                            onChange={(e) => setSizeGrid(e.target.value)}
                          />
                        </label>
                        <label>
                          Input intervals (s)
                          <input
                            value={timeGrid}
                            placeholder={"5, " + cfg.cadence + ", 60"}
                            onChange={(e) => setTimeGrid(e.target.value)}
                          />
                        </label>
                        <p>
                          Separate values with commas. The full training size
                          and current cadence are always included. Clear both
                          fields for defaults.
                        </p>
                        {gridError ? (
                          <p role="alert">{gridError}</p>
                        ) : (
                          <>
                            <b>
                              {cells} combinations · {cells * (neural ? 7 : 5)}{" "}
                              scores
                            </b>
                            <p>
                              n = {sizes?.join(", ")} · {intervals?.join(", ")}{" "}
                              s<br />
                              {size + test} scenarios · up to{" "}
                              {(cells * (neural ? 7 : 5) + 1) * test} replays
                            </p>
                          </>
                        )}
                        <button
                          onClick={() => {
                            setSizeGrid("");
                            setTimeGrid("");
                          }}
                        >
                          Reset grid
                        </button>
                      </div>
                      <label>
                        ST-GNN + diffusion
                        <input
                          type="checkbox"
                          checked={neural}
                          onChange={(e) => deep(e.target.checked)}
                        />
                      </label>
                      {neural && (
                        <section className="trainingOptions">
                          <small>NEURAL TRAINING · CPU</small>
                          {(
                            [
                              ["graph_epochs", "ST-GNN epochs", 1, 1000],
                              ["diffusion_epochs", "Diffusion epochs", 1, 1000],
                              ["batch", "Batch size", 1, 512],
                              ["rate", "Learning rate", 0.000001, 0.1],
                            ] as const
                          ).map(([key, title, min, max]) => (
                            <label key={key}>
                              {title}
                              <input
                                type="number"
                                required
                                min={min}
                                max={max}
                                step={key === "rate" ? "any" : 1}
                                value={training_config[key] || ""}
                                onChange={(e) =>
                                  setTraining({
                                    ...training_config,
                                    [key]: +e.target.value,
                                  })
                                }
                              />
                            </label>
                          ))}
                          <p>
                            {(
                              cells *
                              (training_config.graph_epochs +
                                training_config.diffusion_epochs)
                            ).toLocaleString()}{" "}
                            total epochs across all fits. CPU checkpoints every
                            10 epochs and at each fit’s end.
                          </p>
                          <button
                            className="wide"
                            onClick={() => setTraining(defaults)}
                          >
                            Reset training settings
                          </button>
                        </section>
                      )}
                      <p>
                        Score every fit on the same five-second clock. Demand
                        varies ±50%. {test} held-out cases. Each point estimate
                        runs through the selected engine again. Mean and ridge
                        included.
                      </p>
                      <button
                        className="primary wide"
                        disabled={!!gridError}
                        onClick={() => action("study")}
                      >
                        Train & compare <ArrowRight />
                      </button>
                    </>
                  )}
                </>
              ) : (
                <>
                  {result && (
                    <button
                      className="wide"
                      onClick={() => {
                        const settings = result.settings as SavedConfig;
                        restore(
                          settings,
                          settings.project || settings.network.source,
                        );
                      }}
                    >
                      Restore study settings
                    </button>
                  )}
                  {history.map((id) => (
                    <button key={id} className="wide" onClick={() => load(id)}>
                      {items.find((v) => v.id === id)?.name || "Study"} /{" "}
                      {id.slice(0, 8)}
                    </button>
                  ))}
                  <button className="wide primary" onClick={() => go(2)}>
                    Experiments <ArrowRight />
                  </button>
                </>
              )}
            </fieldset>
          )}
          {job && (
            <button
              onClick={async () => {
                try {
                  await api("study/" + job + "/cancel", {});
                  note("Stopping after the current step…");
                } catch (e) {
                  note(String(e));
                }
              }}
            >
              Cancel study
            </button>
          )}
          {msg && <p role="status">{msg}</p>}
        </aside>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<Root />);
