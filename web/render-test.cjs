const fs = require("node:fs");
const ts = require("typescript");
const assert = require("node:assert");
const { renderToStaticMarkup } = require("react-dom/server");
const React = require("react");
const fixture = JSON.parse(fs.readFileSync("../pilot.json", "utf8"));
const html = fs.readFileSync("../demo/index.html", "utf8");
const pilot = JSON.parse(html.split("window.pilot=")[1].split("</script>")[0]);
assert.deepStrictEqual(pilot.result, fixture);
assert.equal(pilot.frames.length, 40);
const pairedModule = {};
new Function(
  "require",
  "exports",
  ts.transpileModule(fs.readFileSync("src/PairedLab.tsx", "utf8"), {
    compilerOptions: {
      jsx: ts.JsxEmit.ReactJSX,
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  }).outputText,
)(
  (name) =>
    name === "./evaluation" ? require("./src/evaluation.ts") : require(name),
  pairedModule,
);
const source = fs
  .readFileSync("src/main.tsx", "utf8")
  .split("createRoot(document")[0];
const code = ts.transpileModule(source, {
  compilerOptions: {
    esModuleInterop: true,
    jsx: ts.JsxEmit.ReactJSX,
    module: ts.ModuleKind.CommonJS,
    target: ts.ScriptTarget.ES2022,
  },
}).outputText;
const {
  Diagram,
  Results,
  Transfer,
  EpochPanel,
  Matrix,
  FreshSimulation,
  Counterfactual,
  Streets,
} = new Function(
  "require",
  "exports",
  "window",
  code +
    "\nreturn {Diagram,Results,Transfer,EpochPanel,Matrix,FreshSimulation,Counterfactual,Streets}",
)(
  (name) =>
    name === "./PairedLab"
      ? pairedModule
      : name === "./impact" || name === "./queue" || name === "./evaluation"
        ? require("./src/" + name + ".ts")
        : name.endsWith(".css")
          ? {}
          : require(name.endsWith(".json") ? "./src/" + name : name),
  {},
  { pilot },
);
for (const infer of [false, true]) {
  const result = renderToStaticMarkup(
    React.createElement(Results, { r: fixture, infer }),
  );
  assert(result.includes(infer ? "Case MAE" : "Traffic replay"));
  assert(
    result.includes(
      infer ? "Replay time" : fixture.rows[0].replay.mae.toFixed(4),
    ),
  );
  assert(result.includes("True OD rerun"));
  assert(!result.includes("NaN"));
}
const svg = renderToStaticMarkup(
  React.createElement(Diagram, {
    net: fixture.settings.network,
    frame: pilot.frames[15],
  }),
);
assert(svg.includes("Junction") && !svg.includes("NaN"));
console.log("Network, playback, comparison and inference markup passed");
const arbon = require("../results/arbon-refit.json");
const pack = require("../recordings/Arbon.json");
const decode = (key) =>
  JSON.parse(require("node:zlib").gunzipSync(Buffer.from(pack[key], "base64")));
const scene = decode("scene");
for (const id of ["0/-1", "0/0"]) {
  const caption = id === "0/-1" ? "Original OD" : "Predicted OD";
  const road = renderToStaticMarkup(
    React.createElement(Streets, {
      data: { ...scene, step: 5, frames: decode(id) },
      second: 200,
      zoom: 1,
      center: [350, 450],
      caption,
      move: () => {},
    }),
  );
  assert(
    road.includes("Vehicle ") &&
      road.includes(caption) &&
      road.includes("polyline") &&
      !road.includes("NaN"),
  );
}
const transfer = renderToStaticMarkup(React.createElement(Transfer));
assert(transfer.includes("Transferred") && transfer.includes("16.165"));
const logs = renderToStaticMarkup(
  React.createElement(EpochPanel, { records: arbon.training }),
);
assert(logs.includes("Epoch 220/220") && logs.includes("loss"));
const choice = renderToStaticMarkup(
  React.createElement(Results, { r: arbon, infer: true, jobId: "pilot" }),
);
assert(choice.includes("Held-out case") && choice.includes("Redraw"));
console.log(
  "Arbon pose layers, redraw, epoch log and cross-network panel passed",
);
const lab = renderToStaticMarkup(
  React.createElement(Counterfactual, {
    cfg: fixture.settings,
    visible: true,
    configure: () => {},
  }),
);
assert(
  lab.includes("Counterfactual Lab") &&
    lab.includes("Braess") &&
    lab.includes("Test OD transfer"),
);
for (const dataset of ["Arbon", "Micro", "Meso"]) {
  const movie = JSON.parse(
    require("node:zlib").gunzipSync(
      Buffer.from(
        require("../recordings/" + dataset + ".json").scene,
        "base64",
      ),
    ),
  );
  const [x, y, u, v] = movie.bounds;
  const px = Math.min(600 / (u - x + 30), 400 / (v - y + 30));
  const frames = movie.frames;
  let index = frames.findIndex(
    (frame) =>
      frame.some((v, i) => i % 5 === 4 && v >= 25) &&
      frame.some((v, i) => i % 5 === 4 && v < 25),
  );
  if (index < 0) index = frames.findIndex((f) => f.length > 0);
  assert(index >= 0);
  for (const marker of [0, 10, 16, 24]) {
    const slow = marker === 10;
    const markup = renderToStaticMarkup(
      React.createElement(Streets, {
        data: movie,
        second: movie.step * (index + 1),
        zoom: 1,
        center: [(x + u) / 2, (y + v) / 2],
        caption: dataset,
        marker,
        slow,
        move: () => {},
      }),
    );
    const symbols = Array.from(
      markup.matchAll(/translate\(0 2.55\) scale\(([\d.]+)\)/g),
    );
    assert.equal(
      symbols.length,
      frames[index].filter((v, i) => i % 5 === 4 && (!slow || v < 25)).length,
    );
    if (!symbols.length) {
      assert(slow);
      continue;
    }
    assert(
      Math.abs(Number(symbols[0][1]) * px * 5.1 - Math.max(marker, px * 5.1)) <
        1e-6,
    );
  }
  console.log(
    dataset,
    "at 600×400, old vehicle height",
    (px * 5.1 * 3).toFixed(1),
    "px → clear mode 16 px",
  );
}

for (const n of [2, 3, 4, 5, 6, 7, 8]) {
  const html = renderToStaticMarkup(
    React.createElement(Matrix, {
      data: Array(n * (n - 1)).fill(5),
      title: "Trips",
      max: 10,
    }),
  );
  assert.equal((html.match(/<span/g) || []).length, n * n);
}
assert(
  renderToStaticMarkup(
    React.createElement(FreshSimulation, { id: "test", row: 5 }),
  ).includes("New simulation"),
);
assert(
  renderToStaticMarkup(React.createElement(Transfer, { items: [] })).includes(
    "Compare networks",
  ),
);
console.log(
  "Dynamic matrices, checkpoint controls and saved transfer rendered",
);

const customLog = renderToStaticMarkup(
  React.createElement(EpochPanel, {
    records: [
      {
        model: "ST-GNN",
        step: 5,
        size: 10,
        epoch: 1,
        epochs: 4,
        loss: 0.5,
        batch: 3,
        rate: 0.0012,
        compute: "cpu",
      },
    ],
  }),
);
assert(customLog.includes("batch ≤3") && customLog.includes("lr 0.0012"));
console.log("Custom training schedule rendered");
assert(
  transfer.includes("Cross-city replay") &&
    transfer.includes("Ingolstadt") &&
    transfer.includes("Route MLP"),
);

assert(
  transfer.includes("Route GNN") &&
    transfer.includes("Graph diffusion") &&
    transfer.includes("Diffusion check"),
);
assert(
  transfer.includes("Interval score") &&
    transfer.includes("Clean demand") &&
    transfer.includes("Velocity"),
);
console.log("Graph transfer and calibration reports rendered");

const pairedReport = renderToStaticMarkup(
  React.createElement(pairedModule.PairedLab, {
    ...require("../results/paired-arbon.json"),
    recorded: true,
  }),
);
assert(
  pairedReport.includes("0.22079") &&
    pairedReport.includes("0.22119") &&
    pairedReport.includes("7 wins") &&
    pairedReport.includes("0.774"),
);
for (const [initialMetric, x, y] of [
  ["timing", "3.96902", "5.01985"],
  ["counts", "3.09259", "2.75694"],
]) {
  const html = renderToStaticMarkup(
    React.createElement(pairedModule.PairedLab, {
      ...require("../results/paired-arbon.json"),
      recorded: true,
      initialMetric,
    }),
  );
  if (
    !html.includes("Shaded area") ||
    !html.includes(x + "<") ||
    !html.includes(y + "<") ||
    html.includes("NaN")
  )
    throw Error(initialMetric);
}
const roadsReport = renderToStaticMarkup(
  React.createElement(pairedModule.PairedLab, {
    ...require("../results/paired-arbon.json"),
    recorded: true,
    initialMetric: "spatial",
  }),
);
for (const label of [
  "36.37012",
  "43.27398",
  "33.39",
  "49.66",
  "Inspect directed road",
  "Candidate minus observed occupancy share by road",
])
  assert(roadsReport.includes(label), label);
assert(!/NaN|Infinity/.test(roadsReport));
const jointReport = renderToStaticMarkup(
  React.createElement(pairedModule.PairedLab, {
    ...require("../results/paired-arbon.json"),
    recorded: true,
    initialMetric: "joint",
  }),
);
for (const label of [
  "67.77770",
  "76.63020",
  "Try a two-road swap",
  "Road minimum",
  "Time minimum",
])
  assert(jointReport.includes(label), label);
assert(!/NaN|Infinity/.test(jointReport));
