const fs = require("node:fs");
const result = require("../results/arbon-refit.json");
const frames = require("../results/arbon-frames.json");
if (
  frames.length !== 40 ||
  frames.some((row) => row.length !== result.settings.network.roads.length)
)
  throw Error("Invalid recording");
const page = fs.readFileSync("dist/index.html", "utf8");
const movies = {};
fs.mkdirSync("dist/traces", { recursive: true });
for (const [name, value] of Object.entries(
  require("../recordings/Arbon.json"),
)) {
  const file = "/traces/" + name.replace("/", "_") + ".gzdata";
  fs.writeFileSync("dist" + file, Buffer.from(value, "base64"));
  movies[name] = file;
}
const data = JSON.stringify({
  result,
  frames,
  movies,
}).replaceAll("<", "\\u003c");
const url = process.env.ODLAB_SUPABASE_URL,
  key = process.env.ODLAB_PUBLISHABLE_KEY;
if (
  (url || key) &&
  (!/^https:\/\/[a-z0-9-]+\.supabase\.co$/.test(url) ||
    !/^sb_publishable_[a-zA-Z0-9_-]+$/.test(key))
)
  throw Error("Invalid public configuration");
const cloud = url ? "window.odCloud=" + JSON.stringify({ url, key }) + ";" : "";
fs.writeFileSync(
  "dist/index.html",
  page.replace(
    "<head>",
    () => "<head><script>" + cloud + "window.pilot=" + data + "</script>",
  ),
);

// Offer a directly linkable, self-contained evaluation alongside the console.
require("node:child_process").execFileSync(process.execPath, ["report.mjs"]);
fs.copyFileSync("../demo/Paired-replay.html", "dist/replay.html");
