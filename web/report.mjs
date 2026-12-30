import { build } from "vite";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
const [{ output }] = await build({
  configFile: false,
  build: {
    write: false,
    lib: { entry: "src/report.tsx", name: "TrafficHub", formats: ["iife"] },
  },
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
});
const js = output
  .find((v) => v.type === "chunk")
  .code.replaceAll(/<\/script/gi, "<\\/script");
mkdirSync("../demo", { recursive: true });
writeFileSync(
  "../demo/Paired-replay.html",
  `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TrafficHub · Arbon paired replay</title><style>${readFileSync("src/style.css", "utf8")}
.studyReport{max-width:880px;margin:4vh auto;padding:0 14px 36px}
.studyReport>.bar{padding:14px 0;border-bottom:1px solid var(--line)}
.studyReport h1{font-size:clamp(30px,5vw,46px);letter-spacing:-.045em;margin:32px 0 12px}
.studyReport p{font-size:14px}
.studyReport a{color:#157467}
</style><body><div id="root"></div><script>${js}</script></body></html>`,
);
