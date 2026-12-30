import { createRoot } from "react-dom/client";
import { PairedLab } from "./PairedLab";
import pilot from "../../results/paired-arbon.json";
createRoot(document.getElementById("root")!).render(
  <div className="studyReport">
    <div className="bar">
      <b>TrafficHub</b>
      <small>RESEARCH / ARBON, CH</small>
    </div>
    <h1>Traffic replay, case by case</h1>
    <p>
      Seven models · 3 training sizes × 3 sampling intervals · 12 held-out
      simulations. Each predicted OD matrix was rerun in SUMO Micro. Errors are
      measured every five seconds.
    </p>
    <PairedLab initialMetric="joint" recorded {...pilot} />
    <h2>Experiment design</h2>
    <p>
      We compared ST-GNN with ridge at 32 training simulations and 13-second
      inputs before exploring the grid. Each pair shares a demand scenario and
      replay seed. The two-sided sign test and bootstrap describe different
      aspects of the comparison.
    </p>
    <p>
      The study uses simulated traffic on simplified Arbon roads. Departures
      follow Beta(2, 4) over the first 135 seconds of a 180-second horizon. One
      model initialization limits conclusions about training variability.
    </p>
    <p>
      Road geometry © OpenStreetMap contributors · ODbL ·{" "}
      <a href="https://www.openstreetmap.org/copyright">Map attribution</a>
    </p>
  </div>,
);
