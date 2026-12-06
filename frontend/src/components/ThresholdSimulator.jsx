import { useState } from "react";
import ErrorBanner from "./ErrorBanner";
import InfoHint from "./InfoHint";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

const MIN = 0.01;
const MAX = 0.99;
const MINUS = "−";

const SCALE_NOTE =
  "The slider displays the equivalent probability threshold for readability. Internally, fraud decisions are evaluated " +
  "against the corresponding log-odds threshold.";

// Metrics from confusion counts; fraud is the positive class.
function metrics({ tp, fp, fn, tn }) {
  const alerts = tp + fp;
  const precision = alerts ? tp / alerts : null;
  const recall = tp + fn ? tp / (tp + fn) : null;
  const f1 = precision && recall ? (2 * precision * recall) / (precision + recall) : precision === null ? null : 0;
  return { alerts, precision, recall, fp, fpr: fp + tn ? fp / (fp + tn) : null, f1 };
}

// Precision (and so F1) is undefined when no transaction is flagged: shown as N/A.
const NOT_APPLICABLE = "N/A";
const pct = (value, digits = 1) => (value === null ? NOT_APPLICABLE : `${(value * 100).toFixed(digits)}%`);

function signed(value, digits, unit = "") {
  if (value === null || !Number.isFinite(value)) return "—";
  const rounded = Number(value.toFixed(digits));
  if (rounded === 0) return "0";
  const magnitude = Math.abs(rounded).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return `${rounded > 0 ? "+" : MINUS}${magnitude}${unit}`;
}

const diff = (a, b) => (a === null || b === null ? null : b - a);

// Percentage-point change between the DISPLAYED values, so the change always
// matches the two numbers shown beside it (82.0% → 67.3% is −14.7 pp).
function ppChange(a, b, digits) {
  if (a === null || b === null) return null;
  const shown = (v) => Number((v * 100).toFixed(digits));
  return shown(b) - shown(a);
}

// Only recall and false-alarm rows get a colour, and only for the direction of
// change; every other change is grey. Neither direction is called "better".
const TONE_RULES = {
  recall: (d) => (d > 0 ? "up-good" : "up-cost"),
  fp: (d) => (d > 0 ? "up-cost" : "up-good"),
  fpr: (d) => (d > 0 ? "up-cost" : "up-good"),
};

const ROWS = [
  { key: "alerts", label: "Fraud alerts", value: (m) => m.alerts.toLocaleString(), change: (a, b) => signed(diff(a.alerts, b.alerts), 0) },
  { key: "recall", label: "Recall", value: (m) => pct(m.recall), change: (a, b) => signed(ppChange(a.recall, b.recall, 1), 1, " pp") },
  { key: "precision", label: "Precision", value: (m) => pct(m.precision), change: (a, b) => signed(ppChange(a.precision, b.precision, 1), 1, " pp") },
  { key: "fp", label: "False positives", value: (m) => m.fp.toLocaleString(), change: (a, b) => signed(diff(a.fp, b.fp), 0) },
  { key: "fpr", label: "FPR", value: (m) => pct(m.fpr, 3), change: (a, b) => signed(ppChange(a.fpr, b.fpr, 3), 3, " pp") },
  {
    key: "f1",
    label: "F1",
    value: (m) => (m.f1 === null ? NOT_APPLICABLE : m.f1.toFixed(4)),
    change: (a, b) => signed(a.f1 === null || b.f1 === null ? null : Number(b.f1.toFixed(4)) - Number(a.f1.toFixed(4)), 4),
  },
];

function changeTone(key, a, b) {
  const d = diff(a[key], b[key]);
  if (!TONE_RULES[key] || d === null || Math.abs(d) < 1e-12) return "neutral";
  return TONE_RULES[key](d);
}

// "Lowering the threshold increases recall from 76.8% to 80.0%, ..." from the current values.
function tradeOffSentence(lowering, a, b) {
  const verb = (before, after) => (after > before ? "increases" : after < before ? "reduces" : "leaves unchanged");
  const part = (name, before, after, format) => {
    // Precision is undefined when no transaction is flagged: say so instead of comparing.
    if (after === null || before === null) return `makes ${name} not applicable because no transactions are flagged`;
    return after === before
      ? `leaves ${name} unchanged at ${format(before)}`
      : `${verb(before, after)} ${name} from ${format(before)} to ${format(after)}`;
  };
  const parts = [
    part("fraud detection (recall)", a.recall, b.recall, (v) => pct(v)),
    part("false positives", a.fp, b.fp, (v) => v.toLocaleString()),
    part("precision", a.precision, b.precision, (v) => pct(v)),
  ];
  return `${lowering ? "Lowering" : "Raising"} the threshold ${parts[0]}, ${parts[1]} and ${parts[2]}.`;
}

// What-if view of the fraud threshold on the stored, already-scored common
// test set. Read-only: nothing here changes the model, the registry or the
// official (validation-selected) threshold, and nothing is saved.
function Simulator({ data }) {
  const official = data.official;
  const grid = data.grid;
  // null = the official threshold (exact counts from the API).
  const [simulated, setSimulated] = useState(null);

  function move(value) {
    // Within half a slider step of the official value: snap back to it.
    setSimulated(Math.abs(value - official.probability) < 0.0005 ? null : value);
  }

  const atOfficial = simulated === null;
  const officialMetrics = metrics(official);
  const index = atOfficial ? null : Math.round((simulated - grid.probability[0]) * 1000);
  const simulatedCounts = atOfficial
    ? official
    : { tp: grid.tp[index], fp: grid.fp[index], fn: grid.fn[index], tn: grid.tn[index] };
  const simulatedMetrics = metrics(simulatedCounts);
  const shown = simulated ?? official.probability;
  const marker = ((official.probability - MIN) / (MAX - MIN)) * 100;

  return (
    <>
      <div className="simulation-warning" role="note">
        <strong>Simulation only — changing this control does not modify the active model or official threshold.</strong>
        <span>Official results continue to use the validation-selected threshold.</span>
      </div>
      <p className="muted table-note simulator-context">
        {data.scope}: {data.transactions.toLocaleString()} transactions · {data.frauds} known frauds
      </p>
      <p className="muted table-note">
        Lower thresholds may increase fraud detection, but can also increase alert volume and false positives.
      </p>

      <div className="simulator-slider">
        <div className="simulator-marker" style={{ left: `${marker}%` }} aria-hidden="true">
          <span>Official {official.probability.toFixed(3)}</span>
        </div>
        <input
          type="range"
          min={MIN}
          max={MAX}
          step={0.001}
          value={shown}
          onChange={(e) => move(Number(e.target.value))}
          aria-label="Simulated fraud probability threshold"
          aria-valuetext={`${shown.toFixed(3)}${atOfficial ? ", official threshold" : ""}`}
          style={{ width: "100%" }}
        />
        <div className="simulator-scale muted"><span>{MIN.toFixed(2)}</span><span>{MAX.toFixed(2)}</span></div>
      </div>
      <div className="threshold-row">
        <p className="muted">
          Simulated threshold <strong>{shown.toFixed(3)}</strong>
          {atOfficial && " · Official"} <InfoHint text={SCALE_NOTE} />
        </p>
        {!atOfficial && (
          <button type="button" className="chip" onClick={() => setSimulated(null)}>Reset to official threshold</button>
        )}
      </div>

      <div className="table-wrap">
        <table className="simulator-table">
          <thead>
            <tr><th>Metric</th><th className="num">Official</th><th className="num">Simulated</th><th className="num change-col">Δ from official</th></tr>
          </thead>
          <tbody>
            {[
              {
                key: "threshold",
                label: "Threshold",
                official: official.probability.toFixed(3),
                simulated: shown.toFixed(3),
                change: signed(Number(shown.toFixed(3)) - Number(official.probability.toFixed(3)), 3),
                tone: "neutral",
              },
              ...ROWS.map((r) => ({
                key: r.key,
                label: r.label,
                official: r.value(officialMetrics),
                simulated: r.value(simulatedMetrics),
                change: r.change(officialMetrics, simulatedMetrics),
                tone: changeTone(r.key, officialMetrics, simulatedMetrics),
              })),
            ].map((row) => {
              const change = atOfficial ? "—" : row.change;
              const tone = atOfficial ? "neutral" : row.tone;
              return (
                <tr key={row.key}>
                  <td>{row.label}</td>
                  <td className="num">{row.official}</td>
                  <td className="num">
                    {row.simulated}
                    {/* Narrow screens: the change sits beside the value instead of in its own column. */}
                    {!atOfficial && <span className={`inline-change change ${tone}`}> ({change})</span>}
                  </td>
                  <td className={`num change change-col ${tone}`}>{change}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {!atOfficial && (
        <p className="trade-off-summary">{tradeOffSentence(shown < official.probability, officialMetrics, simulatedMetrics)}</p>
      )}
      <p className="muted table-note">
        Held-out test labels are used only to illustrate post-evaluation operating trade-offs; they are not used for threshold
        selection.
      </p>
    </>
  );
}

export default function ThresholdSimulator() {
  const { data, error, loading } = useApi(api.thresholdImpact);
  return (
    <details className="panel metadata-section">
      <summary>Threshold impact simulator</summary>
      {loading && <p className="muted">Loading…</p>}
      {error && <ErrorBanner error={error} title="Could not load the stored test scores." />}
      {data && <Simulator data={data} />}
    </details>
  );
}
