import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import AnomalyScoreChart from "../components/AnomalyScoreChart";
import StateView from "../components/StateView";
import Section from "../components/Section";
import BankSelector from "../components/BankSelector";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { bankName, ms, num } from "../evaluationFormat";

const SCALES = [
  { key: "share", label: "% of class" },
  { key: "count", label: "Transaction count" },
];

// A transaction is flagged when its score is strictly above the threshold,
// the rule of both detectors (AE: error > t; Isolation Forest: -decision > 0).
function evaluateThreshold(scores, labels, threshold) {
  let flagged = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < scores.length; i += 1) {
    const predicted = scores[i] > threshold;
    const actual = labels[i] === 1;
    if (predicted && actual) tp += 1;
    else if (predicted) fp += 1;
    else if (actual) fn += 1;
    else tn += 1;
    if (predicted) flagged += 1;
  }
  return {
    flagged,
    tp,
    fp,
    fn,
    precision: flagged ? tp / flagged : 0,
    recall: tp + fn ? tp / (tp + fn) : 0,
    fpr: fp + tn ? fp / (fp + tn) : 0,
  };
}

function Badge({ tone, children }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

// Reconstruction errors span several orders of magnitude, so the AE is shown
// and thresholded on a log10 axis; the Isolation Forest score is linear.
function axisFor(detector) {
  if (detector?.kind === "federated_ae") {
    return {
      to: (v) => Math.log10(Math.max(v, 1e-6)),
      from: (a) => 10 ** a,
      binWidth: 0.02,
      tickStep: 0.5,
      formatTick: (a) => { const v = 10 ** a; return v >= 10 ? v.toFixed(0) : v.toPrecision(2); },
      label: "Reconstruction error (log scale, higher = more unusual)",
    };
  }
  return { to: (v) => v, from: (a) => a, binWidth: 0.01, tickStep: 0.05, formatTick: (a) => a.toFixed(2),
    label: "Anomaly score (higher = more unusual)" };
}

function formatThreshold(value) {
  return Math.abs(value) >= 10 ? value.toFixed(2) : value.toPrecision(4);
}

const DETECTOR_TITLE = {
  local_if: (d) => `Local Isolation Forest · ${bankName(d.model_bank)}`,
  federated_ae: () => "Federated autoencoder",
  central_if: () => "Central Isolation Forest",
};

// Operational summary of the detector scoring this institution; the
// training partition, seed and threshold rule sit in "Detector details".
function DetectorPanel({ detector, threshold, isDefault, scope }) {
  const title = (DETECTOR_TITLE[detector.kind] ?? (() => detector.name))(detector);
  return (
    <div className="panel">
      <h3>Active detector · {title}</h3>
      <div className="bank-stat">
        <span>Training scope</span>
        <strong>{detector.kind === "local_if" ? "Selected institution only" : detector.training}</strong>
      </div>
      <div className="bank-stat"><span>Anomaly score</span><strong>Higher = more unusual</strong></div>
      <div className="bank-stat">
        <span>Current threshold</span>
        <strong>{formatThreshold(threshold)} <span className="muted">· {isDefault ? "default" : "adjusted"}</span></strong>
      </div>
      <div className="bank-stat"><span>Status</span><strong><Badge tone="pass">Active</Badge></strong></div>
      <details className="card-details">
        <summary>Detector details</summary>
        <div className="bank-stat"><span>Training</span><strong>{detector.training}</strong></div>
        {detector.partition && <div className="bank-stat"><span>Training data</span><strong>{detector.partition}</strong></div>}
        <div className="bank-stat"><span>Score</span><strong>{detector.score}</strong></div>
        <div className="bank-stat"><span>Default threshold</span><strong>{formatThreshold(detector.threshold)} · {detector.threshold_method}</strong></div>
        {detector.alert_budget != null && (
          <div className="bank-stat"><span>Alert budget</span><strong>{(detector.alert_budget * 100).toFixed(2)}% of training transactions</strong></div>
        )}
        {scope && <div className="bank-stat"><span>Evaluation data</span><strong>{scope}</strong></div>}
        {detector.run_id && <div className="bank-stat"><span>Run ID</span><strong>{detector.run_id}</strong></div>}
      </details>
    </div>
  );
}

function percent(value, digits = 2) {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(digits)}%`;
}

// The active detector against the other Isolation Forest on this bank's test slice.
function BankComparison({ data }) {
  const rows = data.comparison;
  if (!rows) return null;
  return (
    <div className="panel">
      <h3>Compared with the central baseline · {bankName(data.detector.bank)}</h3>
      <div className="table-scroll" role="region" aria-label="Detector comparison for this bank" tabIndex={0}>
        <table>
          <thead>
            <tr><th>Detector</th><th>PR-AUC</th><th>ROC-AUC</th><th>Dual-flag precision</th><th>Flag rate</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.detector} className={r.role === "central baseline" ? "baseline-row" : ""}>
                <th scope="row">{r.detector}<span className="muted"> · {selectionWording(r.role)}</span></th>
                <td>{num(r.pr_auc)}</td>
                <td>{num(r.roc_auc)}</td>
                <td>{num(r.critical_precision)}</td>
                <td>{percent(r.flag_rate)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted table-note">
        Default cutoff of each detector on {data.rows_scope}. This slice holds {rows[0].frauds} known frauds, so these
        bank-level figures are noisy; the comparison over every scenario and run is below. Dual-flag = flagged by
        both the federated classifier and the anomaly detector.
      </p>
    </div>
  );
}

const POINT_LABEL = { default: 'Default (contamination="auto")', budget: "Same alert budget" };
// The prototype selects an active detector rather than deploying one. The
// API and the pre-specified PLAN records keep their own wording; only the
// display is reworded.
function selectionWording(text) {
  if (!text) return text;
  return String(text)
    .replace(/\bdeployment decision\b/gi, "selection decision")
    .replace(/\bdeployed\b/gi, "active")
    .replace(/\bdeploy\b/gi, "select")
    .replace(/\b(\d+) seeds\b/g, "$1 runs");
}

// Display names for the evaluation metrics; the result files keep their own.
const METRIC_LABEL = {
  "Critical precision": "Dual-flag precision",
  "Critical precision (default)": "Dual-flag precision (default)",
  "Critical precision (budget)": "Dual-flag precision (same alert budget)",
};

function ciBadge(c) {
  const tone = c.seeds_worse > 0 ? "fail" : c.seeds_better > 0 ? "pass" : "neutral";
  const text = c.seeds_worse > 0 ? `Lower in ${c.seeds_worse}/${c.seeds} runs`
    : c.seeds_better > 0 ? `Higher in ${c.seeds_better}/${c.seeds} runs` : `CI includes 0 · ${c.seeds}/${c.seeds} runs`;
  return <Badge tone={tone}>{text}</Badge>;
}

function LocalEvaluation({ data }) {
  const [scenarioKey, setScenarioKey] = useState("quantity");
  const scenario = data.scenarios.find((s) => s.key === scenarioKey) ?? data.scenarios[0];
  const d = data.decision;
  return (
    <>
      <h3>Local vs central Isolation Forest</h3>
      <div className="chip-row">
        <Badge tone="neutral">5 scenarios · {data.seeds.length} runs · bootstrap 95% CI</Badge>
      </div>
      <div className="panel">
        <div className="panel-head">
          <h3>Selection rationale</h3>
          <div className="chip-row inline panel-head-actions">
            <Badge tone={d.deploy_local_if ? "pass" : "neutral"}>
              {d.deploy_local_if ? "Local Isolation Forest active" : "Central Isolation Forest active (baseline)"}
            </Badge>
          </div>
        </div>
        <p className="muted">Rule fixed before any result: {selectionWording(d.rule)}.</p>
        {Object.entries(d.per_scenario).map(([key, v]) => (
          <div className="bank-stat" key={key}>
            <span>{key}</span>
            <strong>{v.seeds_passing}/{v.seeds} runs satisfy the non-inferiority criterion · CI lower bounds {Object.values(v.ci_lower_bounds).map((x) => num(x, 3)).join(" / ")}</strong>
          </div>
        ))}
      </div>
      <div className="chip-row" role="group" aria-label="Scenario">
        {data.scenarios.map((s) => (
          <button
            key={s.key}
            type="button"
            className={`chip${scenario.key === s.key ? " active" : ""}`}
            aria-pressed={scenario.key === s.key}
            onClick={() => setScenarioKey(s.key)}
          >
            {s.label}{s.role === "baseline" ? " (baseline)" : ""}
          </button>
        ))}
      </div>
      <div className="table-scroll" role="region" aria-label={`Local vs central Isolation Forest, ${scenario.label}`} tabIndex={0}>
        <table>
          <thead>
            <tr>
              <th>Operating point</th><th>Detector</th><th>PR-AUC</th><th>ROC-AUC</th>
              <th>Dual-flag precision</th><th>Flag rate</th><th>Fraud recall</th>
            </tr>
          </thead>
          <tbody>
            {scenario.points.flatMap((p) => p.detectors.map((det) => (
              <tr key={`${p.point}-${det.detector}`} className={det.detector === "Central IF" ? "baseline-row" : ""}>
                <td>{POINT_LABEL[p.point]}</td>
                <th scope="row">{det.detector}{det.detector === "Central IF" && <span className="muted"> · baseline</span>}</th>
                <td>{ms(det.pr_auc)}</td>
                <td>{ms(det.roc_auc)}</td>
                <td>{ms(det.critical_precision)}</td>
                <td>{num(det.flag_rate.mean * 100, 2)}%</td>
                <td>{ms(det.recall)}</td>
              </tr>
            )))}
          </tbody>
        </table>
      </div>
      <div className="panel">
        <h3>Local IF − central IF (pooled)</h3>
        {scenario.comparisons.map((c) => (
          <div className="bank-stat" key={c.metric}>
            <span>Δ {METRIC_LABEL[c.metric] ?? c.metric}</span>
            <strong>{ms(c.observed)} {ciBadge(c)}</strong>
          </div>
        ))}
      </div>
      <h3>Per bank · default cutoff</h3>
      <div className="table-scroll" role="region" aria-label={`Per-bank results, ${scenario.label}`} tabIndex={0}>
        <table>
          <thead>
            <tr><th>Bank</th><th>Test frauds</th><th>Local IF PR-AUC</th><th>Central IF PR-AUC</th><th>Local IF flag rate</th><th>Local IF significantly lower</th></tr>
          </thead>
          <tbody>
            {scenario.banks.map((b) => (
              <tr key={b.bank}>
                <th scope="row">{bankName(b.bank)}</th>
                <td>{num(b.test_frauds.mean, 1)}</td>
                <td>{ms(b["Local IF"])}</td>
                <td>{ms(b["Central IF"])}</td>
                <td>{num(b.local_flag_rate.mean * 100, 2)}%</td>
                <td>{b.seeds_local_lower}/{b.seeds} runs</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted table-note">
        Pooled over the bank test slices, mean ± SD across {data.seeds.length} runs. Local IF: each bank&apos;s own model on its
        own slice. Same alert budget: each detector flags {(data.alert_budget * 100).toFixed(2)}% of its own training transactions.
        Δ rows: paired bootstrap 95% CI, stratified by bank. {selectionWording(data.bank_level_note)} Labels are used only for this evaluation.
      </p>
    </>
  );
}

function ComparisonTable({ data, scenarioKey }) {
  const scenario = data.scenarios.find((s) => s.key === scenarioKey) ?? data.scenarios[0];
  const comparison = (name, metric) => scenario.comparisons.find((c) => c.comparison === name && c.metric === metric);
  return (
    <>
      <div className="table-scroll" role="region" aria-label={`Anomaly detectors, ${scenario.label}`} tabIndex={0}>
        <table>
          <thead>
            <tr>
              <th>Detector</th>
              <th>PR-AUC</th>
              <th>ROC-AUC</th>
              <th>Dual-flag precision</th>
              <th>Flag rate</th>
              <th>Fraud recall</th>
            </tr>
          </thead>
          <tbody>
            {scenario.detectors.map((d) => (
              <tr key={d.detector} className={d.detector === "Central IF" ? "baseline-row" : ""}>
                <th scope="row">
                  {d.detector}
                  {d.detector === "Central IF" && <span className="muted"> · baseline</span>}
                  {d.detector === "Central AE" && <span className="muted"> · reference, requires pooled data</span>}
                </th>
                <td>{ms(d.pr_auc)}</td>
                <td>{ms(d.roc_auc)}</td>
                <td>{ms(d.critical_precision)}</td>
                <td>{num(d.flag_rate.mean * 100, 2)}%</td>
                <td>{ms(d.recall)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid cols-2">
        {["Federated AE - Central IF", "Federated AE - Local AE"].map((name) => (
          <div className="panel" key={name}>
            <h3>{name.replace(" - ", " − ")}</h3>
            {["PR-AUC", "ROC-AUC", "Critical precision"].map((metric) => {
              const c = comparison(name, metric);
              if (!c) return null;
              return (
                <div className="bank-stat" key={metric}>
                  <span>Δ {METRIC_LABEL[metric] ?? metric}</span>
                  <strong>{ms(c.observed)} {ciBadge(c)}</strong>
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <h3>Per bank · PR-AUC</h3>
      <div className="table-scroll" role="region" aria-label={`Per-bank PR-AUC, ${scenario.label}`} tabIndex={0}>
        <table>
          <thead>
            <tr><th>Bank</th><th>Test frauds</th><th>Federated AE</th><th>Local AE</th><th>Central AE</th><th>Central IF</th></tr>
          </thead>
          <tbody>
            {scenario.banks.map((b) => (
              <tr key={b.bank}>
                <th scope="row">{bankName(b.bank)}</th>
                <td>{num(b.test_frauds.mean, 1)}</td>
                <td>{ms(b["Federated AE"])}</td>
                <td>{ms(b["Local AE"])}</td>
                <td>{ms(b["Central AE"])}</td>
                <td>{ms(b["Central IF"])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted table-note">
        Pooled over the bank test slices, mean ± SD across {data.seeds.length} runs; every detector flags at the same alert budget
        ({(data.alert_budget * 100).toFixed(2)}%, the Isolation Forest&apos;s training flag rate). Dual-flag = flagged by the federated
        classifier and the anomaly detector. Δ rows: paired bootstrap 95% CI, stratified by bank. Local AE: each bank&apos;s own model on its
        own slice. Labels are used only for this evaluation.
      </p>
    </>
  );
}

const ACTIVE_DETECTOR_TEXT = {
  local_if: "the local Isolation Forest trained at each bank",
  central_if: "the central Isolation Forest baseline",
  federated_ae: "the federated autoencoder",
};

// Built from models/anomaly/deployed_detector.json via the API.
function selectionSentence(note) {
  if (!note || note.autoencoder_deployed === null) return "The selection status of the federated autoencoder is not recorded.";
  const current = `The active detector is ${ACTIVE_DETECTOR_TEXT[note.deployed_kind] ?? note.deployed_detector}.`;
  if (note.autoencoder_deployed) {
    return `A federated autoencoder was evaluated as an alternative anomaly detector and was selected. ${current}`;
  }
  const reason = note.pr_auc_significantly_lower > 0
    ? `because it ranked anomalies significantly worse than the Isolation Forest (pooled PR-AUC 95% CI below zero in ${note.pr_auc_significantly_lower}/${note.non_iid_runs} non-IID runs)`
    : "because it did not meet its selection rule";
  return `A federated autoencoder was evaluated as an alternative anomaly detector and was not selected, ${reason}. ${current}`;
}

function Decision({ data }) {
  const d = data.decision;
  const selected = data.deployment_note?.autoencoder_deployed;
  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Selection rationale</h3>
        <div className="chip-row inline panel-head-actions">
          <Badge tone={selected ? "pass" : "neutral"}>
            {selected ? "Federated AE selected" : selected === false ? "Federated AE not selected" : "Selection not recorded"}
          </Badge>
        </div>
      </div>
      <p className="muted">Rule fixed before any result: {selectionWording(d.rule)}.</p>
      {Object.entries(d.per_scenario).map(([key, v]) => (
        <div className="bank-stat" key={key}>
          <span>{key}</span>
          <strong>{v.seeds_passing}/{v.seeds} runs satisfy the non-inferiority criterion · CI lower bounds {Object.values(v.ci_lower_bounds).map((x) => num(x, 3)).join(" / ")}</strong>
        </div>
      ))}
      <p className="muted">
        {selectionSentence(data.deployment_note)}
      </p>
    </div>
  );
}

const DESCRIPTION = {
  local_if: "Each bank's own Isolation Forest, trained on that bank's data only, scores how unusual each of its transactions looks. No data or model is shared. An anomaly is a prompt to investigate, not a confirmed fraud case.",
  federated_ae: "A federated autoencoder, trained across the banks without sharing transactions or labels, scores how unusual each transaction looks. An anomaly is a prompt to investigate, not a confirmed fraud case.",
  central_if: "The central Isolation Forest baseline scores how unusual each transaction looks. An anomaly is a prompt to investigate, not a confirmed fraud case.",
};

export default function AnomalyDetection() {
  const [bank, setBank] = useState("bank_a");
  const { data, error, loading } = useApi(() => api.anomalyScores(bank), [bank]);
  const localEvaluation = useApi(api.evaluationAnomalyLocal);
  const evaluation = useApi(api.evaluationAnomaly);
  const [threshold, setThreshold] = useState(null);
  const [scale, setScale] = useState("share");
  const [scenarioKey, setScenarioKey] = useState("quantity");

  const detector = data?.detector;
  const axis = useMemo(() => axisFor(detector), [detector]);
  const scores = useMemo(() => data?.scores ?? [], [data]);
  const labels = data?.actual_fraud ?? [];
  const axisScores = useMemo(() => scores.map(axis.to), [scores, axis]);
  const min = axisScores.reduce((lo, s) => (s < lo ? s : lo), Infinity);
  const max = axisScores.reduce((hi, s) => (s > hi ? s : hi), -Infinity);
  // Start at the detector's own threshold (from the API), matching the reported results.
  const defaultAxis = Math.min(Math.max(axis.to(data?.default_threshold ?? 0), min), max);
  const activeAxis = threshold ?? defaultAxis;
  const activeThreshold = threshold === null ? (data?.default_threshold ?? 0) : axis.from(activeAxis);

  const stats = useMemo(
    () => (scores.length ? evaluateThreshold(scores, labels, activeThreshold) : null),
    [scores, labels, activeThreshold],
  );
  const federated = detector?.kind === "federated_ae";

  // The default threshold and score scale belong to the selected bank's detector.
  function selectBank(next) {
    setBank(next);
    setThreshold(null);
  }

  return (
    <div>
      <PageHeader
        title="Anomaly Detection"
        description={DESCRIPTION[detector?.kind] ?? DESCRIPTION.central_if}
      />
      <BankSelector value={bank} onChange={selectBank} label="Institution" />
      <StateView loading={loading} error={error} empty={!data} emptyText="No anomaly results yet.">
        {data && stats && (
          <>
            {detector && <DetectorPanel detector={detector} threshold={activeThreshold} isDefault={threshold === null} scope={data.rows_scope} />}
            <div className="panel">
              <h3>Anomaly threshold</h3>
              <input
                type="range"
                min={min}
                max={max}
                step={(max - min) / 500}
                value={activeAxis}
                onChange={(e) => setThreshold(Number(e.target.value))}
                style={{ width: "100%" }}
                aria-label="Anomaly threshold"
              />
              <div className="threshold-row">
                <p className="muted">
                  Threshold <strong>{formatThreshold(activeThreshold)}</strong>
                  {threshold === null && " — model default"}
                </p>
                {threshold !== null && (
                  <button type="button" className="chip" onClick={() => setThreshold(null)}>
                    Reset to model default ({formatThreshold(data.default_threshold)})
                  </button>
                )}
              </div>
            </div>

            <div className="grid cols-4">
              <MetricCard
                label="Anomalies flagged"
                value={stats.flagged.toLocaleString()}
                hint={`${((stats.flagged / scores.length) * 100).toFixed(2)}% of transactions`}
              />
              <MetricCard
                label="Known fraud detected"
                value={stats.tp.toLocaleString()}
                hint={`${stats.tp.toLocaleString()} of ${(stats.tp + stats.fn).toLocaleString()} known fraud cases flagged as anomalous`}
              />
              <MetricCard
                label="Legitimate transactions flagged"
                value={stats.fp.toLocaleString()}
                hint={`False-positive rate ${(stats.fpr * 100).toFixed(3)}%`}
              />
              <MetricCard
                label="Anomaly precision"
                value={`${(stats.precision * 100).toFixed(1)}%`}
                hint={`Known-fraud recall: ${(stats.recall * 100).toFixed(1)}%`}
              />
            </div>
            <p className="muted">
              {federated ? "The autoencoder" : "The Isolation Forest"} is trained without labels; its threshold is set without labels too.
              Known fraud labels are used only to evaluate how anomaly flags align with confirmed fraud on this institution&apos;s held-out
              test transactions.
            </p>

            <div className="panel">
              <div className="panel-head">
                <h3>{federated ? "Reconstruction Error" : "Anomaly Score"} Distribution by Known Class</h3>
                <div className="chip-row inline panel-head-actions" role="group" aria-label="Chart scale">
                  {SCALES.map((s) => (
                    <button
                      key={s.key}
                      type="button"
                      className={`chip${scale === s.key ? " active" : ""}`}
                      aria-pressed={scale === s.key}
                      onClick={() => setScale(s.key)}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>
              <p className="muted chart-caption">
                {scale === "share"
                  ? "Each class is normalized separately to make the highly imbalanced fraud class visible."
                  : "Raw transaction counts show the underlying class imbalance."}
              </p>
              <AnomalyScoreChart
                scores={axisScores}
                labels={labels}
                threshold={activeAxis}
                scale={scale}
                binWidth={axis.binWidth}
                tickStep={axis.tickStep}
                formatTick={axis.formatTick}
                axisLabel={axis.label}
              />
            </div>

            <p className="muted">{data.note}</p>
          </>
        )}
      </StateView>

      <details className="panel metadata-section evaluation-section">
        <summary>Model evaluation</summary>
        <p className="muted table-note">
          How the active detector was chosen and how it compares with the central baseline. Known fraud labels are used only here.
        </p>
        {data && <BankComparison data={data} />}

        <Section section={localEvaluation} loading={localEvaluation.loading} title="Local vs central Isolation Forest" className="plain">
          {(ev) => <LocalEvaluation data={ev} />}
        </Section>

        <details className="sub-details">
          <summary>Alternative detector evaluation</summary>
          <Section section={evaluation} loading={evaluation.loading} title="Alternative detector evaluation" className="plain">
            {(ev) => (
              <>
                <h3>Federated autoencoder vs local and central detectors</h3>
                <div className="chip-row">
                  <Badge tone="neutral">
                    Evaluated alternative ·{" "}
                    {{ true: "selected", false: "not selected" }[ev.deployment_note?.autoencoder_deployed] ?? "status not recorded"}
                  </Badge>
                  <Badge tone="neutral">5 scenarios · {ev.seeds.length} runs · bootstrap 95% CI</Badge>
                </div>
                <Decision data={ev} />
                <div className="chip-row" role="group" aria-label="Scenario">
                  {ev.scenarios.map((s) => (
                    <button
                      key={s.key}
                      type="button"
                      className={`chip${scenarioKey === s.key ? " active" : ""}`}
                      aria-pressed={scenarioKey === s.key}
                      onClick={() => setScenarioKey(s.key)}
                    >
                      {s.label}{s.role === "baseline" ? " (baseline)" : ""}
                    </button>
                  ))}
                </div>
                <ComparisonTable data={ev} scenarioKey={scenarioKey} />
              </>
            )}
          </Section>
        </details>
      </details>
    </div>
  );
}
