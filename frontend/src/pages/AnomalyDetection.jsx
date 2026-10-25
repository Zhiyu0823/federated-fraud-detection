import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import AnomalyScoreChart from "../components/AnomalyScoreChart";
import StateView from "../components/StateView";
import Section from "../components/Section";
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

function DetectorPanel({ detector }) {
  const federated = detector.kind === "federated_ae";
  return (
    <div className="panel">
      <div className="panel-head">
        <h3>{detector.name}</h3>
        <div className="chip-row inline panel-head-actions">
          {federated ? <Badge tone="warn">Post-hoc design change</Badge> : <Badge tone="neutral">Central baseline</Badge>}
        </div>
      </div>
      <div className="bank-stat"><span>Training</span><strong>{detector.training}</strong></div>
      {detector.partition && <div className="bank-stat"><span>Trained on</span><strong>{detector.partition}</strong></div>}
      <div className="bank-stat"><span>Anomaly score</span><strong>{detector.score}</strong></div>
      <div className="bank-stat"><span>Threshold</span><strong>{formatThreshold(detector.threshold)} · {detector.threshold_method}</strong></div>
      {detector.alert_budget != null && (
        <div className="bank-stat"><span>Alert budget</span><strong>{(detector.alert_budget * 100).toFixed(2)}% of training transactions</strong></div>
      )}
    </div>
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
              <th>Critical-tier precision</th>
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
                  {d.detector === "Central AE" && <span className="muted"> · reference, not deployable</span>}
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
              const tone = c.seeds_worse > 0 ? "fail" : c.seeds_better > 0 ? "pass" : "neutral";
              const text = c.seeds_worse > 0 ? `Lower in ${c.seeds_worse}/${c.seeds} seeds`
                : c.seeds_better > 0 ? `Higher in ${c.seeds_better}/${c.seeds} seeds` : `CI includes 0 (${c.seeds}/${c.seeds})`;
              return (
                <div className="bank-stat" key={metric}>
                  <span>Δ {metric}</span>
                  <strong>{ms(c.observed)} <Badge tone={tone}>{text}</Badge></strong>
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
        Pooled over the bank test slices, mean ± SD over seeds {data.seeds.join(", ")}; every detector flags at the same alert budget
        ({(data.alert_budget * 100).toFixed(2)}%, the Isolation Forest&apos;s training flag rate). Critical tier = flagged by the federated
        classifier and the anomaly detector. Δ rows: paired bootstrap 95% CI, stratified by bank. Local AE: each bank&apos;s own model on its
        own slice. Labels are used only for this evaluation.
      </p>
    </>
  );
}

function Decision({ data }) {
  const d = data.decision;
  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Deployment decision</h3>
        <div className="chip-row inline panel-head-actions">
          <Badge tone={d.deploy_federated_ae ? "pass" : "neutral"}>
            {d.deploy_federated_ae ? "Federated AE deployed" : "Central IF kept (baseline)"}
          </Badge>
        </div>
      </div>
      <p className="muted">Rule fixed before any result: {d.rule}.</p>
      {Object.entries(d.per_scenario).map(([key, v]) => (
        <div className="bank-stat" key={key}>
          <span>{key}</span>
          <strong>{v.seeds_passing}/{v.seeds} seeds pass · CI lower bounds {Object.values(v.ci_lower_bounds).map((x) => num(x, 3)).join(" / ")}</strong>
        </div>
      ))}
      <p className="muted">
        {data.status_note}. Classifier and Isolation Forest files unchanged:{" "}
        {data.integrity.pass ? `yes (${data.integrity.protected_files} files checked)` : `NO - ${data.integrity.changed.join(", ")}`}.
      </p>
    </div>
  );
}

export default function AnomalyDetection() {
  const { data, error, loading } = useApi(api.anomalyScores);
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

  return (
    <div>
      <PageHeader
        title="Anomaly Detection"
        description={federated
          ? "A federated autoencoder, trained across the banks without sharing transactions or labels, scores how unusual each transaction looks. An anomaly is a prompt to investigate, not a confirmed fraud case."
          : "The central Isolation Forest baseline scores how unusual each transaction looks. An anomaly is a prompt to investigate, not a confirmed fraud case."}
      />
      <StateView loading={loading} error={error} empty={!data} emptyText="No anomaly results yet.">
        {data && stats && (
          <>
            {detector && <DetectorPanel detector={detector} />}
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
                label="Known fraud flagged as anomaly"
                value={stats.tp.toLocaleString()}
                hint={`Out of ${(stats.tp + stats.fn).toLocaleString()} known fraud cases`}
              />
              <MetricCard
                label="Legitimate transactions flagged"
                value={stats.fp.toLocaleString()}
                hint={`False-positive rate ${(stats.fpr * 100).toFixed(3)}%`}
              />
              <MetricCard
                label="Precision / Recall"
                value={`${(stats.precision * 100).toFixed(1)}% / ${(stats.recall * 100).toFixed(1)}%`}
                hint="Evaluated against known fraud labels"
              />
            </div>
            <p className="muted">
              {federated ? "The autoencoder" : "The Isolation Forest"} is trained without labels; its threshold is set without labels too.
              Known fraud labels are used only to evaluate how anomaly flags align with confirmed fraud (common test set).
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

      <Section
        section={evaluation}
        loading={evaluation.loading}
        title="Federated autoencoder vs the central Isolation Forest"
      >
        {(ev) => (
          <>
            <h3>Federated autoencoder vs the central Isolation Forest</h3>
            <div className="chip-row">
              <Badge tone="warn">{ev.status}</Badge>
              <Badge tone="neutral">5 scenarios · {ev.seeds.length} seeds · bootstrap 95% CI</Badge>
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
    </div>
  );
}
