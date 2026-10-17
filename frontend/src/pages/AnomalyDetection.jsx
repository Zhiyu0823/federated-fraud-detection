import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import AnomalyScoreChart from "../components/AnomalyScoreChart";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

const DEFAULT_THRESHOLD = 0;

const SCALES = [
  { key: "share", label: "% of class" },
  { key: "count", label: "Transaction count" },
];

function evaluateThreshold(scores, labels, threshold) {
  let flagged = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < scores.length; i += 1) {
    const predicted = scores[i] >= threshold;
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

export default function AnomalyDetection() {
  const { data, error, loading } = useApi(api.anomalyScores);
  const [threshold, setThreshold] = useState(null);
  const [scale, setScale] = useState("share");

  const scores = data?.scores ?? [];
  const labels = data?.actual_fraud ?? [];
  const min = scores.reduce((lo, s) => (s < lo ? s : lo), Infinity);
  const max = scores.reduce((hi, s) => (s > hi ? s : hi), -Infinity);
  // Start at Isolation Forest's built-in cut-off: a score above 0 is what
  // the model itself predicts as an anomaly, matching the reported results.
  const defaultThreshold = Math.min(Math.max(DEFAULT_THRESHOLD, min), max);
  const activeThreshold = threshold ?? defaultThreshold;

  const stats = useMemo(
    () => (scores.length ? evaluateThreshold(scores, labels, activeThreshold) : null),
    [scores, labels, activeThreshold],
  );

  return (
    <div>
      <PageHeader
        title="Anomaly Detection"
        description="Isolation Forest scores how unusual each transaction looks. An anomaly is a prompt to investigate, not a confirmed fraud case."
      />
      <StateView loading={loading} error={error} empty={!data} emptyText="No anomaly results yet.">
        {data && stats && (
          <>
            <div className="panel">
              <h3>Anomaly threshold</h3>
              <input
                type="range"
                min={min}
                max={max}
                step={(max - min) / 500}
                value={activeThreshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                style={{ width: "100%" }}
              />
              <div className="threshold-row">
                <p className="muted">
                  Threshold <strong>{activeThreshold.toFixed(4)}</strong>
                  {activeThreshold === defaultThreshold && " — model default"}
                </p>
                {activeThreshold !== defaultThreshold && (
                  <button type="button" className="chip" onClick={() => setThreshold(null)}>
                    Reset to model default ({DEFAULT_THRESHOLD})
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
              Isolation Forest is trained without labels. Known fraud labels are used only to evaluate how anomaly flags
              align with confirmed fraud.
            </p>

            <div className="panel">
              <div className="panel-head">
                <h3>Anomaly Score Distribution by Known Class</h3>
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
              <AnomalyScoreChart scores={scores} labels={labels} threshold={activeThreshold} scale={scale} />
            </div>

            <p className="muted">{data.note}</p>
          </>
        )}
      </StateView>
    </div>
  );
}
