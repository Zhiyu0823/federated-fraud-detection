import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import AnomalyScoreChart from "../components/AnomalyScoreChart";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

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
    precision: flagged ? tp / flagged : 0,
    recall: tp + fn ? tp / (tp + fn) : 0,
    fpr: fp + tn ? fp / (fp + tn) : 0,
  };
}

export default function AnomalyDetection() {
  const { data, error, loading } = useApi(api.anomalyScores);
  const [threshold, setThreshold] = useState(null);

  const scores = data?.scores ?? [];
  const labels = data?.actual_fraud ?? [];
  const min = scores.reduce((lo, s) => (s < lo ? s : lo), Infinity);
  const max = scores.reduce((hi, s) => (s > hi ? s : hi), -Infinity);
  const activeThreshold = threshold ?? min + (max - min) * 0.5;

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
              <h3>Anomaly threshold (authorised technical users)</h3>
              <input
                type="range"
                min={min}
                max={max}
                step={(max - min) / 500}
                value={activeThreshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                style={{ width: "100%" }}
              />
              <p className="muted">
                Threshold {activeThreshold.toFixed(4)}: transactions scoring at or above this value are flagged.
              </p>
            </div>

            <div className="grid cols-4">
              <MetricCard
                label="Anomalies flagged"
                value={stats.flagged.toLocaleString()}
                hint={`${((stats.flagged / scores.length) * 100).toFixed(2)}% of transactions`}
              />
              <MetricCard label="Known fraud captured" value={stats.tp} hint="Flagged and confirmed fraud" />
              <MetricCard label="False positives" value={stats.fp.toLocaleString()} hint="Flagged but legitimate" />
              <MetricCard
                label="Precision / Recall"
                value={`${(stats.precision * 100).toFixed(1)}% / ${(stats.recall * 100).toFixed(1)}%`}
                hint={`False-positive rate ${(stats.fpr * 100).toFixed(3)}%`}
              />
            </div>

            <div className="panel">
              <h3>Anomaly-score distribution</h3>
              <AnomalyScoreChart scores={scores} labels={labels} />
            </div>

            <p className="muted">{data.note}</p>
          </>
        )}
      </StateView>
    </div>
  );
}
