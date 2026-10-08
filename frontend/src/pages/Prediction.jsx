import { useEffect, useMemo, useRef, useState } from "react";
import PageHeader from "../components/PageHeader";
import SortableTable from "../components/SortableTable";
import StatusBadge from "../components/StatusBadge";
import MetricCard from "../components/MetricCard";
import { api } from "../services/api";

const MAX_UPLOAD_MB = 200;
const SAMPLE_CSV = "/sample_transactions.csv";
const LABELLED_SAMPLE_CSV = "/sample_transactions_labelled.csv";

const PRIORITY_TONE = { Critical: "fail", High: "warn", Medium: "neutral", Normal: "pass" };

// predict_proba can round to exactly 0 or 1; show the bounds instead so a
// probability never reads as an absolute certainty.
function formatProbability(value) {
  if (value >= 0.9999) return "> 0.9999";
  if (value < 0.0001) return "< 0.0001";
  return value.toFixed(4);
}

const BASE_COLUMNS = [
  { key: "transaction_id", label: "Transaction" },
  { key: "predicted_class", label: "Predicted class", render: (v) => <StatusBadge status={v} /> },
  { key: "fraud_probability", label: "Predicted fraud probability", render: formatProbability },
  { key: "anomaly_score", label: "Anomaly score", render: (v) => v.toFixed(4) },
  {
    key: "anomaly_flag",
    label: "Anomaly flag",
    render: (v) => <StatusBadge status={v ? "Anomaly" : "Normal"} />,
  },
  {
    key: "review_priority",
    label: "Review priority",
    render: (v) => <span className={`badge ${PRIORITY_TONE[v] ?? "neutral"}`}>{v}</span>,
  },
];

const EVALUATION_COLUMNS = [
  { key: "actual_class", label: "Actual class", render: (v) => <StatusBadge status={v} /> },
  {
    key: "prediction_correct",
    label: "Prediction correct?",
    render: (v) => <span className={`badge ${v ? "pass" : "fail"}`}>{v ? "✓ Correct" : "✗ Wrong"}</span>,
  },
];

const FILTERS = [
  { key: "all", label: "All", test: () => true },
  { key: "fraud", label: "Fraudulent", test: (r) => r.predicted_class === "Fraudulent" },
  { key: "anomaly", label: "Anomalies", test: (r) => r.anomaly_flag },
  {
    key: "both",
    label: "Fraudulent + Anomaly",
    test: (r) => r.predicted_class === "Fraudulent" && r.anomaly_flag,
  },
];

// Checks that can be made before uploading, so obvious mistakes get an
// immediate message instead of a round trip to the backend.
function validateFile(file) {
  if (!file.name.toLowerCase().endsWith(".csv")) {
    return `"${file.name}" is not a CSV file. Please upload a .csv file.`;
  }
  if (file.size === 0) return `"${file.name}" is empty.`;
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    return `"${file.name}" is ${(file.size / 1024 / 1024).toFixed(0)} MB. The maximum upload size is ${MAX_UPLOAD_MB} MB.`;
  }
  return null;
}

export default function Prediction() {
  const [file, setFile] = useState(null);
  const [state, setState] = useState({ loading: false, error: null, result: null });
  const [elapsed, setElapsed] = useState(0);
  const [filter, setFilter] = useState("all");
  const controllerRef = useRef(null);

  useEffect(() => {
    if (!state.loading) return undefined;
    setElapsed(0);
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [state.loading]);

  // Cancel an in-flight upload if the user leaves the page.
  useEffect(() => () => controllerRef.current?.abort(), []);

  async function score(fileToScore) {
    const problem = validateFile(fileToScore);
    if (problem) {
      setState({ loading: false, error: new Error(problem), result: null });
      return;
    }

    const controller = new AbortController();
    controllerRef.current = controller;
    setFilter("all");
    setState({ loading: true, error: null, result: null });
    try {
      const result = await api.predictBatch(fileToScore, controller.signal);
      setState({ loading: false, error: null, result });
    } catch (error) {
      setState({ loading: false, error, result: null });
    } finally {
      controllerRef.current = null;
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    if (file) score(file);
  }

  async function scoreSample() {
    try {
      const response = await fetch(LABELLED_SAMPLE_CSV);
      if (!response.ok) throw new Error(`Sample file not found (${response.status}).`);
      const blob = await response.blob();
      score(new File([blob], "sample_transactions_labelled.csv", { type: "text/csv" }));
    } catch (error) {
      setState({ loading: false, error, result: null });
    }
  }

  const result = state.result;
  const evaluationMode = Boolean(result?.evaluation);
  const columns = evaluationMode ? [...BASE_COLUMNS, ...EVALUATION_COLUMNS] : BASE_COLUMNS;

  const filterCounts = useMemo(() => {
    const rows = result?.results ?? [];
    return Object.fromEntries(FILTERS.map((f) => [f.key, rows.filter(f.test).length]));
  }, [result]);

  const visibleRows = useMemo(() => {
    const active = FILTERS.find((f) => f.key === filter) ?? FILTERS[0];
    return (result?.results ?? []).filter(active.test);
  }, [result, filter]);

  return (
    <div>
      <PageHeader
        title="Fraud Prediction"
        description="Each uploaded transaction is scored by the final federated model and by the Isolation Forest anomaly detector."
      />

      <form className="panel" onSubmit={handleSubmit}>
        <h3>Batch upload</h3>
        <div className="callout-list callout-text">
          <strong>Supported input schema:</strong> Time, V1–V28 and Amount. V1–V28 are anonymised PCA components
          from Dataset 1, so ordinary bank transactions cannot be converted directly into this representation. This
          page demonstrates scoring for transactions already in the supported feature space.
        </div>

        <div className="action-row">
          <button type="button" onClick={scoreSample} disabled={state.loading}>
            Use sample dataset
          </button>
          <a className="button-link" href={SAMPLE_CSV} download>
            Download sample CSV
          </a>
          <span className="muted">20 transactions from the held-out test set.</span>
        </div>

        <div className="upload-row">
          <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0] ?? null)} />
        </div>
        <div className="action-row">
          <button type="submit" disabled={!file || state.loading}>
            {state.loading ? `Scoring... ${elapsed}s` : "Score transactions"}
          </button>
          {state.loading && (
            <button type="button" className="button-outline" onClick={() => controllerRef.current?.abort()}>
              Cancel
            </button>
          )}
        </div>
        {state.loading && elapsed >= 5 && (
          <p className="muted">Large files can take up to a minute. The request stops automatically after 3 minutes.</p>
        )}
        <p className="muted">
          Schema errors (missing columns, non-numeric values, empty files) are reported below. If the file includes a
          Class column (0/1), results are shown in evaluation mode with the actual labels.
        </p>
      </form>

      {state.error && (
        <div className="panel state error">
          <strong>{state.error.status === 499 ? "Upload cancelled." : "Prediction failed."}</strong>
          <div style={{ marginTop: 6 }}>{state.error.message}</div>
        </div>
      )}

      {result && (
        <div className="panel">
          <div className="panel-head">
            <h3>Results</h3>
            {evaluationMode && <span className="badge neutral">Evaluation mode – actual labels shown</span>}
          </div>

          <dl className="result-meta">
            <div>
              <dt>Model</dt>
              <dd>{result.model_version}</dd>
            </div>
            <div>
              <dt>Decision threshold</dt>
              <dd>{result.threshold}</dd>
            </div>
            <div>
              <dt>Anomaly detector</dt>
              <dd>{result.anomaly_detector}</dd>
            </div>
          </dl>
          <p className="muted">
            A transaction is classified as fraudulent when its predicted fraud probability is at least{" "}
            {result.threshold}. The threshold was chosen on the validation set.
          </p>

          <div className="grid cols-4">
            <MetricCard label="Rows scored" value={result.rows_scored.toLocaleString()} />
            <MetricCard label="Predicted fraudulent" value={result.fraud_count.toLocaleString()} hint="Federated model" />
            <MetricCard label="Flagged as anomaly" value={result.anomaly_count.toLocaleString()} hint="Isolation Forest" />
            <MetricCard
              label="Fraud + anomaly"
              value={result.fraud_and_anomaly_count.toLocaleString()}
              hint="Both models agree – critical priority"
            />
          </div>

          {evaluationMode && (
            <p className="muted">
              Against the actual labels: <strong>{result.evaluation.correct}</strong> of{" "}
              {result.rows_scored.toLocaleString()} predictions correct · frauds caught{" "}
              <strong>
                {result.evaluation.fraud_caught} / {result.evaluation.actual_fraud}
              </strong>{" "}
              · false alarms <strong>{result.evaluation.false_alarms}</strong>
            </p>
          )}

          {result.truncated && (
            <p className="muted">
              Large upload: all {result.rows_scored.toLocaleString()} rows were scored, but only the{" "}
              {result.rows_returned.toLocaleString()} highest-priority transactions are listed below.
            </p>
          )}

          <p className="muted priority-legend">
            Review priority: <strong>Critical</strong> = fraudulent + anomaly · <strong>High</strong> = fraudulent
            only · <strong>Medium</strong> = anomaly only · <strong>Normal</strong> = neither
          </p>

          <div className="chip-row" role="group" aria-label="Filter results">
            {FILTERS.map((f) => (
              <button
                key={f.key}
                type="button"
                className={`chip${filter === f.key ? " active" : ""}`}
                aria-pressed={filter === f.key}
                onClick={() => setFilter(f.key)}
              >
                {f.label} ({filterCounts[f.key]})
              </button>
            ))}
          </div>

          <SortableTable
            columns={columns}
            rows={visibleRows}
            filterKeys={["transaction_id", "predicted_class", "review_priority"]}
            emptyText="No transactions match this filter."
          />
        </div>
      )}
    </div>
  );
}
