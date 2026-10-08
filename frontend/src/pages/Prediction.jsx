import { useEffect, useRef, useState } from "react";
import PageHeader from "../components/PageHeader";
import SortableTable from "../components/SortableTable";
import StatusBadge from "../components/StatusBadge";
import MetricCard from "../components/MetricCard";
import { api } from "../services/api";

const COLUMNS = [
  { key: "transaction_id", label: "Transaction ID" },
  { key: "predicted_class", label: "Predicted class", render: (v) => <StatusBadge status={v} /> },
  { key: "fraud_probability", label: "Fraud probability" },
  { key: "anomaly_score", label: "Anomaly score" },
  {
    key: "anomaly_flag",
    label: "Anomaly flag",
    render: (v) => <StatusBadge status={v ? "Anomaly" : "Normal"} />,
  },
];

const MAX_UPLOAD_MB = 200;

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
  const controllerRef = useRef(null);

  useEffect(() => {
    if (!state.loading) return undefined;
    setElapsed(0);
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [state.loading]);

  // Cancel an in-flight upload if the user leaves the page.
  useEffect(() => () => controllerRef.current?.abort(), []);

  async function handleSubmit(event) {
    event.preventDefault();
    if (!file) return;

    const problem = validateFile(file);
    if (problem) {
      setState({ loading: false, error: new Error(problem), result: null });
      return;
    }

    const controller = new AbortController();
    controllerRef.current = controller;
    setState({ loading: true, error: null, result: null });
    try {
      const result = await api.predictBatch(file, controller.signal);
      setState({ loading: false, error: null, result });
    } catch (error) {
      setState({ loading: false, error, result: null });
    } finally {
      controllerRef.current = null;
    }
  }

  return (
    <div>
      <PageHeader
        title="Fraud Prediction"
        description="Each uploaded transaction is scored by the final federated model and by the Isolation Forest anomaly detector."
      />

      <form className="panel" onSubmit={handleSubmit}>
        <h3>Batch upload</h3>
        <ul className="callout-list">
          <li>
            <strong>Input must use the anonymised Dataset 1 format:</strong> Time, V1 to V28 and Amount.
            V1 to V28 are PCA components released by the dataset publisher.
          </li>
          <li>
            The PCA transformation is not public, so ordinary bank transactions cannot be converted into
            this format. This page demonstrates the scoring pipeline on data in the same feature space.
          </li>
          <li>
            Try it with the{" "}
            <a href="/sample_transactions.csv" download>
              sample file (20 transactions from the held-out test set)
            </a>
            .
          </li>
        </ul>
        <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0] ?? null)} />
        <div style={{ marginTop: 12, display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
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
        <p className="muted">Schema errors (missing columns, non-numeric values, empty files) are reported below.</p>
      </form>

      {state.error && (
        <div className="panel state error">
          <strong>{state.error.status === 499 ? "Upload cancelled." : "Prediction failed."}</strong>
          <div style={{ marginTop: 6 }}>{state.error.message}</div>
        </div>
      )}

      {state.result && (
        <div className="panel">
          <h3>Results</h3>
          <p className="muted">
            Model: <strong>{state.result.model_version}</strong> · Threshold:{" "}
            <strong>{state.result.threshold}</strong>
          </p>
          <div className="grid cols-4">
            <MetricCard label="Rows scored" value={state.result.rows_scored.toLocaleString()} />
            <MetricCard
              label="Predicted fraudulent"
              value={state.result.fraud_count.toLocaleString()}
              hint="Federated model"
            />
            <MetricCard
              label="Flagged as anomaly"
              value={state.result.anomaly_count.toLocaleString()}
              hint="Isolation Forest"
            />
            <MetricCard label="Rows shown" value={state.result.rows_returned.toLocaleString()} />
          </div>
          {state.result.truncated && (
            <p className="muted">
              Large upload: all {state.result.rows_scored.toLocaleString()} rows were scored, but only the{" "}
              {state.result.rows_returned.toLocaleString()} highest-risk transactions (by fraud probability) are
              listed below.
            </p>
          )}
          <SortableTable
            columns={COLUMNS}
            rows={state.result.results}
            filterKeys={["transaction_id", "predicted_class"]}
            emptyText="No rows returned."
          />
        </div>
      )}
    </div>
  );
}
