import { useState } from "react";
import PageHeader from "../components/PageHeader";
import SortableTable from "../components/SortableTable";
import StatusBadge from "../components/StatusBadge";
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

export default function Prediction() {
  const [file, setFile] = useState(null);
  const [state, setState] = useState({ loading: false, error: null, result: null });

  async function handleSubmit(event) {
    event.preventDefault();
    if (!file) return;
    setState({ loading: true, error: null, result: null });
    try {
      const result = await api.predictBatch(file);
      setState({ loading: false, error: null, result });
    } catch (error) {
      setState({ loading: false, error, result: null });
    }
  }

  return (
    <div>
      <PageHeader
        title="Fraud Prediction"
        description="Upload a transaction CSV that matches the Dataset 1 schema (Time, V1 to V28, Amount). Each row is scored by the final federated model and by the Isolation Forest anomaly detector."
      />

      <form className="panel" onSubmit={handleSubmit}>
        <h3>Batch upload</h3>
        <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0] ?? null)} />
        <div style={{ marginTop: 12 }}>
          <button type="submit" disabled={!file || state.loading}>
            {state.loading ? "Scoring..." : "Score transactions"}
          </button>
        </div>
        <p className="muted">Schema errors (missing columns, non-numeric values, empty files) are reported below.</p>
      </form>

      {state.error && (
        <div className="panel state error">
          <strong>Upload rejected.</strong>
          <div style={{ marginTop: 6 }}>{state.error.message}</div>
        </div>
      )}

      {state.result && (
        <div className="panel">
          <h3>Results</h3>
          <p className="muted">
            Model: <strong>{state.result.model_version}</strong> · Threshold:{" "}
            <strong>{state.result.threshold}</strong> · Rows scored: <strong>{state.result.rows_scored}</strong>
          </p>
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
