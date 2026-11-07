import { useEffect, useMemo, useRef, useState } from "react";
import PageHeader from "../components/PageHeader";
import SortableTable from "../components/SortableTable";
import StatusBadge from "../components/StatusBadge";
import MetricCard from "../components/MetricCard";
import TestTransactionDemo from "../components/TestTransactionDemo";
import BankSelector from "../components/BankSelector";
import { api } from "../services/api";
import { OUTCOME_TONE, PRIORITY_TONE, formatProbability } from "../formatters";
import { anonymisedSentence, bankName, detectorLine } from "../evaluationFormat";

const MAX_UPLOAD_MB = 200;

// Evaluation Mode checks the model against known labels; Prediction Mode
// mirrors live use, where the outcome is unknown. The backend enforces the
// difference: in Prediction Mode it ignores any Class column entirely.
const MODES = {
  evaluation: {
    label: "Evaluation Mode",
    description:
      "Check the model against known outcomes. Use labelled transactions, such as the held-out test set: the actual class and the outcome of each prediction are shown.",
    sampleUrl: "/sample_transactions_labelled.csv",
    sampleName: "sample_transactions_labelled.csv",
    sampleNote: "20 labelled transactions from the held-out test set.",
    schemaNote: (target) => (
      <>
        Required for this mode: <code>{target}</code> (0 = legitimate, 1 = fraud), used only to evaluate the predictions.
        Optional: <code>transaction_id</code> (display and tracking only). Neither is a model feature; any other
        columns are ignored.
      </>
    ),
  },
  prediction: {
    label: "Prediction Mode",
    description:
      "Score transactions as in live use, where the fraud outcome is not yet known. Only the model outputs are shown.",
    sampleUrl: "/sample_transactions.csv",
    sampleName: "sample_transactions.csv",
    sampleNote: "20 unlabelled transactions from the held-out test set.",
    schemaNote: (target) => (
      <>
        Optional: <code>transaction_id</code> (display and tracking only). A <code>{target}</code> column, if present, is
        ignored in this mode. Any other columns are ignored.
      </>
    ),
  },
};

const PREDICTION_COLUMNS = [
  { key: "transaction_id", label: "Transaction" },
  { key: "predicted_class", label: "Predicted Class", render: (v) => <StatusBadge status={v} /> },
  { key: "fraud_probability", label: "Fraud Probability", render: formatProbability },
  {
    key: "anomaly_flag",
    label: "Anomaly Flag",
    render: (v) => <StatusBadge status={v ? "Anomaly" : "Normal"} />,
  },
  {
    key: "review_priority",
    label: "Review Priority",
    render: (v) => <span className={`badge ${PRIORITY_TONE[v] ?? "neutral"}`}>{v}</span>,
  },
];

const EVALUATION_COLUMNS = [
  ...PREDICTION_COLUMNS,
  { key: "actual_class", label: "Actual Class", render: (v) => <StatusBadge status={v} /> },
  {
    key: "outcome",
    label: "Outcome",
    render: (v) => <span className={`badge ${OUTCOME_TONE[v] ?? "neutral"}`}>{v}</span>,
  },
];

const BASE_FILTERS = [
  { key: "all", label: "All", test: () => true },
  { key: "fraud", label: "Fraudulent", test: (r) => r.predicted_class === "Fraudulent" },
  { key: "anomaly", label: "Anomalies", test: (r) => r.anomaly_flag },
  {
    key: "both",
    label: "Fraudulent + Anomaly",
    test: (r) => r.predicted_class === "Fraudulent" && r.anomaly_flag,
  },
];

const EVALUATION_FILTERS = [
  ...BASE_FILTERS,
  {
    key: "errors",
    label: "Errors (FP + FN)",
    test: (r) => r.outcome === "False Positive" || r.outcome === "False Negative",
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
  const [mode, setMode] = useState("evaluation");
  const [file, setFile] = useState(null);
  const [state, setState] = useState({ loading: false, error: null, result: null });
  const [elapsed, setElapsed] = useState(0);
  const [filter, setFilter] = useState("all");
  const [scoredFile, setScoredFile] = useState(null);
  const [download, setDownload] = useState({ loading: false, error: null });
  const [activeModel, setActiveModel] = useState({ data: null, error: null });
  const [detector, setDetector] = useState(null);
  const [bank, setBank] = useState("bank_a");
  const [schema, setSchema] = useState(null);
  const controllerRef = useRef(null);
  const modeInfo = MODES[mode];

  useEffect(() => {
    api.activeModel().then(
      (data) => setActiveModel({ data, error: null }),
      (error) => setActiveModel({ data: null, error }),
    );
    api.datasetSchema().then(setSchema, () => setSchema(null));
  }, []);

  useEffect(() => {
    api.anomalyDetector(bank).then(setDetector, () => setDetector(null));
  }, [bank]);

  useEffect(() => {
    if (!state.loading) return undefined;
    setElapsed(0);
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [state.loading]);

  // Cancel an in-flight upload if the user leaves the page.
  useEffect(() => () => controllerRef.current?.abort(), []);

  function clearResult() {
    controllerRef.current?.abort();
    setFilter("all");
    setScoredFile(null);
    setDownload({ loading: false, error: null });
    setState({ loading: false, error: null, result: null });
  }

  function switchMode(nextMode) {
    if (nextMode === mode) return;
    setMode(nextMode);
    clearResult();
  }

  // Results belong to the institution that scored them.
  function switchBank(nextBank) {
    if (nextBank === bank) return;
    setBank(nextBank);
    clearResult();
  }

  async function score(fileToScore) {
    const problem = validateFile(fileToScore);
    if (problem) {
      setState({ loading: false, error: new Error(problem), result: null });
      return;
    }

    const controller = new AbortController();
    controllerRef.current = controller;
    setFilter("all");
    setDownload({ loading: false, error: null });
    setState({ loading: true, error: null, result: null });
    try {
      const result = await api.predictBatch(fileToScore, mode, controller.signal, bank);
      setScoredFile(fileToScore);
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
      const response = await fetch(modeInfo.sampleUrl);
      if (!response.ok) throw new Error(`Sample file not found (${response.status}).`);
      const blob = await response.blob();
      score(new File([blob], modeInfo.sampleName, { type: "text/csv" }));
    } catch (error) {
      setState({ loading: false, error, result: null });
    }
  }

  // The on-screen table is capped for large files, so the CSV is produced
  // by the backend from the same file and contains every scored row.
  async function downloadResults() {
    if (!scoredFile || !state.result) return;
    setDownload({ loading: true, error: null });
    try {
      const blob = await api.predictBatchCsv(scoredFile, state.result.mode, state.result.scored_as);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${state.result.mode}_results.csv`;
      link.click();
      URL.revokeObjectURL(url);
      setDownload({ loading: false, error: null });
    } catch (error) {
      setDownload({ loading: false, error });
    }
  }

  const result = state.result;
  const showLabels = result?.mode === "evaluation";
  const columns = showLabels ? EVALUATION_COLUMNS : PREDICTION_COLUMNS;
  const filters = showLabels ? EVALUATION_FILTERS : BASE_FILTERS;

  const filterCounts = useMemo(() => {
    const rows = result?.results ?? [];
    return Object.fromEntries(EVALUATION_FILTERS.map((f) => [f.key, rows.filter(f.test).length]));
  }, [result]);

  const visibleRows = useMemo(() => {
    const active = EVALUATION_FILTERS.find((f) => f.key === filter) ?? BASE_FILTERS[0];
    return (result?.results ?? []).filter(active.test);
  }, [result, filter]);

  return (
    <div>
      <PageHeader
        title="Fraud Prediction"
        description="Transactions are scored by the final federated model and by the anomaly detector of the institution selected below."
      />

      <div className="panel active-model">
        <BankSelector value={bank} onChange={switchBank} />
        {activeModel.error ? (
          <div className="state error card-error">Could not load the active model: {activeModel.error.message}</div>
        ) : activeModel.data ? (
          <dl className="result-meta">
            <div><dt>Loaded global model</dt><dd>{activeModel.data.version}</dd></div>
            <div><dt>Trained on</dt><dd>{activeModel.data.trained_on}</dd></div>
            <div><dt>Selected round</dt><dd>{activeModel.data.selected_round ?? "—"}</dd></div>
            <div>
              <dt>Decision threshold</dt>
              <dd>
                {activeModel.data.threshold_scale === "log-odds"
                  ? `log-odds ≥ ${activeModel.data.threshold.toFixed(3)} (probability ≈ ${activeModel.data.threshold_probability.toFixed(3)})`
                  : `probability ≥ ${activeModel.data.threshold}`}
              </dd>
            </div>
            {detector && (
              <div>
                <dt>Anomaly detector</dt>
                <dd>
                  {detectorLine(detector)}
                  {detector.kind === "federated_ae" && ` · flags error > ${detector.threshold.toPrecision(4)} (alert budget ${(detector.alert_budget * 100).toFixed(2)}%) · post-hoc design change`}
                </dd>
              </div>
            )}
          </dl>
        ) : (
          <p className="muted">Loading model…</p>
        )}
      </div>

      <div className="mode-tabs" role="tablist" aria-label="Page mode">
        {Object.entries(MODES).map(([key, info]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={mode === key}
            className={`mode-tab${mode === key ? " active" : ""}`}
            onClick={() => switchMode(key)}
          >
            {info.label}
          </button>
        ))}
      </div>
      <p className="muted mode-description">{modeInfo.description}</p>

      {mode === "evaluation" && <TestTransactionDemo bank={bank} schema={schema} />}

      <form className="panel" onSubmit={handleSubmit}>
        <h3>Batch {mode === "evaluation" ? "evaluation" : "prediction"}</h3>
        <div className="callout-list callout-text">
          <strong>Supported input schema:</strong> {schema?.feature_labels ?? "the configured input features"}.{" "}
          {anonymisedSentence(schema) && (
            <>
              {anonymisedSentence(schema)} in the {schema.dataset}, so ordinary bank transactions cannot be converted directly
              into this representation.{" "}
            </>
          )}
          This page demonstrates scoring for transactions already in the supported feature space.
          <div className="schema-optional">{modeInfo.schemaNote(schema?.target_column ?? "label")}</div>
          <div className="schema-optional">
            In a real deployment, each institution would retrain the model on its own transaction features using the same
            federated framework.
          </div>
        </div>

        <div className="action-row">
          <button type="button" onClick={scoreSample} disabled={state.loading}>
            Use sample dataset
          </button>
          <a className="button-link" href={modeInfo.sampleUrl} download>
            Download sample CSV
          </a>
          <a className="button-link" href={api.templateUrl(mode)} download>
            Download blank template
          </a>
          <span className="muted">{modeInfo.sampleNote}</span>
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
        <p className="muted">Schema errors (missing columns, non-numeric values, empty files) are reported below.</p>
      </form>

      {state.error && (
        <div className="panel state error">
          <strong>{state.error.status === 499 ? "Upload cancelled." : "Scoring failed."}</strong>
          <div style={{ marginTop: 6 }}>{state.error.message}</div>
        </div>
      )}

      {result && (
        <div className="panel">
          <div className="panel-head">
            <h3>Results</h3>
            <span className="badge neutral">{MODES[result.mode].label}</span>
            <div className="panel-head-actions action-row">
              <button type="button" onClick={downloadResults} disabled={download.loading || !scoredFile}>
                {download.loading ? "Preparing CSV..." : "Download results CSV"}
              </button>
            </div>
          </div>
          {download.error && (
            <div className="state error inline-error">
              <strong>Download failed.</strong>
              <div style={{ marginTop: 6 }}>{download.error.message}</div>
            </div>
          )}

          <dl className="result-meta">
            <div>
              <dt>Model</dt>
              <dd>{result.model_version}</dd>
            </div>
            <div>
              <dt>Decision threshold</dt>
              <dd>
                {result.threshold_log_odds !== null && result.threshold_log_odds !== undefined
                  ? `log-odds ≥ ${result.threshold_log_odds.toFixed(3)} (p ≈ ${result.threshold.toFixed(3)})`
                  : result.threshold}
              </dd>
            </div>
            <div>
              <dt>Scored as</dt>
              <dd>{bankName(result.scored_as)}</dd>
            </div>
            <div>
              <dt>Anomaly detector</dt>
              <dd>{detectorLine(result.anomaly_detector)}</dd>
            </div>
          </dl>
          <p className="muted">
            A transaction is classified as fraudulent when the model's log-odds score reaches the threshold (equivalent to a
            fraud probability of about {result.threshold.toFixed(3)}). The decision uses the log-odds because probabilities of the
            most suspicious transactions round to exactly 1. The threshold was chosen on the validation set only.
          </p>

          <div className="grid cols-4">
            <MetricCard label="Rows scored" value={result.rows_scored.toLocaleString()} />
            <MetricCard label="Predicted fraudulent" value={result.fraud_count.toLocaleString()} hint="Federated model" />
            <MetricCard label="Flagged as anomaly" value={result.anomaly_count.toLocaleString()} hint={result.anomaly_detector?.name ?? "Anomaly detector"} />
            <MetricCard
              label="Fraud + anomaly"
              value={result.fraud_and_anomaly_count.toLocaleString()}
              hint="Both models agree – critical priority"
            />
          </div>

          {showLabels && result.evaluation && (
            <p className="muted">
              Against the actual labels: <strong>{result.evaluation.correct}</strong> of{" "}
              {result.rows_scored.toLocaleString()} predictions correct · True Positive{" "}
              <strong>{result.evaluation.fraud_caught}</strong> · True Negative{" "}
              <strong>{result.evaluation.correct - result.evaluation.fraud_caught}</strong> · False Positive{" "}
              <strong>{result.evaluation.false_alarms}</strong> · False Negative{" "}
              <strong>{result.evaluation.actual_fraud - result.evaluation.fraud_caught}</strong>
            </p>
          )}

          {result.truncated && (
            <p className="muted">
              Large upload: all {result.rows_scored.toLocaleString()} rows were scored, but only the{" "}
              {result.rows_returned.toLocaleString()} highest-priority transactions are listed below. The results
              CSV contains every row.
            </p>
          )}

          <p className="muted priority-legend">
            Review priority: <strong>Critical</strong> = fraudulent + anomaly · <strong>High</strong> = fraudulent
            only · <strong>Medium</strong> = anomaly only · <strong>Normal</strong> = neither
          </p>

          <div className="chip-row" role="group" aria-label="Filter results">
            {filters.map((f) => (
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
            filterKeys={
              showLabels
                ? ["transaction_id", "predicted_class", "review_priority", "outcome"]
                : ["transaction_id", "predicted_class", "review_priority"]
            }
            emptyText="No transactions match this filter."
          />
        </div>
      )}
    </div>
  );
}
