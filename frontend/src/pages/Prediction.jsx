import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ErrorBanner from "../components/ErrorBanner";
import PageHeader from "../components/PageHeader";
import SortableTable from "../components/SortableTable";
import StatusBadge from "../components/StatusBadge";
import MetricCard from "../components/MetricCard";
import SingleTransactionResult from "../components/SingleTransactionResult";
import BankSelector from "../components/BankSelector";
import InfoHint from "../components/InfoHint";
import TransactionDrawer from "../components/TransactionDrawer";
import ThresholdSimulator from "../components/ThresholdSimulator";
import { api } from "../services/api";
import { OUTCOME_TONE, PRIORITY_TONE, formatProbability, thresholdDisplay } from "../formatters";
import { anonymisedSentence, bankName, detectorLine } from "../evaluationFormat";

const MAX_UPLOAD_MB = 200;

// Evaluation Mode checks the model against known labels; Prediction Mode
// mirrors live use, where the outcome is unknown. The backend enforces the
// difference: in Prediction Mode it ignores any Class column entirely.
const MODES = {
  evaluation: {
    label: "Evaluation Mode",
    description: "Score labelled test transactions and compare predictions with known outcomes.",
    sampleUrl: "/sample_transactions_labelled.csv",
    sampleName: "sample_transactions_labelled.csv",
    sampleNote: "20 labelled test transactions",
  },
  prediction: {
    label: "Prediction Mode",
    description: "Score unseen transactions without access to actual labels.",
    sampleUrl: "/sample_transactions_unlabelled.csv",
    sampleName: "sample_transactions_unlabelled.csv",
    sampleNote: "20 unlabelled test transactions",
  },
};

const KINDS = [
  { key: "random", label: "Random" },
  { key: "fraud", label: "Fraud" },
  { key: "legitimate", label: "Legitimate" },
];

function PriorityBadge({ value }) {
  return <span className={`badge ${PRIORITY_TONE[value] ?? "neutral"} priority-${String(value).toLowerCase()}`}>{value}</span>;
}

const PREDICTION_COLUMNS = [
  { key: "transaction_id", label: "Transaction" },
  { key: "predicted_class", label: "Prediction", render: (v) => <StatusBadge status={v} /> },
  { key: "fraud_probability", label: "Fraud probability", render: formatProbability },
  { key: "anomaly_flag", label: "Anomaly", render: (v) => <StatusBadge status={v ? "Anomaly" : "Normal"} /> },
  { key: "review_priority", label: "Review priority", render: (v) => <PriorityBadge value={v} /> },
];

const EVALUATION_COLUMNS = [
  ...PREDICTION_COLUMNS,
  { key: "actual_class", label: "Actual class", render: (v) => <StatusBadge status={v} /> },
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
    label: "Dual-flagged",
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
  const problem = (title, message) => Object.assign(new Error(message), { title });
  if (!file.name.toLowerCase().endsWith(".csv")) {
    return problem("Unsupported file type", `"${file.name}" is not a CSV file. Please upload a .csv file.`);
  }
  if (file.size === 0) return problem("Empty file", `"${file.name}" is empty.`);
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    return problem(
      "File too large",
      `"${file.name}" is ${(file.size / 1024 / 1024).toFixed(0)} MB. The maximum upload size is ${MAX_UPLOAD_MB} MB.`,
    );
  }
  return null;
}

// Problems with the file itself are shown inside the upload card, next to
// where they are fixed; connection and server errors keep the page banner.
function isUploadError(error) {
  return Boolean(error && (error.title || error.status === 413 || error.status === 422));
}

function UploadError({ error }) {
  const summary = error.summary ?? error.message;
  return (
    <div className="upload-error" role="alert">
      <strong>{error.title ?? "This file could not be scored"}</strong>
      <p>{summary}</p>
      {error.summary && error.message !== error.summary && (
        <details className="card-details">
          <summary>View validation details</summary>
          <p>{error.message}</p>
        </details>
      )}
      <p className="muted">Correct the file and upload it again, or use the sample dataset.</p>
    </div>
  );
}

function fileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

// Styled CSV picker: click (or keyboard-activate) to browse, or drop a file.
// The native input stays in the DOM, visually hidden, so it remains focusable.
function FileDrop({ file, onFile, disabled }) {
  const [dragging, setDragging] = useState(false);

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    if (disabled) return;
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) onFile(dropped);
  }

  return (
    <label
      className={`file-drop${dragging ? " dragging" : ""}${file ? " has-file" : ""}${disabled ? " disabled" : ""}`}
      onDragOver={(e) => { e.preventDefault(); if (!disabled) setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <input
        type="file"
        accept=".csv"
        className="visually-hidden"
        disabled={disabled}
        onChange={(e) => {
          onFile(e.target.files[0] ?? null);
          // Allow picking the same file again after the page has cleared it.
          e.target.value = "";
        }}
      />
      <span className="file-drop-icon" aria-hidden="true">⇪</span>
      <span className="file-drop-text">
        <strong>{file ? file.name : "Choose a CSV file or drag it here"}</strong>
        <span>{file ? `${fileSize(file.size)} · click to change` : `CSV, up to ${MAX_UPLOAD_MB} MB`}</span>
      </span>
    </label>
  );
}

function detectorShortName(detector) {
  if (!detector) return "—";
  return detector.kind === "local_if" ? "Local Isolation Forest" : detector.name;
}

function ContextItem({ label, children }) {
  return (
    <div className="context-item">
      <span>{label}</span>
      <strong>{children}</strong>
    </div>
  );
}

function ScoringContext({ bank, onBank, activeModel, detector }) {
  const m = activeModel.data;
  const threshold = m
    ? m.threshold_scale === "log-odds"
      ? thresholdDisplay(m.threshold_probability, m.threshold)
      : thresholdDisplay(m.threshold)
    : null;
  return (
    <div className="panel scoring-context">
      <h3>Scoring context</h3>
      <BankSelector value={bank} onChange={onBank} label="Institution context" />
      {activeModel.error ? (
        <ErrorBanner error={activeModel.error} title="Could not load the active model." />
      ) : m ? (
        <div className="context-row">
          <ContextItem label="Fraud model">{m.version} <span className="context-note">· shared across institutions</span></ContextItem>
          <ContextItem label="Training condition">{m.training_condition ?? "—"}</ContextItem>
          <ContextItem label="Checkpoint">Round {m.selected_round ?? "—"}</ContextItem>
          <ContextItem label="Threshold">
            {(m.threshold_scale === "log-odds" ? m.threshold_probability : m.threshold).toFixed(3)} <InfoHint text={threshold.rule} />
          </ContextItem>
          <ContextItem label="Anomaly detector">
            {detectorShortName(detector)}{" "}
            {detector?.kind === "local_if" && <span className="context-note">· {bankName(detector.model_bank)}</span>}
          </ContextItem>
        </div>
      ) : (
        <p className="muted">Loading model…</p>
      )}
    </div>
  );
}

// Technical supplement to the scoring context: only what the context row
// does not already show.
function ScoringDetails({ activeModel, detector, bank }) {
  const m = activeModel.data;
  if (!m) return null;
  const logOdds = m.threshold_scale === "log-odds";
  const probability = (logOdds ? m.threshold_probability : m.threshold).toFixed(3);
  const localIf = detector?.kind === "local_if";
  return (
    <details className="panel metadata-section">
      <summary>Scoring details</summary>
      <div className="version-config">
        {logOdds && <div className="bank-stat"><span>Log-odds threshold</span><strong>≥ {m.threshold.toFixed(3)}</strong></div>}
        <div className="bank-stat"><span>Scored as</span><strong>{bankName(bank)}</strong></div>
        <div className="bank-stat"><span>Threshold selection</span><strong>Selected using validation data only</strong></div>
        <div className="bank-stat">
          <span>Anomaly detector</span>
          <strong>{localIf ? `Isolation Forest trained locally at ${bankName(detector.model_bank)}` : detectorLine(detector)}</strong>
        </div>
      </div>
      <p className="muted table-note">
        {logOdds
          ? `The fraud decision uses the model's log-odds score and a validation-selected threshold. The equivalent probability threshold is approximately ${probability}.`
          : `The fraud decision uses a validation-selected probability threshold of ${probability}.`}
      </p>
      {detector && (
        <p className="muted table-note">
          {localIf
            ? "The anomaly detector is institution-specific and trained only on that institution's local data."
            : `${detectorLine(detector)}.`}
        </p>
      )}
    </details>
  );
}

export default function Prediction() {
  const [mode, setMode] = useState("evaluation");
  const [file, setFile] = useState(null);
  const [state, setState] = useState({ loading: false, error: null, result: null });
  const [elapsed, setElapsed] = useState(0);
  const [filter, setFilter] = useState("all");
  const [scoredFile, setScoredFile] = useState(null);
  const sampleFileRef = useRef(null); // the file loaded by "Use sample dataset"
  const [download, setDownload] = useState({ loading: false, error: null });
  const [activeModel, setActiveModel] = useState({ data: null, error: null });
  const [detector, setDetector] = useState(null);
  const [bank, setBank] = useState("bank_a");
  const [schema, setSchema] = useState(null);
  const [kind, setKind] = useState("random");
  const [single, setSingle] = useState({ loading: false, error: null, data: null });
  // The review-queue transaction open in the investigation drawer.
  const [selectedRow, setSelectedRow] = useState(null);
  const closeDrawer = useCallback(() => setSelectedRow(null), []);
  const controllerRef = useRef(null);
  const modeInfo = MODES[mode];
  const contextRef = useRef(null);
  useEffect(() => {
    contextRef.current = `${mode}|${bank}`;
  }, [mode, bank]);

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
    setSingle({ loading: false, error: null, data: null });
    setSelectedRow(null);
  }

  function switchMode(nextMode) {
    if (nextMode === mode) return;
    setMode(nextMode);
    setFile(null);
    clearResult();
  }

  // Results belong to the institution that scored them.
  function switchBank(nextBank) {
    if (nextBank === bank) return;
    setBank(nextBank);
    clearResult();
  }

  // A response that arrives after the mode or institution changed is dropped,
  // so an Evaluation Mode choice can never appear in Prediction Mode.
  async function loadSingle() {
    const requested = `${mode}|${bank}`;
    setSingle((prev) => ({ ...prev, loading: true, error: null }));
    try {
      // Choosing a class would reveal the answer, so Prediction Mode is always random.
      const data = await api.testTransaction(mode === "evaluation" ? kind : "random", bank);
      if (contextRef.current !== requested) return;
      setSingle({ loading: false, error: null, data });
    } catch (error) {
      if (contextRef.current !== requested) return;
      setSingle({ loading: false, error, data: null });
    }
  }

  async function score(fileToScore) {
    const problem = validateFile(fileToScore);
    if (problem) {
      setState({ loading: false, error: problem, result: null });
      return;
    }

    const controller = new AbortController();
    controllerRef.current = controller;
    setFilter("all");
    setSelectedRow(null);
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
      const sample = new File([blob], modeInfo.sampleName, { type: "text/csv" });
      sampleFileRef.current = sample;
      setFile(sample); // the upload box shows the file being scored
      score(sample);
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
      // "march_transactions_prediction_results.csv" for an upload,
      // "sample_prediction_results.csv" for the built-in sample.
      const baseName = scoredFile === sampleFileRef.current ? "sample" : scoredFile.name.replace(/\.csv$/i, "");
      link.download = `${baseName}_${state.result.mode}_results.csv`;
      link.click();
      URL.revokeObjectURL(url);
      setDownload({ loading: false, error: null });
    } catch (error) {
      setDownload({ loading: false, error });
    }
  }

  const result = state.result;
  // Mode-switch note: warn when results would be lost, hint when only a file would be.
  const switchNote = result ? "results" : file ? "file" : null;
  const showLabels = result?.mode === "evaluation";
  const columns = showLabels ? EVALUATION_COLUMNS : PREDICTION_COLUMNS;
  const filters = showLabels ? EVALUATION_FILTERS : BASE_FILTERS;
  const target = schema?.target_column ?? "label";
  const featureList = schema ? schema.groups.map((g) => g.label).join(", ") : "the configured input features";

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
        description="Transactions are scored by the active federated model and the selected institution's local anomaly detector."
      />

      <div className="mode-switch">
        <div className="mode-tabs" role="tablist" aria-label="Page mode" aria-describedby={switchNote ? "mode-switch-note" : undefined}>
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
        {switchNote === "file" && (
          <span id="mode-switch-note" className="muted mode-switch-note">
            <span aria-hidden="true">ⓘ</span> Switching mode clears the selected file.
          </span>
        )}
        {switchNote === "results" && (
          <span id="mode-switch-note" className="mode-switch-warning">
            <span aria-hidden="true">⚠</span> Switching mode clears your results.
            <button type="button" className="link-button" onClick={downloadResults} disabled={download.loading || !scoredFile}>
              <span aria-hidden="true">↓</span> {download.loading ? "Preparing CSV..." : "Download CSV"}
            </button>
          </span>
        )}
      </div>
      <p className="muted mode-description">{modeInfo.description}</p>

      <ScoringContext bank={bank} onBank={switchBank} activeModel={activeModel} detector={detector} />

      <div className="input-grid">
        <div className="panel input-card single-card">
          <h3>Single transaction</h3>
          <p className="muted">
            {mode === "evaluation"
              ? "Score a held-out test transaction and compare it with its known outcome."
              : "Score a random held-out test transaction without revealing its actual class."}
          </p>
          {mode === "evaluation" && (
            <div className="chip-row inline" role="group" aria-label="Transaction type">
              {KINDS.map((k) => (
                <button
                  key={k.key}
                  type="button"
                  className={`chip${kind === k.key ? " active" : ""}`}
                  aria-pressed={kind === k.key}
                  onClick={() => setKind(k.key)}
                >
                  {k.label}
                </button>
              ))}
            </div>
          )}
          <div className="action-row">
            <button type="button" onClick={loadSingle} disabled={single.loading}>
              {single.loading ? "Loading..." : mode === "evaluation" ? "Load transaction" : "Load random transaction"}
            </button>
          </div>
          {single.error && <ErrorBanner error={single.error} title="Could not load a test transaction." />}
        </div>

        <form className="panel input-card" onSubmit={handleSubmit}>
          <h3>Batch scoring</h3>
          <FileDrop
            file={file}
            onFile={(next) => {
              setFile(next);
              // A new file replaces the old one's validation message.
              if (isUploadError(state.error)) setState((prev) => ({ ...prev, error: null }));
            }}
            disabled={state.loading}
          />
          <div className="action-row">
            <button type="submit" disabled={!file || state.loading}>
              {state.loading ? `Scoring... ${elapsed}s` : "Score CSV"}
            </button>
            <button type="button" className="button-outline" onClick={scoreSample} disabled={state.loading}>
              Use sample dataset
            </button>
            {state.loading && (
              <button type="button" className="button-outline" onClick={() => controllerRef.current?.abort()}>
                Cancel
              </button>
            )}
          </div>
          <div className="action-row small-links">
            <a href={modeInfo.sampleUrl} download>Download sample CSV</a>
            <span aria-hidden="true">·</span>
            <a href={api.templateUrl(mode)} download>Download template</a>
            <span className="muted">· {modeInfo.sampleNote}</span>
          </div>
          {isUploadError(state.error) && <UploadError error={state.error} />}
          {state.loading && elapsed >= 5 && (
            <p className="muted">Large files can take up to a minute. The request stops automatically after 3 minutes.</p>
          )}
          <details className="card-details input-requirements">
            <summary>
              <span className="info-hint" aria-hidden="true">ⓘ</span> Input requirements: {featureList}
              {mode === "evaluation" && `, ${target}`}
            </summary>
            <ul>
              <li>Required: {featureList}</li>
              <li>
                {mode === "evaluation"
                  ? <>Evaluation Mode: <code>{target}</code></>
                  : <>Prediction Mode: <code>{target}</code> ignored if present</>}
              </li>
              <li>Optional: <code>transaction_id</code></li>
              {anonymisedSentence(schema) && <li>{anonymisedSentence(schema)} from the project dataset.</li>}
            </ul>
          </details>
        </form>
      </div>

      {single.data && (
        <SingleTransactionResult
          data={single.data}
          mode={mode}
          schema={schema}
          onClose={() => setSingle({ loading: false, error: null, data: null })}
        />
      )}

      {state.error && !isUploadError(state.error) && (
        <ErrorBanner error={state.error} title={state.error.status === 499 ? "Upload cancelled." : "Scoring failed."} />
      )}

      {result && (
        <>
          <div className="panel">
            <div className="panel-head">
              <h3>Results</h3>
              <span className="badge neutral">{MODES[result.mode].label}</span>
              <span className="muted">{bankName(result.scored_as)}</span>
              <div className="panel-head-actions action-row">
                <button type="button" onClick={downloadResults} disabled={download.loading || !scoredFile}>
                  {download.loading ? "Preparing CSV..." : "Download results CSV"}
                </button>
              </div>
            </div>
            {download.error && <ErrorBanner error={download.error} title="Download failed." />}

            <div className="grid cols-4">
              <MetricCard label="Transactions scored" value={result.rows_scored.toLocaleString()} />
              <MetricCard label="Fraud alerts" value={result.fraud_count.toLocaleString()} hint="Federated fraud model" />
              <MetricCard label="Anomalies" value={result.anomaly_count.toLocaleString()} hint={detectorShortName(result.anomaly_detector)} />
              <div className="panel metric-card dual-flagged">
                <div className="label">Dual-flagged</div>
                <div className="value">{result.fraud_and_anomaly_count.toLocaleString()}</div>
                <div className="hint">Fraud model + anomaly detector</div>
              </div>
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
          </div>

          <div className="panel">
            <h3>Review queue</h3>
            <p className="muted priority-legend">
              <PriorityBadge value="Highest" /> fraud + anomaly · <PriorityBadge value="High" /> fraud only ·{" "}
              <PriorityBadge value="Medium" /> anomaly only · <PriorityBadge value="Normal" /> neither
            </p>
            {result.truncated && (
              <p className="muted">
                Large upload: all {result.rows_scored.toLocaleString()} rows were scored; the{" "}
                {result.rows_returned.toLocaleString()} highest-priority transactions are listed. The results CSV contains every row.
              </p>
            )}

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

            <p className="muted table-note">Select a transaction to investigate it.</p>
            <SortableTable
              columns={columns}
              rows={visibleRows}
              rowClassName={(row) =>
                `${row.review_priority === "Highest" ? "row-highest" : ""}${row === selectedRow ? " row-selected" : ""}`}
              onRowClick={setSelectedRow}
              rowLabel={(row) => `Investigate transaction ${row.transaction_id}`}
              filterKeys={
                showLabels
                  ? ["transaction_id", "predicted_class", "review_priority", "outcome"]
                  : ["transaction_id", "predicted_class", "review_priority"]
              }
              emptyText="No transactions match this filter."
            />
          </div>
          {selectedRow && (
            <TransactionDrawer row={selectedRow} result={result} schema={schema} onClose={closeDrawer} />
          )}
        </>
      )}

      {mode === "evaluation" && <ThresholdSimulator />}

      <ScoringDetails activeModel={activeModel} detector={detector} bank={bank} />
    </div>
  );
}
