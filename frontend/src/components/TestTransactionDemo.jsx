import { useState } from "react";
import StatusBadge from "./StatusBadge";
import { api } from "../services/api";
import {
  OUTCOME_TONE,
  PRIORITY_TONE,
  formatAmount,
  formatElapsed,
  formatProbability,
  formatSigned,
} from "../formatters";

const KINDS = [
  { key: "random", label: "Random" },
  { key: "fraud", label: "Fraud" },
  { key: "legitimate", label: "Legitimate" },
];

function SummaryGroup({ title, children }) {
  return (
    <section className="summary-group">
      <h4>{title}</h4>
      <dl>{children}</dl>
    </section>
  );
}

function Item({ label, subtitle, children }) {
  return (
    <div className="summary-item">
      <dt>
        {label}
        {subtitle && <span className="field-hint">{subtitle}</span>}
      </dt>
      <dd>{children}</dd>
    </div>
  );
}

export default function TestTransactionDemo() {
  const [kind, setKind] = useState("random");
  const [state, setState] = useState({ loading: false, error: null, data: null });
  const [showAdvanced, setShowAdvanced] = useState(false);

  async function load() {
    setState((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const data = await api.testTransaction(kind);
      setState({ loading: false, error: null, data });
    } catch (error) {
      setState({ loading: false, error, data: null });
    }
  }

  const d = state.data;

  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Test-set demonstration</h3>
        <span className="badge neutral">Evaluation mode – labelled test data</span>
      </div>
      <p className="muted">
        Loads a labelled transaction from the held-out common test set and scores it using the final federated
        model. Actual labels are shown for evaluation only; they would not be available during live prediction.
      </p>

      <div className="action-row">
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
        <button type="button" onClick={load} disabled={state.loading}>
          {state.loading ? "Loading..." : "Load random test transaction"}
        </button>
      </div>

      {state.error && (
        <div className="state error inline-error">
          <strong>Could not load a test transaction.</strong>
          <div style={{ marginTop: 6 }}>{state.error.message}</div>
        </div>
      )}

      {d && (
        <>
          <div className="summary-groups">
            <SummaryGroup title="Transaction">
              <Item label="ID">{d.transaction_id}</Item>
              <Item label="Transaction amount" subtitle="Currency not stated in the dataset">
                {formatAmount(d.amount)}
              </Item>
              <Item label="Elapsed time" subtitle="Measured from the dataset's first transaction">
                {formatElapsed(d.elapsed_seconds)}
              </Item>
            </SummaryGroup>

            <SummaryGroup title="Model result">
              <Item label="Predicted">
                <StatusBadge status={d.predicted_class} />
              </Item>
              <Item label="Fraud probability">{formatProbability(d.fraud_probability)}</Item>
              <Item label="Threshold">{d.threshold}</Item>
            </SummaryGroup>

            <SummaryGroup title="Evaluation">
              <Item label="Actual">
                <StatusBadge status={d.actual_class} />
              </Item>
              <Item label="Outcome">
                <span className={`badge ${OUTCOME_TONE[d.outcome] ?? "neutral"}`}>{d.outcome}</span>
              </Item>
              <Item label="Anomaly status" subtitle="Isolation Forest">
                <StatusBadge status={d.anomaly_flag ? "Anomaly" : "Normal"} />
              </Item>
              <Item label="Review priority">
                <span className={`badge ${PRIORITY_TONE[d.review_priority] ?? "neutral"}`}>{d.review_priority}</span>
              </Item>
            </SummaryGroup>
          </div>

          <div className="panel-head explanation-head">
            <h4 className="subheading">Prediction explanation – top 5 features</h4>
            <button
              type="button"
              className="chip"
              aria-expanded={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
            >
              {showAdvanced ? "Hide advanced details" : "Advanced details"}
            </button>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  {showAdvanced && <th>Raw value</th>}
                  {showAdvanced && <th>Model input (scaled)</th>}
                  {showAdvanced && <th>Weight</th>}
                  <th>Contribution</th>
                  <th>Direction</th>
                </tr>
              </thead>
              <tbody>
                {d.explanation.top_features.map((f) => (
                  <tr key={f.feature}>
                    <td>{f.feature}</td>
                    {showAdvanced && <td>{f.raw_value.toFixed(4)}</td>}
                    {showAdvanced && <td>{f.model_input.toFixed(4)}</td>}
                    {showAdvanced && <td>{f.coefficient.toFixed(4)}</td>}
                    <td className={f.contribution > 0 ? "text-fail" : "text-pass"}>
                      <strong>{formatSigned(f.contribution)}</strong>
                    </td>
                    <td>{f.direction}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <ul className="explanation-notes muted">
            <li>
              Contribution = model weight × scaled feature value. Positive values push toward fraud; negative values push
              toward legitimate.
            </li>
            <li>V1–V28 are anonymised PCA-transformed features and therefore do not have direct business-level interpretation.</li>
            {showAdvanced && (
              <li>
                Model score (log-odds) = intercept {formatSigned(d.explanation.intercept)} + the contributions of all{" "}
                {d.explanation.feature_count} features = {formatSigned(d.explanation.log_odds)}. The fraud probability
                is the sigmoid of this score.
              </li>
            )}
          </ul>
        </>
      )}
    </div>
  );
}
