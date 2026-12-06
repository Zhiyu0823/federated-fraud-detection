import { useState } from "react";
import StatusBadge from "./StatusBadge";
import ProbabilityIndicator from "./ProbabilityIndicator";
import { anonymisedSentence, bankName } from "../evaluationFormat";
import {
  OUTCOME_TONE,
  PRIORITY_TONE,
  formatAmount,
  formatElapsed,
  formatSigned,
  thresholdDisplay,
} from "../formatters";

function SummaryGroup({ title, lead = null, className = "", children }) {
  return (
    <section className={`summary-group ${className}`}>
      <h4>{title}</h4>
      {lead}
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

// A non-feature row of the explanation table (intercept, remaining features).
function ScoreRow({ label, value, advanced, note }) {
  return (
    <tr className="score-row">
      <td>{label}</td>
      {advanced && <td colSpan={3} className="muted">{note}</td>}
      <td className={value > 0 ? "text-fail" : "text-pass"}>{formatSigned(value, 3)}</td>
      <td>{value > 0 ? "Toward fraud" : "Toward legitimate"}</td>
    </tr>
  );
}

function PriorityBadge({ value, suffix = "" }) {
  return (
    <span className={`badge ${PRIORITY_TONE[value] ?? "neutral"} priority-${value.toLowerCase()}`}>
      {value}{suffix}
    </span>
  );
}

function TransactionDetails({ data: d }) {
  const hasAmount = d.amount !== null && d.amount !== undefined;
  const hasTime = d.elapsed_seconds !== null && d.elapsed_seconds !== undefined;
  return (
    <SummaryGroup title="Transaction details">
      {/* The heading shows the ID; repeat it only if the card would be empty. */}
      {!hasAmount && !hasTime && <Item label="ID">{d.transaction_id}</Item>}
      {hasAmount && (
        <Item label="Transaction amount" subtitle="Currency not stated in the dataset">
          {formatAmount(d.amount)}
        </Item>
      )}
      {hasTime && (
        <Item label="Elapsed time" subtitle="Measured from the dataset's first transaction">
          {formatElapsed(d.elapsed_seconds)}
        </Item>
      )}
    </SummaryGroup>
  );
}

function FraudRiskAssessment({ data: d }) {
  const threshold = thresholdDisplay(d.threshold, d.threshold_log_odds);
  return (
    <SummaryGroup
      title="Fraud risk assessment"
      className="risk-group"
      lead={
        <ProbabilityIndicator
          probability={d.fraud_probability}
          threshold={d.threshold}
          thresholdText={threshold.text}
          thresholdRule={threshold.rule}
          flagged={d.predicted_class === "Fraudulent"}
        />
      }
    >
      <Item label="Prediction">
        <StatusBadge status={d.predicted_class} />
      </Item>
      <Item label="Anomaly" subtitle={`${d.anomaly_detector?.name ?? "Anomaly detector"} · ${bankName(d.scored_as)}`}>
        <StatusBadge status={d.anomaly_flag ? "Anomaly" : "Normal"} />
      </Item>
    </SummaryGroup>
  );
}

function KnownOutcome({ data: d }) {
  return (
    <SummaryGroup title="Known outcome">
      <Item label="Actual class">
        <StatusBadge status={d.actual_class} />
      </Item>
      <Item label="Outcome">
        <span className={`badge ${OUTCOME_TONE[d.outcome] ?? "neutral"}`}>{d.outcome}</span>
      </Item>
    </SummaryGroup>
  );
}

// One scored test transaction. Actual class and outcome are shown only in
// Evaluation Mode; Prediction Mode shows what a live analyst would see.
export default function SingleTransactionResult({ data: d, mode, schema = null, onClose }) {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const evaluation = mode === "evaluation";

  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Single transaction · {d.transaction_id}</h3>
        <PriorityBadge value={d.review_priority} suffix=" priority" />
        <button type="button" className="drawer-close result-close" aria-label="Close single transaction result" onClick={onClose}>×</button>
      </div>

      <div className={`summary-groups${evaluation ? " with-outcome" : ""}`}>
        <TransactionDetails data={d} />
        <FraudRiskAssessment data={d} />
        {evaluation && <KnownOutcome data={d} />}
      </div>

      <details className="card-details explanation-details">
        <summary>
          <span className="explanation-title">
            Prediction explanation
            <span className="field-hint">Top {d.explanation.top_features.length} features behind the model score</span>
          </span>
          <span className="explanation-toggle" aria-hidden="true" />
        </summary>
        <div className="panel-head explanation-head">
          <span className="score-summary">
            Score <strong>{formatSigned(d.explanation.log_odds, 3)}</strong>
            {d.threshold_log_odds !== null && d.threshold_log_odds !== undefined && (
              <>
                {" "}{d.explanation.log_odds >= d.threshold_log_odds ? "≥" : "<"} threshold{" "}
                <strong>{formatSigned(d.threshold_log_odds, 3)}</strong>
              </>
            )}{" "}
            → <StatusBadge status={d.predicted_class} /> <span className="score-unit">(log-odds)</span>
          </span>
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
          <table className="explanation-table">
            <thead>
              <tr>
                <th>Feature</th>
                {showAdvanced && <th>Raw value</th>}
                {showAdvanced && <th>Model input (scaled)</th>}
                {showAdvanced && <th>Weight</th>}
                <th>Contribution (log-odds)</th>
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
                    <strong>{formatSigned(f.contribution, 3)}</strong>
                  </td>
                  <td>{f.direction}</td>
                </tr>
              ))}
              <ScoreRow label="Intercept" value={d.explanation.intercept} advanced={showAdvanced}
                note="model constant" />
              <ScoreRow label={`Other ${d.explanation.other_feature_count} features (combined)`}
                value={d.explanation.other_features_contribution} advanced={showAdvanced} note="summed contributions" />
              <tr className="total-row">
                <td>Final log-odds score</td>
                {showAdvanced && <td colSpan={3} />}
                <td><strong>{formatSigned(d.explanation.log_odds, 3)}</strong></td>
                <td>{d.predicted_class}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <details className="card-details">
          <summary>How to read this explanation</summary>
          <p className="muted table-note">
            Contributions are rounded to three decimal places. Before rounding, the intercept and all feature
            contributions reconstruct the final log-odds score within numerical precision.
          </p>
          <ul className="explanation-notes muted">
            <li>
              Contribution = model weight × scaled feature value. Positive values push toward fraud; negative values push
              toward legitimate. A few strong positive features can still be outweighed by the intercept and the other features.
            </li>
            {anonymisedSentence(schema) && (
              <li>{anonymisedSentence(schema)}, without direct business-level interpretation.</li>
            )}
            <li>The fraud probability is the sigmoid of the model score; the decision compares the score itself with the threshold.</li>
          </ul>
        </details>
      </details>
    </div>
  );
}
