import { useState } from "react";
import StatusBadge from "./StatusBadge";
import InfoHint from "./InfoHint";
import { anonymisedSentence, bankName } from "../evaluationFormat";
import {
  OUTCOME_TONE,
  PRIORITY_TONE,
  formatAmount,
  formatElapsed,
  formatProbability,
  formatSigned,
  thresholdDisplay,
} from "../formatters";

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

// One scored test transaction. Actual class and outcome are shown only in
// Evaluation Mode; Prediction Mode shows what a live analyst would see.
export default function SingleTransactionResult({ data: d, mode, schema = null }) {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const evaluation = mode === "evaluation";
  const threshold = thresholdDisplay(d.threshold, d.threshold_log_odds);

  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Single transaction · {d.transaction_id}</h3>
        <span className={`badge ${PRIORITY_TONE[d.review_priority] ?? "neutral"} priority-${d.review_priority.toLowerCase()}`}>
          {d.review_priority} priority
        </span>
      </div>

      <div className="summary-groups">
        <SummaryGroup title="Transaction">
          <Item label="ID">{d.transaction_id}</Item>
          {d.amount !== null && d.amount !== undefined && (
            <Item label="Transaction amount" subtitle="Currency not stated in the dataset">
              {formatAmount(d.amount)}
            </Item>
          )}
          {d.elapsed_seconds !== null && d.elapsed_seconds !== undefined && (
            <Item label="Elapsed time" subtitle="Measured from the dataset's first transaction">
              {formatElapsed(d.elapsed_seconds)}
            </Item>
          )}
        </SummaryGroup>

        <SummaryGroup title="Risk result">
          <Item label="Prediction">
            <StatusBadge status={d.predicted_class} />
          </Item>
          <Item label="Fraud probability">{formatProbability(d.fraud_probability)}</Item>
          <Item label="Threshold">
            {threshold.text} <InfoHint text={threshold.rule} />
          </Item>
          <Item label="Anomaly" subtitle={`${d.anomaly_detector?.name ?? "Anomaly detector"} · ${bankName(d.scored_as)}`}>
            <StatusBadge status={d.anomaly_flag ? "Anomaly" : "Normal"} />
          </Item>
        </SummaryGroup>

        {evaluation && (
          <SummaryGroup title="Known outcome">
            <Item label="Actual class">
              <StatusBadge status={d.actual_class} />
            </Item>
            <Item label="Outcome">
              <span className={`badge ${OUTCOME_TONE[d.outcome] ?? "neutral"}`}>{d.outcome}</span>
            </Item>
          </SummaryGroup>
        )}
      </div>

      <details className="card-details">
        <summary>Prediction explanation · top 5 features</summary>
        <div className="panel-head explanation-head">
          <span className="muted">Model log-odds {d.explanation.log_odds.toFixed(3)}</span>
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
                <td>Total score (log-odds)</td>
                {showAdvanced && <td colSpan={3} />}
                <td><strong>{formatSigned(d.explanation.log_odds, 3)}</strong></td>
                <td>
                  {d.threshold_log_odds !== null && d.threshold_log_odds !== undefined ? (
                    <>
                      Threshold {formatSigned(d.threshold_log_odds, 3)} log-odds: score is{" "}
                      {d.explanation.log_odds >= d.threshold_log_odds ? "at or above" : "below"} it →{" "}
                      <strong>{d.predicted_class}</strong>
                    </>
                  ) : d.predicted_class}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="muted table-note">
          Rows are rounded to 3 decimals; unrounded, the intercept and every feature&apos;s contribution sum exactly to the total score.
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
    </div>
  );
}
