import { useEffect, useRef } from "react";
import StatusBadge from "./StatusBadge";
import InfoHint from "./InfoHint";
import { bankName } from "../evaluationFormat";
import { OUTCOME_TONE, PRIORITY_TONE, formatProbability, formatSigned, thresholdDisplay } from "../formatters";

// Combined reading of the two detectors (same rule as the review priority).
function combinedResult(row) {
  const fraud = row.predicted_class === "Fraudulent";
  if (fraud && row.anomaly_flag) return "Dual-flagged";
  if (fraud) return "Fraud model only";
  if (row.anomaly_flag) return "Anomaly detector only";
  return "Not flagged";
}

function detectorName(detector) {
  return detector?.kind === "local_if" ? "Local Isolation Forest" : detector?.name ?? "Anomaly detector";
}

function Stat({ label, children }) {
  return <div className="bank-stat"><span>{label}</span><strong>{children}</strong></div>;
}

function FlagBadge({ flagged }) {
  return <span className={`badge ${flagged ? "fail" : "pass"}`}>{flagged ? "Flagged" : "Not flagged"}</span>;
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

// "V1–V28 are anonymised PCA components and do not have direct business-level meaning."
function anonymisedNote(schema) {
  const groups = schema?.groups.filter((g) => g.anonymised) ?? [];
  if (!groups.length) return null;
  const columns = groups.reduce((sum, g) => sum + g.column_count, 0);
  const describe = groups.map((g) => g.description.charAt(0).toLowerCase() + g.description.slice(1)).join("; ");
  return `${groups.map((g) => g.label).join(", ")} ${columns > 1 ? "are" : "is"} ${describe} and do not have direct business-level meaning.`;
}

// Right-side investigation panel for one review-queue transaction. Every
// value comes from the batch-scoring response; nothing is re-scored here.
export default function TransactionDrawer({ row, result, schema, onClose }) {
  const closeRef = useRef(null);
  const evaluation = result.mode === "evaluation";
  const detector = result.anomaly_detector;
  const e = row.explanation;
  const threshold = thresholdDisplay(result.threshold, result.threshold_log_odds);
  const fraudFlagged = row.predicted_class === "Fraudulent";
  const shownSum = e.top_features.reduce((sum, f) => sum + f.contribution, 0);
  const note = anonymisedNote(schema);

  useEffect(() => {
    const previous = document.activeElement;
    closeRef.current?.focus();
    function onKey(event) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      previous?.focus?.();
    };
  }, [onClose]);

  return (
    <div className="drawer-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <aside className="drawer" role="dialog" aria-modal="true" aria-labelledby="drawer-title">
        <div className="drawer-head">
          <div>
            <h3 id="drawer-title">Transaction {row.transaction_id}</h3>
            <p className="muted drawer-sub">
              {bankName(result.scored_as)} ·{" "}
              <span className={`badge ${PRIORITY_TONE[row.review_priority] ?? "neutral"} priority-${row.review_priority.toLowerCase()}`}>
                {row.review_priority} priority
              </span>{" "}
              · {combinedResult(row)}
            </p>
          </div>
          <button type="button" ref={closeRef} className="drawer-close" aria-label="Close" onClick={onClose}>×</button>
        </div>

        <section className="drawer-section">
          <h4>Detection summary</h4>
          <div className="drawer-group">
            <h5>Fraud model</h5>
            <Stat label="Model">{result.model_version}</Stat>
            <Stat label="Prediction"><StatusBadge status={row.predicted_class} /></Stat>
            <Stat label="Fraud probability">{formatProbability(row.fraud_probability)}</Stat>
            <Stat label="Threshold">{threshold.text} <InfoHint text={threshold.rule} /></Stat>
            <Stat label="Fraud model"><FlagBadge flagged={fraudFlagged} /></Stat>
          </div>
          <div className="drawer-group">
            <h5>Anomaly detector</h5>
            <Stat label="Detector">{detectorName(detector)}</Stat>
            <Stat label="Institution">{bankName(result.scored_as)}</Stat>
            <Stat label="Anomaly score">{row.anomaly_score.toFixed(4)}</Stat>
            <Stat label="Threshold">
              {detector.threshold.toFixed(3)} <InfoHint text={`Flagged when the score is above ${detector.threshold.toFixed(3)}; higher = more unusual`} />
            </Stat>
            <Stat label="Anomaly detector"><FlagBadge flagged={row.anomaly_flag} /></Stat>
          </div>
          <div className="drawer-combined">
            Combined result: <strong>{combinedResult(row)}</strong>
            <span className="muted"> · fraud model shared across institutions; anomaly detector local to {bankName(result.scored_as)}</span>
          </div>
        </section>

        {evaluation && row.actual_class && (
          <section className="drawer-section">
            <h4>Known outcome</h4>
            <Stat label="Actual class"><StatusBadge status={row.actual_class} /></Stat>
            <Stat label="Outcome"><span className={`badge ${OUTCOME_TONE[row.outcome] ?? "neutral"}`}>{row.outcome}</span></Stat>
          </section>
        )}

        <section className="drawer-section">
          <h4>Prediction explanation</h4>
          <p className="muted drawer-note">
            Contribution = model coefficient × standardised feature value for this transaction. A positive contribution
            increases this transaction&apos;s fraud log-odds; a negative one decreases it. The same feature can contribute in
            the opposite direction for another transaction.
          </p>
          <div className="table-wrap">
            <table className="drawer-table">
              <thead>
                <tr><th>Feature</th><th className="num">Contribution</th><th>Direction</th></tr>
              </thead>
              <tbody>
                {e.top_features.map((f) => (
                  <tr key={f.feature}>
                    <td>{f.feature}</td>
                    <td className={`num ${f.contribution > 0 ? "text-fail" : "text-pass"}`}>{formatSigned(f.contribution, 3)}</td>
                    <td>{f.contribution > 0 ? "Increases fraud log-odds" : "Decreases fraud log-odds"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="drawer-reconcile">
            <Stat label="Intercept">{formatSigned(e.intercept, 3)}</Stat>
            <Stat label={`Sum of shown contributions (${e.top_features.length})`}>{formatSigned(shownSum, 3)}</Stat>
            <Stat label={`Remaining ${e.other_feature_count} features`}>{formatSigned(e.other_features_contribution, 3)}</Stat>
            <Stat label="Final log-odds score">{formatSigned(e.log_odds, 3)}</Stat>
            <Stat label="Equivalent fraud probability">{formatProbability(sigmoid(e.log_odds))}</Stat>
            <Stat label="Decision threshold">
              {result.threshold_log_odds !== null && result.threshold_log_odds !== undefined
                ? `log-odds ${formatSigned(result.threshold_log_odds, 3)} (p ≈ ${formatProbability(result.threshold)})`
                : `probability ${formatProbability(result.threshold)}`}{" "}
              → {row.predicted_class}
            </Stat>
          </div>
          <p className="muted drawer-note">
            Contributions are rounded to three decimal places. Before rounding, the intercept and all feature
            contributions reconstruct the final log-odds score within numerical precision.
          </p>
        </section>

        <section className="drawer-section">
          <details className="card-details">
            <summary>Transaction features</summary>
            <div className="feature-grid">
              {Object.entries(row.features).map(([name, value]) => (
                <div key={name}><span>{name}</span><strong>{value.toFixed(4)}</strong></div>
              ))}
            </div>
            {note && <p className="muted drawer-note">{note}</p>}
          </details>
        </section>
      </aside>
    </div>
  );
}
