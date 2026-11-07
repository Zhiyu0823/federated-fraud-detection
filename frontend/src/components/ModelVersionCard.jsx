import StatusBadge from "./StatusBadge";

const CLASS_WEIGHTING = { sqrt_dampened_balanced: "Dampened" };

// "2026-10-17T09:01:26.727201+00:00" -> "17 Oct 2026, 09:01 UTC".
function formatUtc(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso ?? "—";
  const day = date.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  const time = date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "UTC" });
  return `${day}, ${time} UTC`;
}

function fixed(value, digits = 4) {
  return value === null || value === undefined ? "—" : value.toFixed(digits);
}

function capitalise(text) {
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : "—";
}

function Stat({ label, children }) {
  return (
    <div className="version-stat">
      <span>{label}</span>
      <strong>{children}</strong>
    </div>
  );
}

// One registry version: headline details plus a collapsible configuration.
export default function ModelVersionCard({ version: v }) {
  const c = v.configuration ?? {};
  const model = `Federated ${v.algorithm.replace(/Classifier$/, "")}`;

  return (
    <div className={`panel version-card${v.status === "Active" ? " active" : ""}`}>
      <div className="version-head">
        <h3>{v.version}</h3>
        <StatusBadge status={v.status} />
      </div>

      <div className="version-stats">
        <Stat label="Model">{model}</Stat>
        <Stat label="Algorithm">{v.algorithm}</Stat>
        <Stat label="Training date">{formatUtc(v.training_date)}</Stat>
        <Stat label="Participating institutions">{v.num_clients}</Stat>
        <Stat label="Rounds">{v.federated_rounds}</Stat>
        <Stat label="F1">{fixed(v.f1_score)}</Stat>
        <Stat label="FPR">{v.false_positive_rate === null || v.false_positive_rate === undefined ? "—" : `${(v.false_positive_rate * 100).toFixed(4)}%`}</Stat>
        <Stat label="ROC-AUC">{fixed(v.roc_auc)}</Stat>
      </div>

      <details className="card-details version-details">
        <summary>Configuration details</summary>
        <div className="version-config">
          <div className="bank-stat"><span>Algorithm</span><strong>{v.algorithm}</strong></div>
          <div className="bank-stat"><span>Checkpoint selection</span><strong>{capitalise(c.checkpoint_selection)}</strong></div>
          <div className="bank-stat"><span>Threshold selection</span><strong>{c.threshold_selection ?? "—"}</strong></div>
          <div className="bank-stat"><span>Learning rate</span><strong>{c.learning_rate ?? "—"}</strong></div>
          <div className="bank-stat"><span>Regularisation</span><strong>{c.regularisation ?? "—"}</strong></div>
          <div className="bank-stat"><span>Class weighting</span><strong>{CLASS_WEIGHTING[c.class_weight_method] ?? c.class_weight_method ?? "—"}</strong></div>
          <div className="bank-stat"><span>Participating institutions</span><strong>{v.num_clients}</strong></div>
          <div className="bank-stat"><span>Maximum rounds</span><strong>{v.federated_rounds}</strong></div>
          {c.evaluation_protocol && (
            <div className="bank-stat"><span>Evaluation protocol</span><strong>{c.evaluation_protocol}</strong></div>
          )}
        </div>
      </details>
    </div>
  );
}
