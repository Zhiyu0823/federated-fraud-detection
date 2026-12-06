import { useState } from "react";
import BankSelector from "./BankSelector";
import ErrorBanner from "./ErrorBanner";
import InfoHint from "./InfoHint";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { bankName } from "../evaluationFormat";

const SCENARIOS = [
  { key: "iid", label: "IID held-out test" },
  { key: "quantity", label: "Quantity skew" },
  { key: "label", label: "Label skew" },
  { key: "feature", label: "Feature skew" },
  { key: "combined", label: "Combined skew" },
];

const DRIFT_TONE = { Stable: "pass", "Moderate shift": "warn", "Significant shift": "fail" };

const AMOUNT_STRESS_NOTE =
  "Feature and Combined skew deliberately alter the Amount distribution, so large Amount PSI values are expected in " +
  "these simulated stress conditions.";

function SchemaDetails({ schema }) {
  const rows = [
    ["Required features present", schema.required_present],
    ["Numeric types valid", schema.numeric_types_valid ? "Yes" : `No: ${schema.non_numeric_columns.join(", ")}`],
    ["Missing required columns", schema.missing_columns.length ? schema.missing_columns.join(", ") : "None"],
    ["Missing values", schema.missing_values.toLocaleString()],
    ["Unexpected extra fields", schema.unexpected_fields.length ? schema.unexpected_fields.join(", ") : "None"],
  ];
  return (
    <details className="card-details">
      <summary>Schema checks</summary>
      {rows.map(([label, value]) => (
        <div className="bank-stat" key={label}><span>{label}</span><strong>{value}</strong></div>
      ))}
    </details>
  );
}

// Prototype drift monitoring: an existing evaluation partition compared with
// the active model's training reference. Offline and read-only.
export default function DataDistributionHealth() {
  const [bank, setBank] = useState("bank_a");
  const [scenario, setScenario] = useState("feature");
  const { data, error, loading } = useApi(() => api.dataDrift(bank, scenario), [bank, scenario]);
  const thresholds = data?.thresholds ?? { moderate: 0.1, significant: 0.25 };
  const psiRule = `PSI < ${thresholds.moderate.toFixed(2)} Stable · ${thresholds.moderate.toFixed(2)}–${thresholds.significant.toFixed(2)} Moderate shift · ≥ ${thresholds.significant.toFixed(2)} Significant shift. Bins at the reference deciles.`;

  return (
    <div className="panel">
      <h3>Data Drift Monitoring Prototype</h3>
      <p className="muted table-note">Compares a selected evaluation batch with the active model&apos;s training reference distribution.</p>

      <BankSelector value={bank} onChange={setBank} label="Institution context" />
      <div className="chip-row" role="group" aria-label="Evaluation batch">
        {SCENARIOS.map((s) => (
          <button key={s.key} type="button" className={`chip${scenario === s.key ? " active" : ""}`}
            aria-pressed={scenario === s.key} onClick={() => setScenario(s.key)}>
            {s.label}
          </button>
        ))}
      </div>

      {loading && <p className="muted">Computing distributions…</p>}
      {error && <ErrorBanner error={error} title="Could not compute drift." />}
      {data && !loading && (
        <>
          <div className="drift-meta">
            <span><span className="muted">Reference:</span> Active-model training distribution · {data.reference}</span>
            <span>
              <span className="muted">Evaluation batch:</span> {data.comparison.label} · {bankName(data.comparison.institution)} · seed{" "}
              {data.comparison.seed} · {data.comparison.rows.toLocaleString()} transactions
            </span>
          </div>
          <div className="grid cols-4 drift-cards">
            {data.indicators.map((i) => (
              <div className="panel metric-card compact" key={i.key}>
                <div className="label">{i.label}</div>
                <div className="drift-status"><span className={`badge ${DRIFT_TONE[i.status]}`}>{i.status}</span></div>
                <div className="hint">
                  PSI {i.psi.toFixed(i.psi < 0.01 ? 3 : 2)}{" "}
                  <InfoHint text={`${psiRule} Reference: ${i.reference}.${i.key === "amount" ? ` ${AMOUNT_STRESS_NOTE}` : ""}`} />
                </div>
              </div>
            ))}
            <div className="panel metric-card compact">
              <div className="label">Input schema</div>
              <div className="drift-status">
                <span className={`badge ${data.schema.status === "Valid" ? "pass" : "warn"}`}>{data.schema.status}</span>
              </div>
              <div className="hint">Schema check, not statistical drift</div>
            </div>
          </div>
          <SchemaDetails schema={data.schema} />
          <details className="card-details">
            <summary>Methodology</summary>
            <p className="muted table-note">
              Model-centric references: for the federated classifier, Amount and fraud-score drift are measured against the
              pooled IID training reference used by the global model. Institution-specific anomaly-score drift is measured
              against that bank&apos;s own local training reference.
            </p>
            <p className="muted table-note">
              {data.method} Population Stability Index ({data.bins} bins at the reference deciles); fraud and anomaly scores
              are computed without labels. Not part of the official model comparison, and not continuous live monitoring.
            </p>
            <p className="muted table-note">{AMOUNT_STRESS_NOTE}</p>
          </details>
        </>
      )}
    </div>
  );
}
