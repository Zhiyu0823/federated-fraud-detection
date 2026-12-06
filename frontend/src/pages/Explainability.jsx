import { useState } from "react";
import PageHeader from "../components/PageHeader";
import CoefficientChart, { FRAUD_COLOR, LEGITIMATE_COLOR } from "../components/CoefficientChart";
import StateView from "../components/StateView";
import StatusBadge from "../components/StatusBadge";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

const TOP_N = 10;

// Sign of a coefficient, read as the feature value increases.
function coefficientEffect(coefficient) {
  return coefficient >= 0 ? "Increases fraud log-odds" : "Decreases fraud log-odds";
}

// "Time and Amount retain their original meaning. V1–V28 are anonymised PCA
// components, ..." from the configured schema; the API caveat as fallback.
function interpretabilityNotice(schema, fallback) {
  const groups = schema?.groups ?? [];
  const plain = groups.filter((g) => !g.anonymised).map((g) => g.label);
  const anonymised = groups.filter((g) => g.anonymised);
  if (!anonymised.length) return fallback;
  const join = (labels) => (labels.length > 1 ? `${labels.slice(0, -1).join(", ")} and ${labels.at(-1)}` : labels[0]);
  const columns = anonymised.reduce((sum, g) => sum + g.column_count, 0);
  const describe = anonymised.map((g) => g.description.charAt(0).toLowerCase() + g.description.slice(1)).join("; ");
  const kept = plain.length ? `${join(plain)} ${plain.length > 1 ? "retain their" : "retains its"} original meaning. ` : "";
  return `${kept}${join(anonymised.map((g) => g.label))} ${columns > 1 ? "are" : "is"} ${describe}, so their model influence can be quantified but cannot be assigned direct business meaning.`;
}

function ModelContext({ model }) {
  if (!model) return null;
  return (
    <div className="panel model-context">
      <div className="context-row">
        <div className="context-item"><span>Model</span><strong>{model.version}</strong></div>
        <div className="context-item"><span>Training condition</span><strong>{model.training_condition ?? "—"}</strong></div>
        <div className="context-item"><span>Checkpoint</span><strong>Round {model.selected_round ?? "—"}</strong></div>
        <div className="context-item"><span>Status</span><strong><StatusBadge status="Active" /></strong></div>
      </div>
    </div>
  );
}

export default function Explainability() {
  const { data, error, loading } = useApi(api.explainLinear);
  const activeModel = useApi(api.activeModel);
  const schema = useApi(api.datasetSchema);
  const [showAll, setShowAll] = useState(false);

  const features = data?.features ?? [];
  const rows = showAll ? features : features.slice(0, TOP_N);

  return (
    <div>
      <PageHeader
        title="Model Explainability"
        description="Model-level explanation of the active federated SGD model, showing which features have the strongest overall influence and in which direction. Transaction-level explanations are available on the Fraud Prediction page."
      />
      <ModelContext model={activeModel.data} />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <div className="banner">
              <strong>Feature interpretability</strong> · {interpretabilityNotice(schema.data, data.caveat)}
            </div>

            <div className="panel">
              <h3>How to read the coefficients</h3>
              <ul className="explanation-notes muted">
                <li>
                  <strong style={{ color: FRAUD_COLOR }}>Positive coefficient</strong> → increasing the feature increases fraud log-odds.
                </li>
                <li>
                  <strong style={{ color: LEGITIMATE_COLOR }}>Negative coefficient</strong> → increasing the feature decreases fraud log-odds.
                </li>
                <li><strong>Magnitude</strong> → larger absolute coefficients indicate stronger model influence.</li>
              </ul>
              <details className="card-details">
                <summary>Technical notes</summary>
                <ul className="explanation-notes muted">
                  <li>
                    A transaction-level contribution is coefficient × standardised feature value, so it also depends on the
                    actual feature value: a feature with a positive coefficient can push a given transaction toward legitimate.
                  </li>
                  <li>Magnitudes are comparable across features because every feature is standardised before training.</li>
                  <li>These are model effects, not causal statements about real-world fraud risk.</li>
                </ul>
              </details>
            </div>

            <div className="two-col">
              <div className="panel">
                <h3>Strongest Model Coefficients</h3>
                <p className="muted chart-caption">
                  Ranked by absolute coefficient magnitude. Positive increases fraud log-odds; negative decreases fraud
                  log-odds as the feature value increases.
                </p>
                <div className="chart-legend">
                  <span>
                    <span className="legend-swatch" style={{ background: FRAUD_COLOR }} />
                    Positive coefficient
                  </span>
                  <span>
                    <span className="legend-swatch" style={{ background: LEGITIMATE_COLOR }} />
                    Negative coefficient
                  </span>
                </div>
                <CoefficientChart features={features} limit={TOP_N} />
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h3>{showAll ? `All ${features.length} Features` : `Top ${TOP_N} Features`}</h3>
                  <button
                    type="button"
                    className="chip panel-head-actions"
                    aria-expanded={showAll}
                    onClick={() => setShowAll((v) => !v)}
                  >
                    {showAll ? `Show top ${TOP_N} only` : `View all ${features.length} features`}
                  </button>
                </div>
                <div className="intercept-summary">
                  <div className="bank-stat">
                    <span>Intercept</span>
                    {/* Baseline log-odds, not a feature effect: neutral colour. */}
                    <strong>{data.intercept >= 0 ? "+" : "−"}{Math.abs(data.intercept).toFixed(4)}</strong>
                  </div>
                  <p className="muted chart-caption">Baseline log-odds when all standardised features are at their training mean.</p>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Feature</th>
                        <th>Coefficient</th>
                        <th>Effect as value increases</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((row) => (
                        <tr key={row.feature}>
                          <td>{row.feature}</td>
                          <td className={row.coefficient >= 0 ? "text-fail" : "text-pass"}>
                            {row.coefficient >= 0 ? "+" : "−"}
                            {Math.abs(row.coefficient).toFixed(4)}
                          </td>
                          <td>{coefficientEffect(row.coefficient)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
