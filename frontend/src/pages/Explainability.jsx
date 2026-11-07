import { useState } from "react";
import { Link } from "react-router-dom";
import PageHeader from "../components/PageHeader";
import CoefficientChart, { FRAUD_COLOR, LEGITIMATE_COLOR } from "../components/CoefficientChart";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

const TOP_N = 10;

export default function Explainability() {
  const { data, error, loading } = useApi(api.explainLinear);
  const [showAll, setShowAll] = useState(false);

  const features = data?.features ?? [];
  const rows = showAll ? features : features.slice(0, TOP_N);

  return (
    <div>
      <PageHeader
        title="Global Model Explainability"
        description="Model-level explanation of the final federated SGD logistic-regression model: which features influence its predictions overall, and in which direction. Transaction-level explanations are shown separately on the Fraud Prediction page."
      />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <div className="banner">{data.caveat}</div>

            <div className="panel">
              <h3>How to read the coefficients</h3>
              <ul className="explanation-notes muted">
                <li>Each coefficient is the feature's influence on the model's log-odds of fraud.</li>
                <li>
                  <strong style={{ color: FRAUD_COLOR }}>Positive</strong> coefficients push the prediction toward
                  fraud as the feature value increases; <strong style={{ color: LEGITIMATE_COLOR }}>negative</strong>{" "}
                  coefficients push it toward legitimate.
                </li>
                <li>
                  At transaction level, the final contribution also depends on the feature value, so a feature with a
                  positive coefficient can still contribute toward legitimate for some transactions.
                </li>
                <li>
                  Larger absolute values indicate stronger influence. Magnitudes are comparable across features because
                  every feature is standardised before training.
                </li>
                <li>These are model effects, not causal statements about real-world fraud risk.</li>
              </ul>
            </div>

            <div className="two-col">
              <div className="panel">
                <h3>Top Model Coefficients by Magnitude</h3>
                <p className="muted chart-caption">
                  Magnitude indicates strength of influence; sign indicates direction.
                </p>
                <div className="chart-legend">
                  <span>
                    <span className="legend-swatch" style={{ background: FRAUD_COLOR }} />
                    Toward fraud
                  </span>
                  <span>
                    <span className="legend-swatch" style={{ background: LEGITIMATE_COLOR }} />
                    Toward legitimate
                  </span>
                </div>
                <CoefficientChart features={features} limit={TOP_N} />
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h3>{showAll ? `All ${features.length} features` : `Top ${TOP_N} features`}</h3>
                  <button
                    type="button"
                    className="chip panel-head-actions"
                    aria-expanded={showAll}
                    onClick={() => setShowAll((v) => !v)}
                  >
                    {showAll ? `Show top ${TOP_N} only` : `View all ${features.length} features`}
                  </button>
                </div>
                <div className="bank-stat">
                  <span>Intercept</span>
                  <strong className={data.intercept >= 0 ? "text-fail" : "text-pass"}>
                    {data.intercept >= 0 ? "+" : "−"}{Math.abs(data.intercept).toFixed(4)}
                  </strong>
                </div>
                <p className="muted chart-caption">
                  Every feature is standardised, so a transaction with every feature at its training average has log-odds
                  equal to the intercept; each coefficient then moves the score from there.
                </p>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Feature</th>
                        <th>Coefficient</th>
                        <th>Direction (as value increases)</th>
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
                          <td>{row.direction}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="muted chart-caption">Ranked by absolute coefficient. Model: {data.model}.</p>
              </div>
            </div>

            <div className="panel callout-link">
              For transaction-level explanations, see <Link to="/prediction">Fraud Prediction</Link>.
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
