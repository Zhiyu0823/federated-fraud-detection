import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { anonymisedSentence } from "../evaluationFormat";

// Below this share of fraud, the class distribution counts as highly imbalanced.
const IMBALANCED_FRAUD_PERCENT = 1;

function share(part, whole, digits = 2) {
  return `${((part / whole) * 100).toFixed(digits)}%`;
}

// Feature table rows from the configured schema (/dataset/schema).
function featureRows(schema) {
  return [
    ...schema.groups.map((g) => ({ feature: g.label, role: g.anonymised ? `Input · ${g.description}` : "Input" })),
    { feature: schema.target_column, role: "Target · 0 = legitimate, 1 = fraud" },
  ];
}

function ProportionBar({ legitimate, fraud }) {
  const total = legitimate + fraud;
  const legitPct = ((legitimate / total) * 100).toFixed(4);
  const fraudPct = ((fraud / total) * 100).toFixed(4);
  const fraudWidth = Math.max((fraud / total) * 100, 0.6);

  return (
    <div className="proportion">
      <div className="proportion-track" role="img" aria-label={`Legitimate ${legitPct}%, fraud ${fraudPct}%`}>
        <div className="proportion-legit" style={{ width: `${100 - fraudWidth}%` }}
          title={`Legitimate: ${legitimate.toLocaleString()} (${legitPct}%)`} />
        <div className="proportion-fraud" style={{ width: `${fraudWidth}%` }}
          title={`Fraud: ${fraud.toLocaleString()} (${fraudPct}%)`} />
      </div>
      <div className="proportion-legend">
        <div>
          <span className="swatch legit" />
          Legitimate <strong>{legitPct}%</strong>
          <span className="muted"> · {legitimate.toLocaleString()} transactions</span>
        </div>
        <div>
          <span className="swatch fraud" />
          Fraud <strong>{fraudPct}%</strong>
          <span className="muted"> · {fraud.toLocaleString()} transactions</span>
        </div>
      </div>
    </div>
  );
}

// "No missing values · 1,081 duplicates removed · 99.62% records retained".
function dataQuality(data) {
  return [
    data.missing_values === 0 ? "No missing values" : `${data.missing_values.toLocaleString()} missing values`,
    `${data.duplicate_rows.toLocaleString()} duplicates removed`,
    `${share(data.cleaned_rows, data.raw_rows)} records retained`,
  ].join(" · ");
}

export default function Dataset() {
  const { data, error, loading } = useApi(api.datasetSummary);
  const { data: schema } = useApi(api.datasetSchema);
  const anonymised = anonymisedSentence(schema);
  const meta = [schema?.summary, data && `${data.raw_rows.toLocaleString()} raw records`].filter(Boolean).join(" · ");

  return (
    <div>
      <PageHeader
        title={schema?.dataset ?? "Dataset"}
        meta={meta}
        description={`Transaction dataset used for fraud model training and evaluation.${schema ? ` Features include ${schema.feature_labels}${anonymised ? `; ${anonymised}` : ""}.` : ""}`}
      />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <div className="grid cols-4">
              <MetricCard primary label="Cleaned Transactions" value={data.cleaned_rows.toLocaleString()} hint={`From ${data.raw_rows.toLocaleString()} raw transactions`} />
              <MetricCard primary label="Input Features" value={data.feature_count} hint={schema?.feature_labels ?? ""} />
              <MetricCard primary label="Fraud Cases" value={data.fraud_count.toLocaleString()} hint="Fraudulent transactions" />
              <MetricCard primary label="Fraud Rate" value={`${data.fraud_percentage}%`} hint="Class imbalance detected" />
            </div>

            <div className="chip-row">
              <div className="chip"><span>Raw Transactions</span><strong>{data.raw_rows.toLocaleString()}</strong></div>
              <div className="chip"><span>Legitimate Transactions</span><strong>{data.legitimate_count.toLocaleString()}</strong></div>
              <div className="chip"><span>Missing Values</span><strong>{data.missing_values}</strong></div>
              <div className="chip"
                title={`${data.duplicate_rows.toLocaleString()} duplicate rows removed, including ${data.duplicate_fraud_rows.toLocaleString()} fraud-labelled records.`}>
                <span>Duplicates Removed</span>
                <strong>{data.duplicate_rows.toLocaleString()} ({share(data.duplicate_rows, data.raw_rows)})</strong>
              </div>
            </div>
            <p className="muted data-quality"><strong>Data quality:</strong> {dataQuality(data)}</p>

            <div className="grid cols-2">
              <div className="panel">
                <h3>Feature Structure</h3>
                <table className="feature-table">
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Role</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(schema ? featureRows(schema) : []).map((row) => (
                      <tr key={row.feature}>
                        <td>{row.feature}</td>
                        <td>{row.role}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="panel">
                <h3>Dataset Characteristics</h3>
                <ul className="characteristics">
                  {data.fraud_percentage < IMBALANCED_FRAUD_PERCENT && <li>Highly imbalanced fraud distribution</li>}
                  {anonymised && <li>{anonymised}</li>}
                  {anonymised && <li>Limited feature-level business interpretability</li>}
                  {data.numeric_features && <li>Numerical feature set</li>}
                  {data.missing_values === 0 && <li>No missing values after validation</li>}
                </ul>
              </div>
            </div>

            <div className="panel">
              <h3>Fraud vs Legitimate Transactions</h3>
              <p className="muted chart-caption">Distribution in the cleaned dataset</p>
              <ProportionBar legitimate={data.legitimate_count} fraud={data.fraud_count} />
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
