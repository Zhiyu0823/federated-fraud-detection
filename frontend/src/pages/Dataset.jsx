import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import StateView from "../components/StateView";
import FraudDonut from "../components/FraudDonut";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { anonymisedSentence } from "../evaluationFormat";

// Feature table rows from the configured schema (/dataset/schema).
function featureRows(schema) {
  return [
    ...schema.groups.map((g) => ({ feature: g.label, role: g.anonymised ? `Input · ${g.description}` : "Input" })),
    { feature: schema.target_column, role: "Target" },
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
        <div className="proportion-legit" style={{ width: `${100 - fraudWidth}%` }} />
        <div className="proportion-fraud" style={{ width: `${fraudWidth}%` }} />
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

export default function Dataset() {
  const { data, error, loading } = useApi(api.datasetSummary);
  const { data: schema } = useApi(api.datasetSchema);
  const anonymised = anonymisedSentence(schema);

  return (
    <div>
      <PageHeader
        title={schema?.dataset ?? "Dataset"}
        description={`Primary benchmark dataset used for model development and evaluation.${schema ? ` Input features: ${schema.feature_labels}${anonymised ? `; ${anonymised}` : ""}.` : ""}`}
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
              <div className="chip"><span>Duplicates Removed</span><strong>{data.duplicate_rows.toLocaleString()}</strong></div>
            </div>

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
                  <li>Highly imbalanced fraud distribution</li>
                  {schema?.groups.filter((g) => g.anonymised).map((g) => (
                    <li key={g.label}>{g.label}: {g.description}</li>
                  ))}
                  {anonymised && <li>Limited business interpretability</li>}
                  <li>Primary benchmark dataset</li>
                  <li>Used for Local, Centralized and Federated evaluation</li>
                </ul>
              </div>
            </div>

            <div className="panel">
              <h3>Fraud vs Legitimate Transactions</h3>
              <p className="muted chart-caption">Distribution in the preprocessed dataset</p>
              <ProportionBar legitimate={data.legitimate_count} fraud={data.fraud_count} />
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
