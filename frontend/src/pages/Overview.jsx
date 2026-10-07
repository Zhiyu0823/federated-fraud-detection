import MetricCard from "../components/MetricCard";
import StatusPill from "../components/StatusPill";
import TrendChart from "../components/TrendChart";
import InstitutionBarChart from "../components/InstitutionBarChart";
import FraudDonut from "../components/FraudDonut";
import StateView from "../components/StateView";
import StatusBadge from "../components/StatusBadge";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

async function loadOverview() {
  const [dataset, institutions, metrics, anomalies, versions, validation, history, privacy, security, health, audit] =
    await Promise.all([
      api.datasetSummary(),
      api.institutions(),
      api.metrics(),
      api.anomalyScores(),
      api.modelVersions(),
      api.experimentValidation(),
      api.federatedHistory(),
      api.privacySummary(),
      api.securityStatus(),
      api.health(),
      api.auditLog(1),
    ]);
  return { dataset, institutions, metrics, anomalies, versions, validation, history, privacy, security, health, audit };
}

function formatDate(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function Overview() {
  const { data, error, loading } = useApi(loadOverview);

  const federated = data?.metrics.federated;
  const activeVersion = data?.versions.versions.find((v) => v.status === "Final");

  return (
    <div>
      <header className="overview-header">
        <div>
          <h2>Fraud Analytics Overview</h2>
          <p className="muted">
            Federated fraud detection across {data ? Object.keys(data.institutions.institutions).length : 3} simulated institutions
          </p>
        </div>
        {data && (
          <dl className="meta">
            <div><dt>Dataset</dt><dd>Credit card fraud</dd></div>
            <div><dt>Active model</dt><dd>{data.versions.selected_version ?? "—"}</dd></div>
            <div><dt>Last training</dt><dd>{formatDate(activeVersion?.training_date)}</dd></div>
            <div><dt>Status</dt><dd><StatusBadge status={data.health.status === "ok" ? "Enabled" : "Disabled"} /></dd></div>
          </dl>
        )}
      </header>

      {data && (
        <div className="status-row">
          <StatusPill tone={data.health.status === "ok" ? "pass" : "warn"}>
            {data.health.status === "ok" ? "Model service operational" : "Some model components missing"}
          </StatusPill>
          <StatusPill tone={data.privacy.raw_records_transmitted === 0 ? "pass" : "fail"}>
            Raw data remains local
          </StatusPill>
        </div>
      )}

      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <div className="grid cols-4 primary-metrics">
              <MetricCard primary label="Federated F1-score" value={federated["F1-score"]} hint="Target ≥ 0.60" />
              <MetricCard primary label="FPR reduction" value={`${data.validation.objectives["FPR Reduction (%)"]}%`} hint="vs local-only baseline · target ≥ 15%" />
              <MetricCard primary label="Fraud detected" value={federated.TP} hint="True positives, common test set" />
              <MetricCard primary label="Anomalies" value={data.anomalies.default_anomaly_count.toLocaleString()} hint="Flagged for investigation" />
            </div>

            <div className="grid cols-3">
              <div className="panel">
                <h3>Model performance trend</h3>
                <p className="muted chart-caption">Federated F1-score per round (monitoring)</p>
                {data.history.rounds.length ? <TrendChart rounds={data.history.rounds} /> : <p className="muted">No rounds recorded.</p>}
              </div>
              <div className="panel">
                <h3>Institution distribution</h3>
                <p className="muted chart-caption">Training Records by Institution</p>
                <InstitutionBarChart institutions={data.institutions.institutions} />
              </div>
              <div className="panel">
                <h3>Fraud vs Legitimate Transactions</h3>
                <p className="muted chart-caption">Cleaned Dataset</p>
                <FraudDonut fraud={data.dataset.fraud_count} legitimate={data.dataset.legitimate_count} />
              </div>
            </div>

            <div className="grid cols-2">
              <div className="panel">
                <h3>Model Performance Summary</h3>
                <div className="bank-stat"><span>Precision</span><strong>{federated.Precision}</strong></div>
                <div className="bank-stat"><span>Recall</span><strong>{federated.Recall}</strong></div>
                <div className="bank-stat"><span>False-positive rate</span><strong>{federated["False Positive Rate"]}</strong></div>
                <div className="bank-stat"><span>ROC-AUC</span><strong>{federated["ROC-AUC"]}</strong></div>
                <div className="bank-stat"><span>Transactions Analysed</span><strong>{data.dataset.cleaned_rows.toLocaleString()}</strong></div>
              </div>
              <div className="panel">
                <h3>Privacy & Governance Status</h3>
                <div className="bank-stat"><span>Raw Transaction Records Shared</span><strong>{data.privacy.raw_records_transmitted}</strong></div>
                <div className="bank-stat"><span>Secure communication</span><StatusBadge status={data.security.tls_enabled ? "Enabled" : "Disabled"} /></div>
                <div className="bank-stat"><span>Audit Logging</span><StatusBadge status={data.audit.events.length ? "Recorded" : "Disabled"} /></div>
                <div className="bank-stat"><span>Data Locality Requirement</span><StatusBadge status={data.validation.objectives["Objective 3 Data Locality Pass"]} /></div>
              </div>
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
