import PageHeader from "../components/PageHeader";
import Section from "../components/Section";
import DataDistributionHealth from "../components/DataDistributionHealth";
import StatusBadge from "../components/StatusBadge";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { formatUtc } from "../formatters";

const LOADERS = {
  info: api.systemInfo,
  health: api.health,
  integrity: api.experimentValidation,
  anomalyLocal: api.evaluationAnomalyLocal,
  anomalyAe: api.evaluationAnomaly,
};

// Each anomaly experiment hashes the files it must not touch before and after
// running (classifier, other detectors); shown here as audit information.
const ARTIFACT_CHECKS = [
  { key: "anomalyLocal", label: "Local Isolation Forest experiment", files: "Classifier, central Isolation Forest and autoencoder unchanged" },
  { key: "anomalyAe", label: "Federated autoencoder experiment", files: "Classifier and Isolation Forest files unchanged" },
];

// Check | Evidence | Status, shared by both integrity panels.
function CheckTable({ first, rows, label }) {
  return (
    <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>
      <table className="check-table">
        <thead>
          <tr><th>{first}</th><th>Evidence</th><th className="status-col">Status</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <th scope="row">{r.name}</th>
              <td className="muted">{r.evidence}</td>
              <td className="status-col"><StatusBadge status={r.status} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ArtifactIntegrity({ sections }) {
  const rows = ARTIFACT_CHECKS.map((c) => {
    const integrity = sections[c.key]?.data?.integrity;
    return {
      name: c.label,
      evidence: !integrity
        ? sections[c.key]?.error ? "Result not available" : "Loading…"
        : integrity.pass
          ? `${c.files} · ${integrity.protected_files} files checked`
          : `Changed: ${integrity.changed.join(", ")}`,
      status: integrity ? (integrity.pass ? "PASS" : "FAIL") : null,
    };
  });
  return (
    <>
      <h3>Model artifact integrity</h3>
      <CheckTable first="Experiment" rows={rows} label="Model artifact integrity" />
    </>
  );
}

function IntegrityChecks({ data }) {
  const checks = data.integrity_checks;
  const passed = checks.filter((c) => c.pass).length;
  return (
    <>
      <div className="panel-head">
        <h3>Experiment integrity checks</h3>
        <StatusBadge status={passed === checks.length ? "Verified" : "FAIL"} />
        <span className="muted">{passed}/{checks.length} passed · {data.note}</span>
      </div>
      <CheckTable
        first="Check"
        rows={checks.map((c) => ({ name: c.check, evidence: c.detail, status: c.pass ? "PASS" : "FAIL" }))}
        label="Experiment integrity checks"
      />
    </>
  );
}

export default function SystemInfo() {
  const { loading, sections } = useSections(LOADERS);
  const health = sections.health?.data;
  const info = sections.info?.data;

  return (
    <div>
      <PageHeader title="System Information" description="Technical status of the backend, deployed models and runtime integrity checks." />
      <div className="two-col">
        <Section section={sections.health} loading={loading} title="Backend">
          {() => (
            <>
              <h3>Backend</h3>
              <div className="bank-stat"><span>API health</span><StatusBadge status={health.status === "ok" ? "Enabled" : "Disabled"} /></div>
              <div className="bank-stat"><span>Federated model file</span><StatusBadge status={health.components.federated_model ? "Present" : "Missing"} /></div>
              <div className="bank-stat"><span>Anomaly model file{health.anomaly_detector ? ` · ${health.anomaly_detector}` : ""}</span><StatusBadge status={(health.components.anomaly_detector_model ?? health.components.isolation_forest_model) ? "Present" : "Missing"} /></div>
              <div className="bank-stat"><span>Shared scaler file</span><StatusBadge status={health.components.shared_scaler ? "Present" : "Missing"} /></div>
              {info && <div className="bank-stat"><span>Application version</span><strong>{info.application_version}</strong></div>}
            </>
          )}
        </Section>
        <Section section={sections.info} loading={loading} title="Current deployment">
          {(data) => (
            <>
              <h3>Current deployment</h3>
              <div className="bank-stat"><span>Dataset</span><strong>{data.current_dataset}</strong></div>
              <div className="bank-stat"><span>Federated clients</span><strong>{data.number_of_federated_clients}</strong></div>
              <div className="bank-stat"><span>Current model version</span><strong>{data.current_model_version ?? "—"}</strong></div>
              <div className="bank-stat">
                <span>Model file last written</span>
                <strong title={data.last_model_load ?? undefined}>{data.last_model_load ? formatUtc(data.last_model_load) : "—"}</strong>
              </div>
              {data.class_weight_method && (
                <div className="bank-stat"><span>Class weighting method</span><strong><code>{data.class_weight_method}</code></strong></div>
              )}
            </>
          )}
        </Section>
      </div>
      <DataDistributionHealth />
      <Section section={sections.integrity} loading={loading} title="Experiment integrity checks">{(data) => <IntegrityChecks data={data} />}</Section>
      <div className="panel">
        <ArtifactIntegrity sections={sections} />
      </div>
    </div>
  );
}
