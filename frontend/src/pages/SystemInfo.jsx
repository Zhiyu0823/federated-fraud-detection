import PageHeader from "../components/PageHeader";
import Section from "../components/Section";
import StatusBadge from "../components/StatusBadge";
import { api } from "../services/api";
import { useSections } from "../services/useSections";

const LOADERS = { info: api.systemInfo, health: api.health, integrity: api.experimentValidation };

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
      {checks.map((c) => (
        <div className="bank-stat" key={c.check}>
          <span>
            {c.check}
            <span className="field-hint row-note">{c.detail}</span>
          </span>
          <StatusBadge status={c.pass ? "PASS" : "FAIL"} />
        </div>
      ))}
    </>
  );
}

export default function SystemInfo() {
  const { loading, sections } = useSections(LOADERS);
  const health = sections.health?.data;
  const info = sections.info?.data;

  return (
    <div>
      <PageHeader title="System Information" description="Technical status of the backend, the models it serves, and runtime checks of the official result." />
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
              <div className="bank-stat"><span>Model file last written</span><strong>{data.last_model_load ?? "—"}</strong></div>
              {data.class_weight_method && (
                <div className="bank-stat"><span>Class weighting method</span><strong><code>{data.class_weight_method}</code></strong></div>
              )}
            </>
          )}
        </Section>
      </div>
      <Section section={sections.integrity} loading={loading} title="Experiment integrity checks">{(data) => <IntegrityChecks data={data} />}</Section>
    </div>
  );
}
