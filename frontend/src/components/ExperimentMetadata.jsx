import StateView from "./StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { num } from "../evaluationFormat";

const STATUS_TONE = {
  Met: "pass",
  Achieved: "pass",
  "Verified by payload checks": "pass",
  "Partially achieved": "warn",
  "Not met": "warn",
  "Not achieved": "warn",
};

function Row({ label, status, children }) {
  return (
    <div className="bank-stat">
      <span>{label}</span>
      <strong>
        {children}
        {status && <>{children ? " " : ""}<span className={`badge ${STATUS_TONE[status] ?? "neutral"}`}>{status}</span></>}
      </strong>
    </div>
  );
}

function MetadataContent({ data }) {
  const { protocol, objective_evaluation: evaluation, note } = data;
  const { f1_benchmark: f1, fpr_reference: fpr, overall } = evaluation.objective_2;
  const payload = evaluation.objective_3;
  return (
    <>
      <h4>Evaluation protocol</h4>
      <Row label="Protocol">{protocol.name}</Row>
      <Row label="Seeds">{protocol.seeds.join(", ")}</Row>
      <Row label="Threshold">{protocol.threshold_selection}</Row>
      <Row label="Confidence intervals">{protocol.confidence_intervals}</Row>
      {protocol.run_ids.map((r) => <Row key={r.label} label={r.label}>{r.run_id}</Row>)}

      <h4>Research objective evaluation (for reference only)</h4>
      <Row label={`Objective 2 · F1 benchmark ${f1.value.toFixed(2)}`} status={f1.status}>
        Federated F1 {num(f1.federated_f1_min, 3)}–{num(f1.federated_f1_max, 3)}
      </Row>
      <Row label={`Objective 2 · FPR reduction reference ${fpr.value}%`} status={fpr.status}>
        {fpr.scenarios_reached}/{fpr.scenarios_total} scenarios
      </Row>
      <Row label="Objective 2 · overall" status={overall} />
      <Row label="Objective 3 · data locality" status={payload.status} />
      <p className="muted">{payload.details}{payload.scope ? `. ${payload.scope}` : ""}</p>
      <p className="muted">{note}</p>
    </>
  );
}

// Closed by default: this is reference material, not part of the operational view.
export default function ExperimentMetadata() {
  const { data, error, loading } = useApi(api.experimentMetadata);
  return (
    <details className="panel metadata-section">
      <summary>System &amp; Experiment Metadata</summary>
      <StateView loading={loading} error={error} empty={!data}>
        {data && <MetadataContent data={data} />}
      </StateView>
    </details>
  );
}
