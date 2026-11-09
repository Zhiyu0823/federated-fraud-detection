import StateView from "./StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

function Row({ label, children }) {
  return (
    <div className="bank-stat">
      <span>{label}</span>
      <strong>{children}</strong>
    </div>
  );
}

function MetadataContent({ data }) {
  const { protocol } = data;
  return (
    <>
      <h4>Evaluation protocol</h4>
      <Row label="Protocol">{protocol.name}</Row>
      <Row label="Seeds">{protocol.seeds.join(", ")}</Row>
      <Row label="Threshold">{protocol.threshold_selection}</Row>
      <Row label="Confidence intervals">{protocol.confidence_intervals}</Row>
      {protocol.run_ids.map((r) => <Row key={r.label} label={r.label}>{r.run_id}</Row>)}
    </>
  );
}

// Closed by default: reference material, not part of the operational view.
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
