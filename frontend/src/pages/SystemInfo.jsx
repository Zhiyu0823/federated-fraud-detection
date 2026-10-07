import PageHeader from "../components/PageHeader";
import StateView from "../components/StateView";
import StatusBadge from "../components/StatusBadge";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

async function loadSystem() {
  const [info, health] = await Promise.all([api.systemInfo(), api.health()]);
  return { info, health };
}

export default function SystemInfo() {
  const { data, error, loading } = useApi(loadSystem);

  return (
    <div>
      <PageHeader title="System Information" description="Technical status of the backend and the models it serves." />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <div className="two-col">
            <div className="panel">
              <h3>Backend</h3>
              <div className="bank-stat"><span>API health</span><StatusBadge status={data.health.status === "ok" ? "Enabled" : "Disabled"} /></div>
              <div className="bank-stat"><span>Federated model</span><StatusBadge status={data.health.components.federated_model ? "Enabled" : "Disabled"} /></div>
              <div className="bank-stat"><span>Anomaly model</span><StatusBadge status={data.health.components.isolation_forest_model ? "Enabled" : "Disabled"} /></div>
              <div className="bank-stat"><span>Shared scaler</span><StatusBadge status={data.health.components.shared_scaler ? "Enabled" : "Disabled"} /></div>
              <div className="bank-stat"><span>Application version</span><strong>{data.info.application_version}</strong></div>
            </div>
            <div className="panel">
              <h3>Current deployment</h3>
              <div className="bank-stat"><span>Dataset</span><strong>{data.info.current_dataset}</strong></div>
              <div className="bank-stat"><span>Federated clients</span><strong>{data.info.number_of_federated_clients}</strong></div>
              <div className="bank-stat"><span>Current model version</span><strong>{data.info.current_model_version ?? "—"}</strong></div>
              <div className="bank-stat"><span>Last model load</span><strong>{data.info.last_model_load ?? "—"}</strong></div>
            </div>
          </div>
        )}
      </StateView>
    </div>
  );
}
