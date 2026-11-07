import PageHeader from "../components/PageHeader";
import AuditLogTable from "../components/AuditLogTable";
import ExperimentMetadata from "../components/ExperimentMetadata";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

export default function AuditLogs() {
  const { data, error, loading } = useApi(() => api.auditLog(300));

  return (
    <div>
      <PageHeader
        title="Audit Logs"
        description="System events from federated training and evaluation. Raw transaction values are never written to this log."
      />
      <ExperimentMetadata />
      <StateView loading={loading} error={error} empty={!data} emptyText="No audit events recorded.">
        {data && (
          <div className="panel">
            <ul className="explanation-notes muted audit-notes">
              <li>
                <strong>Model version:</strong> Global R<em>n</em> is the model produced after round <em>n</em>.
                Clients in round <em>n</em> train from Global R<em>n−1</em>.
              </li>
              <li>
                <strong>Round metrics:</strong> Round-level metrics reported by the banks are in-sample training
                telemetry. The final model is the round with the best validation PR-AUC, and official performance is
                evaluated once on the test set.
              </li>
            </ul>
            <AuditLogTable events={data.events} />
          </div>
        )}
      </StateView>
    </div>
  );
}
