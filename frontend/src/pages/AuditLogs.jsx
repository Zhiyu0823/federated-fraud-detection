import PageHeader from "../components/PageHeader";
import AuditLogTable from "../components/AuditLogTable";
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
      <StateView loading={loading} error={error} empty={!data} emptyText="No audit events recorded.">
        {data && (
          <div className="panel">
            <AuditLogTable events={data.events} />
          </div>
        )}
      </StateView>
    </div>
  );
}
