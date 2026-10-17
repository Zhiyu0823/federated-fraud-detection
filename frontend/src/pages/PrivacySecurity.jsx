import PageHeader from "../components/PageHeader";
import PrivacyStatusCard from "../components/PrivacyStatusCard";
import CommunicationLogTable from "../components/CommunicationLogTable";
import StatusBadge from "../components/StatusBadge";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

async function loadPrivacy() {
  const [privacy, log, security] = await Promise.all([
    api.privacySummary(),
    api.communicationLog(200),
    api.securityStatus(),
  ]);
  return { privacy, log, security };
}

// Compact result badge, with the evidence file in smaller text below.
function TestResultRow({ label, test }) {
  return (
    <div className="bank-stat">
      <span>{label}</span>
      <span className="test-result">
        <StatusBadge status={test.result} />
        {test.evidence && <span className="field-hint">{test.evidence}</span>}
      </span>
    </div>
  );
}

export default function PrivacySecurity() {
  const { data, error, loading } = useApi(loadPrivacy);

  return (
    <div>
      <PageHeader
        title="Privacy & Security"
        description="Evidence that raw transaction records stay local, and the current state of communication security."
      />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <div className="two-col">
              <PrivacyStatusCard privacy={data.privacy} />
              <div className="panel">
                <h3>Secure communication</h3>
                <div className="bank-stat">
                  <span>TLS enabled</span>
                  <StatusBadge status={data.security.tls_enabled ? "Enabled" : "Disabled"} />
                </div>
                <div className="bank-stat">
                  <span>TLS certificates</span>
                  <StatusBadge
                    status={Object.values(data.security.certificates).every(Boolean) ? "Present" : "Missing"}
                  />
                </div>
                <TestResultRow label="Insecure connection test" test={data.security.unauthorised_connection_test} />
                <div className="bank-stat">
                  <span>Client authentication</span>
                  <StatusBadge status={data.security.client_authentication} />
                </div>
                <div className="bank-stat">
                  <span>Authentication method</span>
                  <span className="test-result">
                    <strong>{data.security.client_authentication_method}</strong>
                    <span className="field-hint">{data.security.client_authentication_method_detail}</span>
                  </span>
                </div>
                <TestResultRow label="Wrong-key client test" test={data.security.client_authentication_test} />
                <h3 style={{ marginTop: 18 }}>Future privacy enhancements</h3>
                <div className="bank-stat">
                  <span>Secure aggregation</span>
                  <StatusBadge status={data.security.future_privacy_enhancements.secure_aggregation} />
                </div>
                <div className="bank-stat">
                  <span>Differential privacy</span>
                  <StatusBadge status={data.security.future_privacy_enhancements.differential_privacy} />
                </div>
              </div>
            </div>
            <div className="panel">
              <h3>Communication log</h3>
              <CommunicationLogTable events={data.log.events} />
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
